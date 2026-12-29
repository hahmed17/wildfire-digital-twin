"""
§3 checks.py — pure signal functions, no LLM, no FARSITE.

Each function computes one field of Signals (state.py). All geometry is in
EPSG:5070 (metres). Inputs are either numpy state vectors (2*n_vertex, 1) or
shapely Polygons; callers convert as needed.

These are forecast-independent where noted — the observation agent can call
them before the forecast runs. normalized_innovation requires the ensemble
and is called by the assimilation agent after the forecast.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely import make_valid


# ---------------------------------------------------------------------------
# Geometry helpers (shared with synthetic.py — kept local to avoid a circular
# import; these are tiny)
# ---------------------------------------------------------------------------

def finite_readings(speeds, directions=None) -> tuple[list[float], list[float]]:
    """Drop missing or non-finite weather readings, keeping speeds and directions paired.

    The Firemap API returns `null` for any timestep a station did not report, and
    json.loads turns those into None, so a real RAWS window routinely contains gaps.
    Two things then go wrong, and neither is obvious:

      np.mean([8.0, None, 11.0])            -> TypeError: float + NoneType
      np.asarray([8.0, None], dtype=float)  -> array([8., nan])

    The first is at least loud. The second is silent: the NaN flows through
    sample_winds into enkf.run_ensemble, where `int(ws)` raises inside a worker
    process and the member just shows up as failed.

    A reading is kept only when both its speed and its direction are usable, since
    the two lists are parallel and a member needs both.

    Args:
        speeds: wind speeds, possibly containing None/NaN
        directions: matching directions; None to filter speeds alone

    Returns:
        (speeds, directions) as lists of floats, both the same length.
        directions is empty when none was passed in.
    """
    def _usable(x) -> bool:
        if x is None:
            return False
        try:
            return math.isfinite(float(x))
        except (TypeError, ValueError):
            return False

    s_in = list(speeds or [])
    if directions is None:
        return [float(s) for s in s_in if _usable(s)], []

    d_in = list(directions or [])
    pairs = [(float(s), float(d)) for s, d in zip(s_in, d_in)
             if _usable(s) and _usable(d)]
    if not pairs:
        return [], []
    s_out, d_out = zip(*pairs)
    return list(s_out), list(d_out)


def mean_speed(speeds) -> float:
    """Mean of the usable wind speeds, or 0.0 when there are none."""
    clean, _ = finite_readings(speeds)
    return float(np.mean(clean)) if clean else 0.0


def mean_direction_deg(directions) -> float:
    """Circular mean of the usable wind directions in [0, 360), or 0.0 when none."""
    clean, _ = finite_readings(directions)
    if not clean:
        return 0.0
    rads = np.deg2rad(clean)
    return float(math.degrees(math.atan2(np.sin(rads).mean(),
                                         np.cos(rads).mean())) % 360)


def _largest_polygon(geom) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    geom = make_valid(geom)
    if isinstance(geom, Polygon):
        return geom
    parts = [g for g in getattr(geom, "geoms", [])
             if isinstance(g, (Polygon, MultiPolygon))]
    flat = [p for g in parts
            for p in (g.geoms if isinstance(g, MultiPolygon) else [g])]
    return max(flat, key=lambda p: p.area) if flat else None


def _state_to_polygon(state_vec: np.ndarray) -> Polygon | None:
    """Convert a (2*n_vertex, 1) or (2*n_vertex,) state vector to a shapely Polygon."""
    v = np.asarray(state_vec).ravel()
    if len(v) < 6:
        return None
    return _largest_polygon(Polygon(np.c_[v[0::2], v[1::2]]))


# ---------------------------------------------------------------------------
# § normalized_innovation  (forecast-dependent — assimilation agent only)
# ---------------------------------------------------------------------------

def normalized_innovation(
    forecast_ensemble: np.ndarray,
    obs_vec: np.ndarray,
    vsize_m: float,
    valid_mask: np.ndarray | None = None,
) -> float:
    """
    Measure how surprising the observation is relative to the forecast ensemble.

    Score ≈ 1  → the observation is consistent with the ensemble spread.
    Score >> 1 → the observation is far outside what the ensemble predicted.
    Score = 0  → all valid members are identical (degenerate ensemble).

    Defined as ||innovation|| / (||ensemble_spread|| + vsize_m), where:
      innovation      = obs - ensemble_mean  (forecast-space distance)
      ensemble_spread = mean column norm of (Z - Z_mean)

    Args:
        forecast_ensemble: (n_states, N) zkphat from run_ensemble
        obs_vec:           (n_states, 1) or (n_states,) observed state
        vsize_m:           Observation noise std (m) — the denominator floor
        valid_mask:        (N,) bool; None = all members valid

    Returns:
        float >= 0
    """
    Z   = np.asarray(forecast_ensemble)                       # (n_states, N)
    obs = np.asarray(obs_vec).ravel()[:, np.newaxis]          # (n_states, 1)

    if valid_mask is not None:
        Z = Z[:, np.asarray(valid_mask, dtype=bool)]
    if Z.shape[1] == 0:
        return float("inf")

    z_mean    = Z.mean(axis=1, keepdims=True)                 # (n_states, 1)
    innovation = obs - z_mean                                  # (n_states, 1)
    inn_norm   = float(np.linalg.norm(innovation))

    # Ensemble spread: mean column norm of anomalies
    Z_anom  = Z - z_mean                                      # (n_states, Ne)
    spread  = float(np.linalg.norm(Z_anom, axis=0).mean())   # scalar

    # denom = spread + float(vsize_m)
    denom = np.sqrt(spread**2 + Z.shape[0] * float(vsize_m)**2)   # both on the 40-number scale
    return inn_norm / denom if denom > 0 else float("inf")


# An innovation above this is a disagreement between forecast and observation.
# One constant for every consumer: the assimilation policy's "surprising" cut, the
# observation agent's streak count and the run metrics used to disagree (2.0 vs 1.5).
DISAGREEMENT_THRESHOLD = 2.0


def innovation_direction(forecast_ensemble: np.ndarray, obs_vec: np.ndarray) -> int:
    """+1 if the observation is larger than the forecast mean, -1 if smaller, 0 if
    either cannot be measured. "Missed in the same direction" means the same sign on
    consecutive cycles: a forecast that keeps under-predicting has drifted, one that
    misses high and then low has not."""
    try:
        Z = np.asarray(forecast_ensemble)
        mean_poly = _state_to_polygon(Z.mean(axis=1))
        obs_poly = _state_to_polygon(obs_vec)
        if mean_poly is None or obs_poly is None:
            return 0
        diff = obs_poly.area - mean_poly.area
        return 0 if diff == 0 else (1 if diff > 0 else -1)
    except Exception:
        return 0


def signed_innovation(magnitude: float, direction: int) -> float:
    """Normalized innovation carrying the miss direction in its sign (drift_history)."""
    return float(magnitude) * (-1.0 if direction < 0 else 1.0)


def consecutive_same_direction(history, threshold: float = DISAGREEMENT_THRESHOLD) -> int:
    """Length of the tail of `history` (signed innovations, oldest first) in which
    every entry is a disagreement (|v| > threshold) in the same direction."""
    count, sign = 0, 0
    for v in reversed(list(history or [])):
        if abs(v) <= threshold:
            break
        s = 1 if v > 0 else -1
        if sign and s != sign:
            break
        sign = s
        count += 1
    return count


# ---------------------------------------------------------------------------
# § contains_previous  (forecast-independent)
# ---------------------------------------------------------------------------

def contains_previous(
    perimeter: Polygon,
    prev_perimeter: Polygon,
    tol: float = 0.90,
) -> bool:
    """
    Check whether the new perimeter contains (most of) the previous one.

    Fires virtually never shrink, so a new perimeter that does not contain the
    previous one is likely a bad observation. The `tol` fraction allows for
    minor GPS/mapping noise at the edge.

    Args:
        perimeter:      New observation polygon (EPSG:5070, metres)
        prev_perimeter: Previous accepted polygon (EPSG:5070, metres)
        tol:            Fraction of prev_perimeter area that must fall inside
                        the new perimeter (0.90 = 90 % threshold)

    Returns:
        True if the containment fraction >= tol, or if prev_perimeter is None/empty.
    """
    if prev_perimeter is None or prev_perimeter.is_empty:
        return True   # no previous observation to check against
    if perimeter is None or perimeter.is_empty:
        return False

    intersection = perimeter.intersection(prev_perimeter)
    if intersection.is_empty:
        return False

    fraction = intersection.area / prev_perimeter.area
    return fraction >= tol


# ---------------------------------------------------------------------------
# § growth_plausible  (forecast-independent)
# ---------------------------------------------------------------------------

# Physical upper bound: ROS ~200 m/min is an extreme crown fire (e.g. 2003 Canberra).
# Using 300 m/min as a hard ceiling to catch implausible perimeter jumps.
MAX_SPREAD_RATE_M_PER_MIN = 300.0


def growth_plausible(
    perimeter: Polygon,
    prev_perimeter: Polygon,
    dt_minutes: float,
    wind_speed_mph: float = 0.0,
    max_rate_m_per_min: float = MAX_SPREAD_RATE_M_PER_MIN,
) -> bool:
    """
    Check whether the implied spread rate is physically possible.

    Compares the equivalent-radius growth between the two perimeters against a
    wind-scaled ceiling (see spread_ceiling).

    Deliberately permissive: it is a sanity check for gross errors — a perimeter
    from the wrong fire, a units mix-up, a decimal slip — not a tight bound on
    spread. A false rejection throws away real data, which costs more than
    letting a merely fast-looking perimeter through. Displacement, where the
    perimeter is the right size but in the wrong place, is caught by
    contains_previous rather than here.

    Args:
        perimeter:         New observation polygon (EPSG:5070, metres)
        prev_perimeter:    Previous accepted polygon (EPSG:5070, metres)
        dt_minutes:        Time elapsed between the two observations (minutes)
        wind_speed_mph:    Mean wind speed for the interval (mph, 0 = calm)
        max_rate_m_per_min: Hard upper ceiling regardless of wind

    Returns:
        True if the spread rate is physically plausible.
    """
    if prev_perimeter is None or prev_perimeter.is_empty:
        return True
    if perimeter is None or perimeter.is_empty:
        return False
    if dt_minutes <= 0:
        return True   # no time elapsed: can't judge

    r_new  = math.sqrt(perimeter.area      / math.pi)
    r_prev = math.sqrt(prev_perimeter.area / math.pi)
    growth_m = max(0.0, r_new - r_prev)
    rate_m_per_min = growth_m / dt_minutes

    return rate_m_per_min <= spread_ceiling(wind_speed_mph, max_rate_m_per_min)


# Ceiling at calm, and how much each mph of 20-ft wind adds. Roughly linear in wind,
# which is the shape Rothermel's spread model gives over the range that matters here:
#   calm -> 30 m/min, 10 mph -> 130, 25 mph -> 280, 27+ mph -> capped at 300.
CALM_RATE_M_PER_MIN = 30.0
RATE_PER_MPH = 10.0


def spread_ceiling(wind_speed_mph: float,
                   max_rate_m_per_min: float = MAX_SPREAD_RATE_M_PER_MIN) -> float:
    """Fastest equivalent-radius growth (m/min) treated as physically possible."""
    return min(max_rate_m_per_min,
               CALM_RATE_M_PER_MIN + RATE_PER_MPH * max(0.0, wind_speed_mph))


# ---------------------------------------------------------------------------
# § The numbers behind the True/False checks (for the LLM policies)
# Same math as contains_previous / growth_plausible / agrees_with_firms, which are left
# untouched so the rule-based behaviour cannot change. Each returns None when the
# matching check has nothing to judge.
# ---------------------------------------------------------------------------

def containment_fraction(perimeter: Polygon | None,
                         prev_perimeter: Polygon | None) -> float | None:
    """Fraction of the previous perimeter's area inside the new one (contains_previous
    is True when this is >= its tol, 0.90)."""
    if prev_perimeter is None or prev_perimeter.is_empty or prev_perimeter.area <= 0:
        return None
    if perimeter is None or perimeter.is_empty:
        return 0.0
    return float(perimeter.intersection(prev_perimeter).area / prev_perimeter.area)


def implied_spread_rate(perimeter: Polygon | None, prev_perimeter: Polygon | None,
                        dt_minutes: float) -> float | None:
    """Equivalent-radius growth rate in m/min (growth_plausible compares it with
    spread_ceiling(wind))."""
    if (prev_perimeter is None or prev_perimeter.is_empty or perimeter is None
            or perimeter.is_empty or dt_minutes <= 0):
        return None
    r_new = math.sqrt(perimeter.area / math.pi)
    r_prev = math.sqrt(prev_perimeter.area / math.pi)
    return max(0.0, r_new - r_prev) / dt_minutes


def firms_inside(perimeter: Polygon | None,
                 hotspots_wgs84: list[tuple[float, float]] | None,
                 buffer_m: float = 500.0) -> tuple[int, int] | None:
    """(hotspots inside the buffered perimeter, total hotspots). agrees_with_firms is
    True when at least one is inside."""
    if not hotspots_wgs84:
        return None
    if perimeter is None or perimeter.is_empty:
        return 0, len(hotspots_wgs84)
    try:
        import pyproj
        from shapely.geometry import Point
        transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
        buffered = perimeter.buffer(buffer_m)
        inside = sum(buffered.contains(Point(*transformer.transform(lon, lat)))
                     for lon, lat in hotspots_wgs84)
        return int(inside), len(hotspots_wgs84)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# § agrees_with_firms  (forecast-independent)
# ---------------------------------------------------------------------------

def _hotspot_timestamps(df, dt_col: str = "acq_datetime"):
    """Acquisition timestamps from a FIRMS table, as a tz-naive pandas Series.

    FIRMS downloads carry `acq_date` plus `acq_time` as an HHMM integer (945 means
    09:45), not a single datetime column. data/border2_inputs/firms_hotspots.csv is
    in that raw form, so accept either shape. Returns None if neither is present.
    """
    import pandas as pd

    if dt_col in df.columns:
        ts = pd.to_datetime(df[dt_col], errors="coerce")
    elif "acq_date" in df.columns and "acq_time" in df.columns:
        hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
        ts = pd.to_datetime(df["acq_date"].astype(str) + " " + hhmm,
                            format="%Y-%m-%d %H%M", errors="coerce")
    elif "acq_date" in df.columns:
        ts = pd.to_datetime(df["acq_date"], errors="coerce")
    else:
        return None

    if getattr(ts.dtype, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    return None if ts.isna().all() else ts


def load_hotspots(
    path: str,
    start: datetime,
    end: datetime,
    source_col: str = "source",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    dt_col: str = "acq_datetime",
    buffer_hours: float = 2.0,
) -> list[tuple[float, float]] | None:
    """
    Load FIRMS hotspot coordinates from a CSV file, filtered to the time window.

    Returns a list of (lon, lat) tuples in WGS84, or None if the file cannot
    be read or the filtered result is empty.

    Args:
        path:          Path to the FIRMS CSV (output of border2_prepare_data.ipynb)
        start:         Window start (tz-aware or naive; matched naively if naive)
        end:           Window end
        source_col:    Column that identifies the source (VIIRS / MODIS); not filtered
        lat_col:       Latitude column name
        lon_col:       Longitude column name
        dt_col:        Datetime column name (parsed by pandas)
        buffer_hours:  Hours of padding beyond [start, end] to catch near-window detections
    """
    try:
        import pandas as pd
        df = pd.read_csv(path)
    except Exception:
        return None

    ts = _hotspot_timestamps(df, dt_col)   # already tz-naive
    if ts is None:
        return None
    start_naive = start.replace(tzinfo=None) if hasattr(start, "tzinfo") and start.tzinfo else start
    end_naive   = end.replace(tzinfo=None)   if hasattr(end,   "tzinfo") and end.tzinfo   else end
    buf = pd.Timedelta(hours=buffer_hours)
    mask = (ts >= pd.Timestamp(start_naive) - buf) & (ts <= pd.Timestamp(end_naive) + buf)
    sub = df[mask]
    if sub.empty or lat_col not in sub.columns or lon_col not in sub.columns:
        return None

    return list(zip(sub[lon_col], sub[lat_col]))


def agrees_with_firms(
    perimeter: Polygon,
    hotspots_wgs84: list[tuple[float, float]] | None,
    buffer_m: float = 500.0,
) -> bool | None:
    """
    Check whether satellite hotspots fall inside (or near) the observed perimeter.

    This is forecast-independent: it only compares the observation against
    satellite active-fire detections.

    Args:
        perimeter:        Observed polygon in EPSG:5070 (metres)
        hotspots_wgs84:   List of (lon, lat) tuples in WGS84 from load_hotspots,
                          or None if no detections are available.
        buffer_m:         Buffer (m) added to the perimeter before checking;
                          accounts for VIIRS/MODIS pixel-centre offset (~375 m / ~500 m)

    Returns:
        True  — at least one hotspot falls inside the buffered perimeter
        False — hotspots exist but none fall inside
        None  — no hotspots available for this window (can't judge)
    """
    if hotspots_wgs84 is None or len(hotspots_wgs84) == 0:
        return None
    if perimeter is None or perimeter.is_empty:
        return False

    # Reproject hotspots from WGS84 to EPSG:5070 for spatial comparison
    try:
        import pyproj
        from shapely.ops import transform as shp_transform
        transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070",
                                                   always_xy=True)
        buffered = perimeter.buffer(buffer_m)
        for lon, lat in hotspots_wgs84:
            x, y = transformer.transform(lon, lat)
            from shapely.geometry import Point
            if buffered.contains(Point(x, y)):
                return True
        return False
    except Exception:
        return None   # treat reprojection failure as "no data"


# ---------------------------------------------------------------------------
# § wind_shift  (forecast-independent)
# ---------------------------------------------------------------------------

def _is_static_fallback(weather: dict | None) -> bool:
    """True if a weather window is firemap's static fallback, not real readings.
    Same test as agents.weather._is_fallback, kept here so checks has no agent import."""
    if not weather:
        return False
    if weather.get("used_fallback") is not None:
        return bool(weather["used_fallback"])
    return (list(weather.get("wind_speeds", [])) == [10.0]
            and list(weather.get("wind_directions", [])) == [225.0])


def wind_shift(
    weather_prev: dict | None,
    weather_now: dict,
    deg_thresh: float = 45.0,
    speed_thresh_mph: float = 10.0,
) -> bool:
    """
    Detect a significant wind shift between two consecutive weather windows.

    A shift is flagged when the direction rotates by more than `deg_thresh`
    degrees OR the speed changes by more than `speed_thresh_mph` mph.

    Args:
        weather_prev:      Weather dict from the previous cycle's cache["weather_last"],
                           or None if this is the first cycle.
        weather_now:       Weather dict from the current fetch_weather call.
        deg_thresh:        Direction change threshold (degrees; default 45°)
        speed_thresh_mph:  Speed change threshold (mph; default 10 mph)

    Returns:
        True if a wind shift is detected.
    """
    if weather_prev is None:
        return False   # no previous window to compare

    # The static fallback (10 mph from 225 deg) is not a reading, so a jump to or
    # from it is not a wind shift. Without this, one cycle on the fallback reads as
    # a sharp shift twice: going onto it, and coming off it the cycle after.
    if _is_static_fallback(weather_prev) or _is_static_fallback(weather_now):
        return False

    # mean_speed / mean_direction_deg skip missing readings; a real RAWS window
    # often has gaps, and np.mean over them raises.
    spd_prev = mean_speed(weather_prev.get("wind_speeds"))
    spd_now  = mean_speed(weather_now.get("wind_speeds"))
    dir_prev = mean_direction_deg(weather_prev.get("wind_directions"))
    dir_now  = mean_direction_deg(weather_now.get("wind_directions"))

    spd_delta = abs(spd_now - spd_prev)

    # Circular difference (always in [0, 180])
    raw_diff = abs(dir_now - dir_prev) % 360
    dir_delta = min(raw_diff, 360 - raw_diff)

    return dir_delta >= deg_thresh or spd_delta >= speed_thresh_mph

# ---------------------------------------------------------------------------
# § Divergence invariant — a check on the analysis, not on the decision
#
# The other three invariants in this system constrain how an OBSERVATION is
# used. None of them looks at what the filter produces, and a policy can select
# a defensible action at every individual cycle and still drive the state to
# somewhere impossible: repeatedly inflating a rank-deficient covariance has
# nothing to pull it back. That is a property of the guardrail set rather than
# of any one decision, so the check belongs on the output.
#
# Two ways an analysis can be wrong regardless of the reasoning behind it:
#
#   it moved further than a fire could have spread in the interval, or
#   its area changed by orders of magnitude.
#
# Both bounds are deliberately loose. This is a divergence detector, not an
# accuracy test -- a false trip discards a real correction, which costs more
# than letting a merely surprising analysis through.
# ---------------------------------------------------------------------------

# A centroid cannot outrun the fire's own leading edge, so the spread ceiling
# over the interval is already a generous bound on how far it may travel.
CENTROID_SLACK = 1.0

# Two orders of magnitude in either direction. The Border 2 fire grew sevenfold
# between two successive perimeters, so the trip point sits an order of
# magnitude above the largest real growth this twin has been asked to track.
AREA_RATIO_LIMIT = 100.0


class DivergenceVerdict:
    """Why an analysis was or was not judged divergent, with the numbers behind it.

    Plain class rather than a NamedTuple so that adding a measurement later cannot
    change the meaning of positional unpacking at an existing call site.
    """

    __slots__ = ("ok", "reason", "centroid_move_m", "centroid_limit_m", "area_ratio")

    def __init__(self, ok: bool, reason: str, centroid_move_m: float | None = None,
                 centroid_limit_m: float | None = None, area_ratio: float | None = None):
        self.ok = ok
        self.reason = reason
        self.centroid_move_m = centroid_move_m
        self.centroid_limit_m = centroid_limit_m
        self.area_ratio = area_ratio

    def as_dict(self) -> dict:
        """The form written into a cycle's metrics and the decision record."""
        return {"ok": self.ok, "reason": self.reason,
                "centroid_move_m": self.centroid_move_m,
                "centroid_limit_m": self.centroid_limit_m,
                "area_ratio": self.area_ratio}

    def __repr__(self) -> str:          # pragma: no cover - debugging aid
        return f"DivergenceVerdict(ok={self.ok}, reason={self.reason!r})"


def analysis_diverged(
    analysis_state,
    prior_state,
    dt_minutes: float,
    wind_speed_mph: float = 0.0,
    max_rate_m_per_min: float = MAX_SPREAD_RATE_M_PER_MIN,
    area_ratio_limit: float = AREA_RATIO_LIMIT,
) -> DivergenceVerdict:
    """Judge whether an analysis is physically possible, given where it started.

    Compares the analysis against the PRIOR -- where the state actually was before
    the update -- rather than against the observation, because the observation has
    already been judged by the observation agent and may itself have been rejected
    and replaced.

    Returns ok=True whenever there is not enough to judge on. Every caller treats a
    trip as grounds for discarding a correction, so an unjudgeable case has to pass:
    a guardrail that fires when it cannot see is worse than one that stays quiet.

    Args:
        analysis_state:  state vector the filter produced this cycle
        prior_state:     aligned prior the update started from
        dt_minutes:      length of the interval just forecast (minutes)
        wind_speed_mph:  mean wind over that interval (mph, 0 = calm)
        max_rate_m_per_min: hard ceiling on spread regardless of wind
        area_ratio_limit:   factor, in either direction, treated as divergence

    Returns:
        A DivergenceVerdict. ok=False means the analysis should not be kept.
    """
    new = _state_to_polygon(analysis_state)
    old = _state_to_polygon(prior_state)
    if new is None or old is None or new.is_empty or old.is_empty:
        return DivergenceVerdict(True, "no usable geometry on one side; cannot judge")

    area_ratio = None
    if old.area > 0 and new.area > 0:
        area_ratio = float(new.area / old.area)

    centroid_move = centroid_limit = None
    if dt_minutes > 0:
        centroid_move = float(new.centroid.distance(old.centroid))
        centroid_limit = (CENTROID_SLACK * dt_minutes
                          * spread_ceiling(wind_speed_mph, max_rate_m_per_min))

    if centroid_move is not None and centroid_move > centroid_limit:
        return DivergenceVerdict(
            False,
            (f"analysis centroid moved {centroid_move / 1000:.1f} km in "
             f"{dt_minutes / 60:.1f} h, beyond the {centroid_limit / 1000:.1f} km a "
             f"fire could spread at {wind_speed_mph:.1f} mph"),
            centroid_move, centroid_limit, area_ratio)

    if area_ratio is not None and (area_ratio > area_ratio_limit
                                   or area_ratio < 1.0 / area_ratio_limit):
        return DivergenceVerdict(
            False,
            (f"analysis area changed by a factor of {area_ratio:.3g}, beyond the "
             f"{area_ratio_limit:g}x treated as possible in one cycle"),
            centroid_move, centroid_limit, area_ratio)

    return DivergenceVerdict(True, "analysis within physical bounds",
                             centroid_move, centroid_limit, area_ratio)
