"""
Run ONE FARSITE sub-step from the Border 2 seed perimeter and show what is in the
_Perimeters.shp it writes: how many features, their attributes (time fields), their
geometry types and areas, and what the old and new output parsers each take from it.

    PYTHONPATH=src:. python tools/inspect_farsite_output.py
    PYTHONPATH=src:. python tools/inspect_farsite_output.py --minutes 30 --spot 0.5
    PYTHONPATH=src:. python tools/inspect_farsite_output.py --chain 52   # whole cycle 1

--chain N runs N consecutive sub-steps the way forward_pass_farsite_multistep does,
continuing from the new parser's polygon, and reports every sub-step whose file
holds more than one feature, with what the old parser would have taken there.

Takes seconds. Files are kept in --tmp-dir (default /tmp/farsite_inspect) so they
can be opened in QGIS if needed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union

import orchestrator  # noqa: F401  -- puts src/ on sys.path
import farsite
from geometry import validate_geom
from orchestrator import adapter, replay

ACRE = 4046.86


def old_parser(path):
    gdf = gpd.read_file(path)
    if len(gdf) == 0:
        return None
    try:
        return Polygon(gdf["geometry"][0].coords)
    except Exception as e:                                  # what made members "fail"
        return f"raised {type(e).__name__}: {e}"


def _feature_areas(gdf):
    out = []
    for g in gdf.geometry:
        try:
            p = (Polygon(g.coords) if g.geom_type == "LineString"
                 else max(polygonize(unary_union(g)), key=lambda q: q.area))
            out.append(p.area / ACRE)
        except Exception:
            out.append(float("nan"))
    return out


def chain(poly, params, start, lcp, n_steps) -> int:
    """Run n_steps sub-steps back to back, continuing from the largest polygon."""
    multi, first_bad = 0, None
    print(f"\nchaining {n_steps} sub-steps of {params['dt']} from {poly.area / ACRE:,.0f} ac")
    print(f"{'step':>4} {'feat':>4}  {'largest ac':>10}  {'feature-0 ac':>12}  fire types")
    for k in range(n_steps):
        t = start + k * params["dt"]
        f = farsite.Farsite(poly, params, t, lcppath=str(lcp), dist_res=150, perim_res=150)
        f.run(timeout=5, ncores=1)
        shp = f.outpath + "_Perimeters.shp"
        if not Path(shp).exists():
            print(f"{k:>4}  no output; stopping")
            break
        gdf = gpd.read_file(shp)
        areas = _feature_areas(gdf)
        types = list(gdf["Fire_Type"]) if "Fire_Type" in gdf.columns else []
        new = f.output_geom()
        if new is None:
            print(f"{k:>4} {len(gdf):>4}  output_geom() returned None; geometry types "
                  f"{list(gdf.geom_type)}, closed: "
                  f"{[getattr(g, 'is_closed', None) for g in gdf.geometry]}; stopping")
            break
        if len(gdf) > 1:
            multi += 1
            first_bad = first_bad if first_bad is not None else k
            print(f"{k:>4} {len(gdf):>4}  {new.area / ACRE:>10,.0f}  {areas[0]:>12,.0f}  "
                  f"{types}  all areas: {[round(x) for x in areas]}")
        elif k % 10 == 0:
            print(f"{k:>4} {len(gdf):>4}  {new.area / ACRE:>10,.0f}  {areas[0]:>12,.0f}  {types}")
        poly = new
    print(f"\nfinal (new parser): {poly.area / ACRE:,.0f} ac after {k + 1} sub-steps; "
          f"{multi} sub-step(s) wrote more than one feature"
          + (f", first at step {first_bad}" if first_bad is not None else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=30, help="sub-step length")
    ap.add_argument("--spot", type=float, default=0.0, help="FARSITE_SPOT_PROBABILITY")
    ap.add_argument("--rh", type=int, default=8)
    ap.add_argument("--wind-mph", type=float, default=9.0)
    ap.add_argument("--wind-dir", type=float, default=80.0)
    ap.add_argument("--tmp-dir", type=Path, default=Path("/tmp/farsite_inspect"))
    ap.add_argument("--chain", type=int, default=0,
                    help="run this many consecutive sub-steps and summarise them")
    a = ap.parse_args()

    a.tmp_dir.mkdir(parents=True, exist_ok=True)
    farsite.FARSITE_TMP_DIR = a.tmp_dir
    farsite.FARSITE_SPOT_PROBABILITY = a.spot
    lcp = a.tmp_dir / Path(adapter.LCP_PATH).name
    if not lcp.exists():
        shutil.copy2(adapter.LCP_PATH, lcp)

    seed = gpd.read_file(replay.PERIMETER_FILE).to_crs(5070).geometry.iloc[replay.SELECTED_IDX[0]]
    poly = validate_geom(seed)
    start = dt.datetime(2025, 1, 23, 18, 22)
    params = {"windspeed": int(a.wind_mph), "winddirection": int(a.wind_dir),
              "temperature": 66, "humidity": a.rh, "dt": dt.timedelta(minutes=a.minutes)}

    if a.chain:
        return chain(poly, params, start, lcp, a.chain)

    f = farsite.Farsite(poly, params, start, lcppath=str(lcp), dist_res=150, perim_res=150)
    print(f"config: {f.configpath}\n" + "\n".join(
        l for l in f.config.tostring().splitlines()
        if l.startswith(("FARSITE_TIMESTEP", "FARSITE_SPOT_PROB", "FARSITE_START", "FARSITE_END"))))
    f.run(timeout=5, ncores=1)

    shp = f.outpath + "_Perimeters.shp"
    if not Path(shp).exists():
        print(f"\nno perimeter file written ({shp}); see {a.tmp_dir}/farsite_logs")
        return 1
    gdf = gpd.read_file(shp)
    print(f"\n{shp}\n{len(gdf)} feature(s); columns: {list(gdf.columns)}")
    print(f"ignition (seed) area: {poly.area / ACRE:,.0f} ac\n")
    for i, row in gdf.iterrows():
        g = row.geometry
        try:
            area = Polygon(g.coords).area / ACRE if g.geom_type == "LineString" else g.area / ACRE
        except Exception:
            area = float("nan")
        attrs = {k: row[k] for k in gdf.columns if k != "geometry"}
        print(f"  [{i}] {g.geom_type:16s} parts={len(getattr(g, 'geoms', [g]))} "
              f"area≈{area:,.0f} ac  {attrs}")

    old = old_parser(shp)
    new = f.output_geom()
    print("\nold parser (feature 0):",
          old if isinstance(old, str) else f"{old.area / ACRE:,.0f} ac" if old else None)
    print("new parser (largest)  :", f"{new.area / ACRE:,.0f} ac" if new else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())