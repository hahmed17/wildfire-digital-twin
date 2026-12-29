"""Fixed-inflation control arms (patch 10).

The rule and LLM policies inflate at every clean Border 2 cycle, so the controls
inflate by a constant factor with no decision. These tests pin that the control
really is FixedPolicy plus inflation and nothing else, and that run_arms queues it
under a name that _already_done cannot confuse with plain "fixed".
"""
from __future__ import annotations

import pytest

from orchestrator import replay, run_arms
from orchestrator.agents import assimilation as A
from orchestrator.agents import observation as O
from orchestrator.agents import weather as W
from orchestrator.state import BASELINE


@pytest.mark.parametrize("name,factor", [("fixed-infl1.4", 1.4), ("fixed-infl2.0", 2.0)])
def test_policy_family_builds_fixed_plus_inflation(name, factor):
    obs_p, wx_p, as_p = replay.policy_family(name)
    assert type(obs_p) is O.FixedPolicy
    assert type(wx_p) is W.FixedPolicy
    assert isinstance(as_p, A.FixedInflatePolicy)
    v = as_p.decide({}, None)
    assert v.action == "inflate_and_assimilate"
    assert v.inflation == pytest.approx(factor)
    # Same noise as FixedPolicy, so the only difference from fixed/clean is inflation.
    assert v.vsize_m == BASELINE["vsize_m"]
    assert v.wsize_m == BASELINE["wsize_m"]


def test_policy_family_still_builds_the_original_three():
    assert type(replay.policy_family("fixed")[2]) is A.FixedPolicy
    assert type(replay.policy_family("rule")[2]) is A.RulePolicy


@pytest.mark.parametrize("bad", ["fixed-infl", "fixed-infl0.5", "fixed-infl3.5",
                                 "fixedinfl1.4", "rules"])
def test_policy_family_rejects_bad_names(bad):
    with pytest.raises(ValueError):
        replay.policy_family(bad)


def test_revision_set_queues_both_controls_after_the_original_18_at_the_shared_seed():
    # Positions 18-19: the Experiment 4 seed replicates are appended after them.
    tail = run_arms.REVISION_ARMS[18:20]
    assert [a[1] for a in tail] == ["fixed-infl1.4", "fixed-infl2.0"]
    for _, _, scenario, n, seed in tail:
        assert (scenario, n, seed) == ("clean", 300, run_arms.SEED)
    # The original 18 arms are unchanged and still come first.
    assert run_arms.REVISION_ARMS[17][0] == "llm/clean@4 (E5 pilot)"


def test_already_done_does_not_mistake_fixed_clean_for_a_control(tmp_path):
    import json
    d = tmp_path / "fixed_clean_abcd1234"
    d.mkdir()
    (d / "metrics.json").write_text("{}")
    (d / "config.json").write_text(json.dumps(
        {"ensemble_size_override": 300, "seed": run_arms.SEED}))
    assert run_arms._already_done(tmp_path, "fixed", "clean", 300, run_arms.SEED) == d
    assert run_arms._already_done(tmp_path, "fixed-infl1.4", "clean", 300,
                                  run_arms.SEED) is None
