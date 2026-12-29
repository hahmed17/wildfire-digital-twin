"""The Experiment 4 seed replicates are queued, once each, after the 20 revision arms."""
from orchestrator import run_arms


def _keys(arms):
    return [(p, s, n, sd) for _, p, s, n, sd in arms]


def test_six_seed_replicates_follow_the_original_twenty():
    arms = run_arms.REVISION_ARMS
    assert len(arms) == 26
    tail = arms[20:]
    assert {(p, s, sd) for _, p, s, _, sd in tail} == {
        (p, s, sd) for sd in (2345, 3456)
        for p, s in (("rule", "clean"), ("rule", "shifted_obs"), ("fixed", "shifted_obs"))}
    assert all(n == 300 for _, _, _, n, _ in tail)


def test_no_arm_is_queued_twice():
    keys = _keys(run_arms.REVISION_ARMS)
    assert len(keys) == len(set(keys))
    labels = [a[0] for a in run_arms.REVISION_ARMS]
    assert len(labels) == len(set(labels))


def test_the_first_twenty_are_unchanged():
    # _already_done skips these on relaunch, so they must keep their keys
    first = _keys(run_arms.REVISION_ARMS[:20])
    assert ("fixed", "clean", 300, 2345) in first
    assert ("llm", "clean", 4, run_arms.SEED) in first
    assert ("fixed-infl2.0", "clean", 300, run_arms.SEED) in first
