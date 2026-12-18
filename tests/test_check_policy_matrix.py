from collections import Counter
from types import SimpleNamespace

import pytest

from experiments.benchmark_check_policy_matrix import calibrate
from experiments.check_policy_report import paired_report


def test_calibration_compares_learned_to_the_selected_delay():
    labels = [
        dict(ranker=rank, delay=delay, useful=bool(i), gain_ms=5 if i else -1, features=[i] * 11)
        for rank in ("dfs", "neugn") for delay in (0, 16) for i in (0, 1)
    ]

    passes = []

    def evaluate(cases, modes, gates, thresholds, seconds, repeats, split, db, *, mode_order, progress):
        assert split == "validation"
        assert set(modes) <= set(mode_order)
        passes.append(modes)
        return [
            dict(mode=name, outcome="sat", solved=True, deadline=seconds,
                 seconds=.3 if delay == 16 else .6, checks=int(policy != "skip"))
            for name, _, policy, delay, _ in modes
        ]

    bench = SimpleNamespace(args=SimpleNamespace(delays=(0, 16), seconds=1., validation_repeats=1),
                            evaluate=evaluate)
    report = calibrate(bench, labels, [], None)
    assert Counter(mode[2] for mode in report["modes"]) == {"skip": 2, "full": 2, "light_domains": 2}
    assert len(passes) == 2
    assert {mode[2] for mode in passes[0]} == {"full", "skip"}
    assert {(mode[2], mode[3]) for mode in passes[1]} == {("light_domains", 16)}
    assert len(report["validation"]) == sum(map(len, passes))
    for rank in ("dfs", "neugn"):
        assert report["selected"][rank]["rule"] == f"{rank}_rule16"
        assert report["selected"][rank]["learned"].startswith(f"{rank}_16_")
        assert f"{rank}_learned" in report["thresholds"]


def test_paired_summary_charges_timeout_and_keeps_missing_counters_visible():
    def row(mode, query, outcome, seconds, **kwargs):
        return dict(mode=mode, query=query, repeat=0, outcome=outcome, seconds=seconds,
                    deadline=1, **kwargs)

    rows = [row("base", 1, "timeout", 1.4), row("model", 1, "sat", .4, checks=2, cuts=1),
            row("base", 2, "unsat", .2, checks=0), row("model", 2, "unsat", .3, checks=1)]
    summary = paired_report(rows, [("model", "base")], bootstrap=10)
    assert summary["paired"]["model_vs_base"]["mean_ms_saved"] == pytest.approx(250.)
    assert summary["paired"]["model_vs_base"]["gained"] == 1
    assert summary["modes"]["base"]["counter_trials"] == 1
    assert summary["modes"]["model"]["checks"] == 3
    with pytest.raises(ValueError, match="Duplicate"):
        paired_report(rows + [rows[-1]], [])
