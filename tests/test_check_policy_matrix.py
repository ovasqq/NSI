from collections import Counter
import json
import sqlite3
from types import SimpleNamespace

import pytest

from experiments import benchmark_check_policy_matrix as matrix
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


def test_resume_test_modes_from_json_reuses_cached_trial(monkeypatch):
    args = SimpleNamespace(seed=731109)
    bench = matrix.Benchmark(args, None, None, None)
    monkeypatch.setattr(bench, "prepare", lambda case: None)
    case = SimpleNamespace(key="test_16_dense_0", query=SimpleNamespace(n=16))
    entry = SimpleNamespace(density="dense")
    modes = json.loads(json.dumps([
        ("dfs_off", "dfs", "skip", 0, False), ("dfs_rule", "dfs", "full", 16, False),
    ]))
    cached = {"query": case.key, "mode": "dfs_off", "repeat": 0}
    ran = []

    def timed(case, prepared, ranker, selector, gates, thresholds, mode, config):
        ran.append(mode[0])
        return {"query": case.key, "mode": mode[0], "outcome": "sat", "solved": True,
                "trigger_calls": 1}

    monkeypatch.setattr(matrix, "timed", timed)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE trials (split TEXT, query TEXT, repeat INTEGER, mode TEXT, row TEXT,"
                   " PRIMARY KEY (split,query,repeat,mode))")
        db.execute("INSERT INTO trials VALUES (?, ?, ?, ?, ?)",
                   ("test", case.key, 0, "dfs_off", json.dumps(cached)))
        rows = bench.evaluate([(case, entry)], modes, {}, {}, 2., 1, "test", db)
        assert ran == ["dfs_rule"]
        assert cached in rows
        assert bench.evaluate([(case, entry)], modes, {}, {}, 2., 1, "test", db) == rows
        assert ran == ["dfs_rule"]
