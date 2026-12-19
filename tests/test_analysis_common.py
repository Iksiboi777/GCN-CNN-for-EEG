"""Guards for scripts/analysis: run resolution, missing-report handling, spread statistics.

Hermetic: builds tiny Results/ and Errors/ trees in tmp_path and points the helper at them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

import _common as C  # noqa: E402
import aggregate_results  # noqa: E402


def _make_run(root: Path, model: str, name: str) -> None:
    (root / model / name).mkdir(parents=True)


def _report(path: Path, accuracy: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"Model: X\nArgs: {{'selection_criterion': 'accuracy'}}\n"
                    f"    accuracy                           {accuracy}      3394\n")


def test_attempt_is_matched_by_number_not_substring(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    _make_run(tmp_path, "GCN_DE_1s", "Attempt_14_LOSO_Parallel")
    _make_run(tmp_path, "GCN_DE_1s", "Attempt_140_Phase2")
    assert C.resolve_run(14, "GCN_DE_1s").name == "Attempt_14_LOSO_Parallel"
    assert C.resolve_run("Attempt_140", "GCN_DE_1s").name == "Attempt_140_Phase2"
    with pytest.raises(SystemExit):  # 1 is a prefix of 14 and 140 but is not an attempt
        C.resolve_run(1, "GCN_DE_1s")


def test_attempt_shared_by_two_models_must_be_disambiguated(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    _make_run(tmp_path, "GCN_DE_1s", "Attempt_7_LOSO_Parallel")
    _make_run(tmp_path, "GraphSAGE_DE_1s", "Attempt_7_LOSO_Parallel")
    with pytest.raises(SystemExit, match="ambiguous"):
        C.resolve_run(7)
    assert C.resolve_run(7, "graphsage_de_1s").model == "GraphSAGE_DE_1s"


def test_missing_reports_are_excluded_from_the_mean_not_counted_as_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "ERRORS", tmp_path)
    run = C.Run("GCN_DE_1s", "Attempt_9_LOSO_Parallel")
    _report(run.errors / "Subject_1" / "classification_report.txt", "0.80")
    _report(run.errors / "Subject_2" / "classification_report.txt", "0.60")
    aggregate_results.summarise_loso(run, per_subject=False)
    out = capsys.readouterr().out
    assert "2/15" in out and "mean 70.00%" in out  # zero-filling would give 9.33%
    assert "13 MISSING" in out


def test_accuracy_line_is_not_confused_by_the_args_header(tmp_path):
    p = tmp_path / "classification_report.txt"
    _report(p, "0.83")
    assert aggregate_results.extract_accuracy_from_report(p) == pytest.approx(83.0)
    assert aggregate_results.extract_accuracy_from_report(tmp_path / "absent.txt") is None


def test_spread_names_every_variant():
    s = C.spread([1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["mean"] == pytest.approx(2.0)
    assert s["sd0"] == pytest.approx(np.sqrt(2 / 3))  # population SD, as LOSO_Global_Summary.txt prints
    assert s["sd1"] == pytest.approx(1.0)  # sample SD
    assert s["sem"] == pytest.approx(1.0 / np.sqrt(3))
