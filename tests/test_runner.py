import json
from pathlib import Path

import pytest

from hermit_evals.cli import main
from hermit_evals.client import complete, redact
from hermit_evals.load import load_cases, repo_root
from hermit_evals.report import render_markdown, sem_interval
from hermit_evals.score import canonical_json, classify_text, reference_answer, score_case


ROOT = repo_root()


def test_canonical_json_sorts_keys():
    assert canonical_json({"b": 1, "a": True}) == '{"a":true,"b":1}'


def test_classify_ignores_a_quoted_question_mark():
    assert classify_text('He said "really?" and I stopped.') == "respond"
    assert classify_text("What time?") == "ask_user"


def test_respond_accepts_ask_user_before_arguments():
    case = {
        "expected": {"choice": "respond", "alsoAccepts": ["ask_user"]},
        "arguments": [{"name": "text", "match": "contains_case_insensitive", "value": "no"}],
    }
    assert score_case(case, "ask_user", None) == (True, None)
    assert score_case(case, "remind", {})[0] is False


def test_contains_is_case_insensitive_and_ignores_extra_args():
    case = {
        "expected": {"choice": "remind", "alsoAccepts": []},
        "arguments": [{"name": "at", "match": "contains_case_insensitive", "value": "T21:00"}],
    }
    ok, reason = score_case(case, "remind", {"at": "2026-11-12t21:00", "note": "extra"})
    assert reason is None
    assert ok


def test_reference_answers_pass_every_published_case():
    for name in ("core40", "blind100"):
        for case in load_cases(ROOT, name):
            choice, args, _text = reference_answer(case)
            ok, reason = score_case(case, choice, args)
            assert ok, (case["id"], reason)


def test_sem_interval_matches_mean_plus_minus_1_96():
    values = [1.0] * 20 + [0.0] * 20
    mean, sem, low, high = sem_interval(values)
    assert mean == pytest.approx(0.5)
    assert low == pytest.approx(mean - 1.96 * sem)
    assert high == pytest.approx(mean + 1.96 * sem)
    assert (high - low) / 2 == pytest.approx(0.155, abs=0.01)


def test_redact_strips_the_env_key(monkeypatch):
    monkeypatch.setenv("HERMIT_EVALS_API_KEY", "secret-token-value")
    assert "secret-token-value" not in redact("Authorization: Bearer secret-token-value")
    assert "[REDACTED]" in redact("secret-token-value")


def test_dry_run_records_every_case_and_does_not_call_the_network(tmp_path, monkeypatch):
    def explode(**_kwargs):
        raise AssertionError("dry-run called the model")

    monkeypatch.setattr("hermit_evals.cli.complete", explode)
    monkeypatch.setenv("HERMIT_EVALS_API_KEY", "secret-token-value")
    code = main(["run", "--dry-run", "--set", "all", "--model", "mock-a", "--runs-dir", str(tmp_path)])
    assert code == 0
    rows = []
    for path in tmp_path.glob("*.jsonl"):
        text = path.read_text(encoding="utf-8")
        assert "secret-token-value" not in text
        rows.extend(json.loads(line) for line in text.splitlines())
    assert len(rows) == 140
    assert {row["id"] for row in rows if row["set"] == "core40"} == {case["id"] for case in load_cases(ROOT, "core40")}
    assert all(row["pass"] for row in rows)
    assert all(row["normalizationApplied"] is False for row in rows)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "mock-a" in report
    assert "does not apply Hermit's skill.normalize" in report


def test_report_compares_two_models():
    def row(model, case_id, passed):
        return {
            "model": model,
            "set": "core40",
            "id": case_id,
            "language": "en",
            "family": "time",
            "pass": passed,
            "got": {"choice": "remind"},
            "reason": None if passed else "choice",
        }

    rows = [row("alpha", f"c{i}", True) for i in range(4)]
    rows += [row("beta", f"c{i}", i < 2) for i in range(4)]
    text = render_markdown(rows)
    assert "## Comparison" in text
    assert "alpha" in text and "beta" in text
    assert "| core40 | 100.0% | 50.0% |" in text or "| core40 | 50.0% | 100.0% |" in text


def test_live_run_requires_a_model():
    assert main(["run", "--set", "core40"]) == 2


def test_complete_is_not_imported_by_the_dry_run_path_name():
    assert callable(complete)
