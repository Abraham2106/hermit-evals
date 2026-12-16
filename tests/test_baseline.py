import importlib.util
import json
from pathlib import Path

import pytest

from hermit_evals.load import load_cases, load_menu, repo_root
from hermit_evals.score import reference_answer, score_case


def load_baseline():
    path = repo_root() / "evals" / "baseline.py"
    spec = importlib.util.spec_from_file_location("hermit_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_baseline_scores_match_the_openai_runner():
    baseline = load_baseline()
    menu = load_menu(repo_root())
    assert baseline.choices_of(menu) == [skill["name"] for skill in menu["skills"]] + ["respond", "ask_user"]
    assert len(baseline.choices_of(menu)) == 12
    for name in ("core40", "blind100"):
        for case in load_cases(repo_root(), name):
            choice, args, _text = reference_answer(case)
            correct, choice_correct, reason = baseline.score_action(case, choice, args)
            assert correct and choice_correct and reason is None
            assert score_case(case, choice, args) == (True, None)


def test_menu_prompt_includes_clock_and_skills():
    baseline = load_baseline()
    root = repo_root()
    menu = load_menu(root)
    case = load_cases(root, "core40")[0]
    prompt = baseline.system_prompt(menu, case)
    assert "Menu:" in prompt
    assert case["context"]["clock"]["promptLine"] in prompt
    for skill in menu["skills"]:
        assert f"- {skill['name']}: {skill['menuLabel']}" in prompt
    assert "- respond: answer the user in words" in prompt
    assert "- ask_user: ask the user a short question" in prompt


def test_check_does_not_import_the_model(monkeypatch):
    baseline = load_baseline()

    def explode(*_args, **_kwargs):
        raise AssertionError("check loaded the model")

    monkeypatch.setattr(baseline, "load_model", explode)
    assert baseline.main(["--check", "--limit", "2"]) == 0


def test_results_dir_is_empty_of_model_output():
    results = Path(repo_root() / "evals" / "results")
    extras = [path.name for path in results.iterdir() if path.name != ".gitkeep"]
    assert extras == []


def load_module(rel: str, name: str):
    path = repo_root() / rel
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hermit_skills_mode_parses_xml_and_json_tool_calls():
    baseline = load_baseline()
    root = repo_root()
    menu = load_menu(root)
    choices = baseline.choices_of(menu)
    # 1. Output starting WITHOUT opening <think> and containing '?' inside reasoning must NOT trigger ask_user.
    no_open_think = "Wait, is this a reminder? Let me check?\n</think>\nNo puedo hacer transferencias bancarias."
    choice, args, flags = baseline.parse_native_tool_call(no_open_think, choices)
    assert choice == "respond" and args == {}
    assert flags == {"think_truncated": False, "tool_call_truncated": False}

    # 2. Normal XML tool call after </think>.
    xml_raw = "need remind?\n</think>\n<tool_call>\n<function=remind>\n<parameter=text>\nllamar a mamá\n</parameter>\n<parameter=at>\n2026-11-11T21:00:00\n</parameter>\n</function>\n</tool_call>"
    choice, args, flags = baseline.parse_native_tool_call(xml_raw, choices)
    assert choice == "remind"
    assert args == {"text": "llamar a mamá", "at": "2026-11-11T21:00:00"}
    assert flags == {"think_truncated": False, "tool_call_truncated": False}

    # 3. Truncated <tool_call> still recovers the skill name and flags tool_call_truncated=True.
    trunc_raw = "thinking...\n</think>\n<tool_call>\n<function=calendar_add>\n<parameter=title>\ndentista\n</parameter>"
    choice, args, flags = baseline.parse_native_tool_call(trunc_raw, choices)
    assert choice == "calendar_add" and args == {"title": "dentista"}
    assert flags["tool_call_truncated"] is True

    # 4. JSON tool call fallback.
    json_raw = '</think><tool_call>{"name": "recall", "arguments": {"query": "pasaporte"}}</tool_call>'
    choice, args, flags = baseline.parse_native_tool_call(json_raw, choices)
    assert choice == "recall" and args == {"query": "pasaporte"}

    # 5. Plain text classification.
    assert baseline.parse_native_tool_call("¿A qué hora quieres la alarma?", choices)[:2] == ("ask_user", {})
    assert baseline.parse_native_tool_call("No puedo hacer transferencias bancarias.", choices)[:2] == ("respond", {})

    # 6. Default hermit_skills prompt is Hermit's `menu` style with all 13 worked examples.
    case = load_cases(root, "core40")[0]
    prompt = baseline.hermit_skills_prompt(menu, case)
    assert "Examples (user message -> choice):" in prompt
    assert 'recuérdame llamar a mamá a las 9 de la noche' in prompt
    assert '"pon una alarma" -> ask_user' in prompt
    assert baseline.main(["--mode", "hermit_skills", "--check", "--limit", "2"]) == 0


def test_nemotron_decision_check_and_choice_scoring():
    nem = load_module("evals/nemotron_decision.py", "hermit_nemotron")
    root = repo_root()
    menu = load_menu(root)
    criteria = nem.build_criteria(menu)
    assert len(criteria) == 12
    assert "respond" in criteria and "ask_user" in criteria
    respond_case = next(c for c in load_cases(root, "core40") if c["expected"]["choice"] == "respond")
    assert nem.score_choice(respond_case, "respond")[0] is True
    assert nem.score_choice(respond_case, "ask_user")[0] is True
    assert nem.score_choice(respond_case, "remind")[0] is False
    assert nem.main(["--check", "--limit", "2"]) == 0


def make_run(name, *, decision=False):
    return [
        {**{k: case[k] for k in ("id", "set", "language", "family")},
         "run_name": name, "choice_correct": True, "correct": None if decision else True,
         "latency_s": 0.2, "mode": "decision" if decision else "menu"}
        for case in load_cases(repo_root(), "all")
    ]


def test_compare_combines_generative_and_choice_only_runs():
    cmp_mod = load_module("evals/compare.py", "hermit_compare")
    runs = {"base": make_run("base"), "judge": make_run("judge", decision=True)[::-1]}
    summary, md = cmp_mod.build_comparison(runs)
    assert summary["judge"]["total"]["full_ok"] is None
    assert summary["base"]["total"]["full_ok"] == 140
    assert "100.0% / —" in md and "100.0% / 100.0%" in md
    assert "140 unique" in md and "executed **sequentially**" not in md


@pytest.mark.parametrize("change", [
    {"id": "unknown"}, {"id": None}, {"set": "blind100"}, {"choice_correct": "false"},
    {"latency_s": float("nan")}, {"run_name": "other"}, {"correct": None},
])
def test_compare_rejects_bad_rows(change):
    cmp_mod = load_module("evals/compare.py", "hermit_compare")
    rows = make_run("run")
    rows[0].update(change)
    with pytest.raises(ValueError):
        cmp_mod.build_comparison({"run": rows})


def test_compare_cli_rejects_duplicates_and_partial_runs(tmp_path):
    cmp_mod = load_module("evals/compare.py", "hermit_compare")
    rows = make_run("run")
    def write(name, data):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in data))
    argv = ["--results-dir", str(tmp_path)]
    for invalid in ([], rows[:1], [rows[1], *rows[1:]]):
        write("a.jsonl", invalid)
        assert cmp_mod.main(argv) != 0
    write("a.jsonl", rows)
    write("b.jsonl", rows)
    assert cmp_mod.main(argv) != 0
    assert not (tmp_path / "comparison.md").exists()
    write("b.jsonl", make_run("other"))
    assert cmp_mod.main(argv) == 0


def test_routes_and_normalizer_cover_all_140_cases():
    root = repo_root()
    cases = load_cases(root, "core40") + load_cases(root, "blind100")
    routes = json.loads((root / "evals" / "data" / "routes.json").read_text(encoding="utf-8"))
    hints = json.loads((root / "evals" / "data" / "normalizer_hints.json").read_text(encoding="utf-8"))
    assert len(routes) == 140
    assert len(hints) == 140
    for c in cases:
        assert c["id"] in routes
        assert c["id"] in hints

    norm = load_module("evals/normalize.py", "hermit_norm")
    first = cases[0]
    fixed = norm.normalize_args("remind", {"text": "llamar a mamá", "at": "wrong"}, first["prompt"], hints[first["id"]])
    assert "T21:00" in fixed["at"]

    baseline = load_baseline()
    assert (
        baseline.main(
            [
                "--mode",
                "hermit_skills",
                "--router",
                str(root / "evals" / "data" / "routes.json"),
                "--normalize",
                "--check",
                "--limit",
                "2",
            ]
        )
        == 0
    )
