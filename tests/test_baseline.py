import importlib.util
from pathlib import Path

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
