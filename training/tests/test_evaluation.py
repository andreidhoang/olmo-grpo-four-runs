"""Checks for the shared evaluation code. No GPU or model needed."""

import json
from types import SimpleNamespace

import pytest

from cs336_alignment import evaluation
from cs336_alignment.run_store import RunStore
from cs336_alignment.vllm_utils import VLLMCompletion


class FakeServer:
    """Answers in the same flat order as generate_completions."""

    def __init__(self, reply):
        self.reply = reply

    def generate_completions(self, prompts, params):
        return [VLLMCompletion(self.reply(p, k), [1, 2, 3], "stop") for p in prompts for k in range(params["n"])]


def test_dataset_sizes_and_clean_answers():
    train, test = evaluation.load_gsm8k(evaluation.TRAIN_PATH), evaluation.load_gsm8k(evaluation.TEST_PATH)
    assert (len(train), len(test)) == (7473, 1319)
    assert all(row["ground_truth"] and "#" not in row["ground_truth"] for row in train + test)


def test_missing_answer_marker_is_an_error(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"question": "q", "answer": "72"}))
    with pytest.raises(ValueError):
        evaluation.load_gsm8k(path)


@pytest.mark.parametrize("name", evaluation.PROMPTS)
def test_prompt_contains_question_once(name):
    [prompt] = evaluation.build_prompts(name, ["What is {x} + 1?"])
    assert prompt.count("What is {x} + 1?") == 1
    assert "{question}" not in prompt
    if name != "question_only":
        assert prompt.endswith("Assistant: <think>")


def test_only_r1_prompts_use_the_stop_string():
    assert "stop" not in evaluation.sampling_params("question_only")
    params = evaluation.sampling_params("r1_zero", n=8)
    assert params["stop"] == ["</answer>"] and params["include_stop_str_in_output"]


def test_requests_carry_no_seed():
    """A shared request seed makes vLLM reuse the same random numbers for every question."""
    assert all(evaluation.sampling_params(name)["seed"] is None for name in evaluation.PROMPTS)


@pytest.mark.parametrize(
    "response, expected",
    [
        (" 6 * 12 = 72 </think> <answer> 72 </answer>", 1),
        (" 6 * 12 = 71 </think> <answer> 71 </answer>", 2),
        (" the answer is 72", 3),
    ],
)
def test_categories_for_handwritten_answers(response, expected):
    assert evaluation.category(evaluation.PROMPTS["r1_zero"].reward_fn(response, "72")) == expected


@pytest.mark.parametrize(
    "response, truth, expected",
    [
        ("</think> <answer> 9 * 5 = 45 years old. </answer>", "45", True),
        ("</think> <answer> It costs $1,200. </answer> 7", "1,200", True),
        ("so the answer is 38", "38", True),
        ("</think> <answer> 44 </answer> 45", "45", False),
        ("no idea", "45", False),
    ],
)
def test_number_matches_ignores_format_only(response, truth, expected):
    assert evaluation.number_matches(response, truth) is expected


def test_groups_keep_prompt_order():
    server = FakeServer(lambda prompt, k: f"{prompt}{k}")
    groups = evaluation.generate_groups(server, ["a", "b"], {"n": 3})
    assert [[c.text for c in group] for group in groups] == [["a0", "a1", "a2"], ["b0", "b1", "b2"]]


def test_short_reply_is_an_error():
    server = SimpleNamespace(generate_completions=lambda prompts, params: [])
    with pytest.raises(RuntimeError):
        evaluation.generate_groups(server, ["a"], {"n": 1})


def test_evaluate_grades_each_answer_against_its_own_question():
    examples = [{"question": "one", "ground_truth": "1"}, {"question": "two", "ground_truth": "2"}]
    server = FakeServer(lambda prompt, k: f" x </think> <answer> {1 if 'one' in prompt else 3} </answer>")
    records, summary = evaluation.evaluate(server, "r1_zero", examples)
    assert [record["category"] for record in records] == [1, 2]
    assert summary["accuracy"] == 0.5 and summary["total"] == 2


def test_wilson_interval_matches_published_example():
    low, high = evaluation.wilson_interval(0, 10)
    assert low == 0 and high == pytest.approx(0.2775, abs=1e-3)


def test_run_store_records_success_and_failure(tmp_path):
    with RunStore("exp", "ok", {"lr": 1}, root=tmp_path) as run:
        run.log(0, loss=1.5)
        run.log(1, loss=1.0)
    assert json.loads((run.path / "manifest.json").read_text())["status"] == "finished"
    assert len((run.path / "metrics.jsonl").read_text().splitlines()) == 2
    with pytest.raises(RuntimeError), RunStore("exp", "bad", {}, root=tmp_path) as run:
        raise RuntimeError("boom")
    manifest = json.loads((run.path / "manifest.json").read_text())
    assert manifest["status"] == "failed" and "boom" in manifest["error"]
