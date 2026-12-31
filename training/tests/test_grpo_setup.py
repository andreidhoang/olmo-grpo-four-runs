"""Checks for the code around the GRPO loop. No GPU or model needed."""

import inspect
import json
from itertools import islice

import pytest
import torch

from cs336_alignment import grpo, grpo_setup
from cs336_alignment.grpo_setup import VARIANTS, make_config, parse_config, question_batches, sample_rollouts
from cs336_alignment.run_store import RunStore
from cs336_alignment.vllm_utils import VLLMCompletion

from . import adapters

FUNCTIONS = [
    "tokenize_prompt_and_output",
    "get_response_log_probs",
    "compute_rollout_rewards",
    "compute_group_normalized_rewards",
    "compute_policy_gradient_loss",
    "aggregate_loss_across_microbatch",
    "grpo_train_step",
]
EXAMPLES = [{"question": f"q{i}", "ground_truth": str(i)} for i in range(10)]


class FakeServer:
    def __init__(self):
        self.params = None

    def generate_completions(self, prompts, params):
        self.params = params
        return [VLLMCompletion(f"{i}-{k}", [i, k], "stop") for i in range(len(prompts)) for k in range(params["n"])]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_adapter_passes_every_argument_through(name, monkeypatch):
    adapter = getattr(adapters, f"run_{name}")
    parameters = inspect.signature(adapter).parameters
    assert set(parameters) <= set(inspect.signature(getattr(grpo, name)).parameters)
    received = {}
    monkeypatch.setattr(grpo, name, lambda **kwargs: received.update(kwargs) or "result")
    sent = {parameter: object() for parameter in parameters}
    assert adapter(**sent) == "result"
    assert received == sent


@pytest.mark.parametrize("name", FUNCTIONS)
def test_defaults_match_the_adapters(name):
    expected = inspect.signature(getattr(adapters, f"run_{name}")).parameters
    actual = inspect.signature(getattr(grpo, name)).parameters
    for parameter in expected.values():
        if parameter.default is not inspect.Parameter.empty:
            assert actual[parameter.name].default == parameter.default


def test_default_config_matches_the_handout():
    config = make_config()
    assert (config.rollout_batch_size, config.train_batch_size, config.prompts_per_rollout) == (256, 256, 32)
    assert (config.num_rollout_steps, config.learning_rate, config.gradient_accumulation_steps) == (200, 1e-5, 32)


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_settings_fit_the_train_step(variant):
    kwargs = make_config(variant).train_step_kwargs()
    assert set(kwargs) < set(inspect.signature(grpo.grpo_train_step).parameters)
    assert (kwargs["normalization_constant"] == 256 * 512) == (kwargs["loss_normalization"] == "constant")


def test_command_line_overrides_the_variant():
    config = parse_config(["--variant", "offpolicy_clip", "--cliprange", "0.1", "--learning-rate", "3e-5"])
    assert (config.train_batch_size, config.cliprange, config.learning_rate) == (8, 0.1, 3e-5)
    assert parse_config([]) == make_config()


@pytest.mark.parametrize(
    "bad",
    [
        {"train_batch_size": 4, "gradient_accumulation_steps": 1},
        {"train_batch_size": 96},
        {"gradient_accumulation_steps": 3},
        {"importance_reweighting_method": "gspo"},
        {"n_train_examples": 31},
    ],
)
def test_bad_settings_are_errors(bad):
    with pytest.raises(ValueError):
        make_config(**bad)


def test_rollouts_keep_groups_together_and_send_no_seed():
    server = FakeServer()
    batch = sample_rollouts(server, make_config(group_size=2), EXAMPLES[:3])
    assert batch.responses == ["0-0", "0-1", "1-0", "1-1", "2-0", "2-1"]
    assert batch.ground_truths == ["0", "0", "1", "1", "2", "2"]
    assert all(f"q{truth}" in prompt for prompt, truth in zip(batch.prompts, batch.ground_truths, strict=True))
    assert server.params["seed"] is None and server.params["n"] == 2
    assert batch.records()[3]["responses"] == "1-1"


def test_question_batches_cover_each_pass_once():
    config = make_config(rollout_batch_size=40, train_batch_size=40, gradient_accumulation_steps=1)
    batches = list(islice(question_batches(config, EXAMPLES), 4))
    for first, second in (batches[:2], batches[2:]):
        assert sorted(row["question"] for row in first + second) == [row["question"] for row in EXAMPLES]
    assert batches[:2] != batches[2:]
    assert batches == list(islice(question_batches(config, EXAMPLES), 4))


def test_session_stops_the_server_and_records_failure(monkeypatch, tmp_path):
    events = []

    class Server:
        def start(self):
            events.append("start")

        def init_weight_sync(self, device):
            events.append("sync")

        def stop(self):
            events.append("stop")

    class Policy:
        def parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    monkeypatch.setattr(grpo_setup, "make_server", lambda *args: Server())
    monkeypatch.setattr(grpo_setup, "get_model_and_tokenizer", lambda *args: (Policy(), None))
    monkeypatch.setattr(grpo_setup, "RunStore", lambda *args: RunStore(*args, root=tmp_path))
    with pytest.raises(RuntimeError), grpo_setup.open_session(make_config()) as session:
        assert (len(session.train_examples), len(session.val_examples)) == (6400, 1024)
        raise RuntimeError("boom")
    assert events == ["start", "sync", "stop"]
    [manifest] = tmp_path.glob("grpo/*/manifest.json")
    assert json.loads(manifest.read_text())["status"] == "failed"


def test_validate_saves_answers_and_scores(tmp_path):
    with RunStore("grpo", "test", {}, root=tmp_path) as store:
        session = grpo_setup.Session(make_config(), None, None, None, FakeServer(), [], EXAMPLES, store)
        summary = session.validate(step=10)
    assert len((store.path / "val_step0010.jsonl").read_text().splitlines()) == len(EXAMPLES)
    [row] = [json.loads(line) for line in (store.path / "metrics.jsonl").read_text().splitlines()]
    assert row["step"] == 10
    for key in ("accuracy", "format_rate", "mean_tokens"):
        assert row[f"val/{key}"] == summary[key]
