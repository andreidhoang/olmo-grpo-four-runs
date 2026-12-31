"""Everything around the GRPO training loop: settings, rollouts, model, server and logging."""

import argparse
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, get_args, get_origin

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.evaluation import (
    MODEL_DIR,
    PROMPTS,
    TEST_PATH,
    TRAIN_PATH,
    build_prompts,
    evaluate,
    generate_groups,
    load_gsm8k,
    make_server,
    sampling_params,
)
from cs336_alignment.run_store import RunStore
from cs336_alignment.vllm_utils import VLLMServer


@dataclass(frozen=True)
class GRPOConfig:
    """The handout's suggested settings. Batch sizes count responses, not prompts."""

    variant: str = "grpo"
    seed: int = 0
    model: str = str(MODEL_DIR)
    prompt: str = "r1_zero"
    train_path: str = str(TRAIN_PATH)
    val_path: str = str(TEST_PATH)
    n_train_examples: int = 6400
    n_val_examples: int = 1024

    num_rollout_steps: int = 200
    rollout_batch_size: int = 256
    train_batch_size: int = 256
    group_size: int = 8
    gradient_accumulation_steps: int = 32
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    sampling_temperature: float = 1.0
    sampling_max_tokens: int = 512

    baseline: Literal["mean", "none"] = "mean"
    advantage_eps: float = 1e-6
    advantage_normalizer: Literal["std", "none", "mean"] = "std"
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none"
    cliprange: float | None = None
    loss_normalization: Literal["sequence", "constant"] = "sequence"
    normalization_constant: int | None = None

    eval_every: int = 10
    log_rollouts_every: int = 40
    policy_device: str = "cuda:0"
    server_gpu: int = 1

    def __post_init__(self) -> None:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(message)

        require(self.prompt in PROMPTS, f"Unknown prompt: {self.prompt}")
        require(self.rollout_batch_size % self.train_batch_size == 0, "Train batches must divide the rollout batch")
        require(self.train_batch_size % self.group_size == 0, "A train batch must hold whole groups")
        require(self.train_batch_size % self.gradient_accumulation_steps == 0, "Microbatches must be equal in size")
        require(self.n_train_examples >= self.prompts_per_rollout, "Too few training examples for one rollout batch")
        if self.importance_reweighting_method in ("grpo", "gspo"):
            require(self.cliprange is not None, "Clipping needs cliprange")
        if self.loss_normalization == "constant":
            require(self.normalization_constant is not None, "Constant normalization needs normalization_constant")

    @property
    def prompts_per_rollout(self) -> int:
        return self.rollout_batch_size // self.group_size

    def train_step_kwargs(self) -> dict[str, Any]:
        """The settings that grpo_train_step takes by the same name."""
        names = (
            "gradient_accumulation_steps",
            "max_grad_norm",
            "group_size",
            "baseline",
            "advantage_eps",
            "advantage_normalizer",
            "importance_reweighting_method",
            "cliprange",
            "loss_normalization",
            "normalization_constant",
        )
        return {name: getattr(self, name) for name in names}


OFF_POLICY = {"train_batch_size": 8, "gradient_accumulation_steps": 1}
VARIANTS: dict[str, dict[str, Any]] = {
    "grpo": {},
    "grpo_constant": {"loss_normalization": "constant"},
    "dr_grpo": {"loss_normalization": "constant", "advantage_normalizer": "none"},
    "rft": {"loss_normalization": "constant", "advantage_normalizer": "none", "baseline": "none"},
    "maxrl": {"loss_normalization": "constant", "advantage_normalizer": "mean"},
    "offpolicy_naive": OFF_POLICY,
    "offpolicy_noclip": OFF_POLICY | {"importance_reweighting_method": "noclip"},
    "offpolicy_clip": OFF_POLICY | {"importance_reweighting_method": "grpo", "cliprange": 0.2},
    "offpolicy_gspo": OFF_POLICY | {"importance_reweighting_method": "gspo", "cliprange": 3e-4},
}


def make_config(variant: str = "grpo", **overrides) -> GRPOConfig:
    """Apply a named variant, then overrides. The default constant is train batch size x max tokens."""
    settings = {"variant": variant, **VARIANTS[variant], **overrides}
    if settings.get("loss_normalization") == "constant" and settings.get("normalization_constant") is None:
        batch = settings.get("train_batch_size", GRPOConfig.train_batch_size)
        settings["normalization_constant"] = batch * settings.get("sampling_max_tokens", GRPOConfig.sampling_max_tokens)
    return GRPOConfig(**settings)


def parse_config(argv: list[str] | None = None) -> GRPOConfig:
    """Read --variant and any GRPOConfig field from the command line."""
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    for field in fields(GRPOConfig):
        flag = "--" + field.name.replace("_", "-")
        if field.name == "variant":
            parser.add_argument(flag, choices=VARIANTS)
        elif get_origin(field.type) is Literal:
            parser.add_argument(flag, choices=get_args(field.type))
        else:
            parser.add_argument(flag, type=(get_args(field.type) or (field.type,))[0])
    return make_config(**vars(parser.parse_args(argv)))


@dataclass(frozen=True)
class RolloutBatch:
    """Parallel lists with one entry per response. Responses to the same question are adjacent."""

    prompts: list[str]
    responses: list[str]
    ground_truths: list[str]
    token_ids: list[list[int]]
    finish_reasons: list[str | None]

    def records(self) -> list[dict]:
        """One row per response, for RunStore.write_records."""
        columns = asdict(self)
        return [dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True)]


def question_batches(config: GRPOConfig, examples: list[dict]) -> Iterator[list[dict]]:
    """Yield prompts_per_rollout questions at a time, forever, reshuffling after each pass."""
    size = config.prompts_per_rollout
    if len(examples) < size:
        raise ValueError(f"Need at least {size} examples, got {len(examples)}")
    rng = random.Random(config.seed)
    while True:
        order = rng.sample(examples, len(examples))
        for start in range(0, len(order) - size + 1, size):
            yield order[start : start + size]


def sample_rollouts(server: VLLMServer, config: GRPOConfig, examples: list[dict]) -> RolloutBatch:
    """Sample group_size responses to each question."""
    prompts = build_prompts(config.prompt, [example["question"] for example in examples])
    params = sampling_params(
        config.prompt, config.group_size, config.sampling_temperature, config.sampling_max_tokens
    )
    groups = generate_groups(server, prompts, params)
    rows = [
        (prompt, completion.text, example["ground_truth"], completion.token_ids, completion.finish_reason)
        for prompt, example, group in zip(prompts, examples, groups, strict=True)
        for completion in group
    ]
    return RolloutBatch(*(list(column) for column in zip(*rows, strict=True)))


@dataclass
class Session:
    """What the training loop works with."""

    config: GRPOConfig
    policy: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    optimizer: torch.optim.Optimizer
    server: VLLMServer
    train_examples: list[dict]
    val_examples: list[dict]
    store: RunStore

    @property
    def reward_fn(self):
        return PROMPTS[self.config.prompt].reward_fn

    def validate(self, step: int) -> dict:
        """Grade the server's current weights on the validation set and save the result."""
        records, summary = evaluate(self.server, self.config.prompt, self.val_examples)
        self.store.write_records(f"val_step{step:04d}.jsonl", records)
        self.store.log(step, **{f"val/{key}": value for key, value in summary.items()})
        return summary


@contextmanager
def open_session(config: GRPOConfig) -> Iterator[Session]:
    """Load the data, start vLLM, load the policy and connect the two. Always stops the server."""
    train_examples = load_gsm8k(config.train_path)[: config.n_train_examples]
    val_examples = load_gsm8k(config.val_path)[: config.n_val_examples]
    torch.manual_seed(config.seed)
    with RunStore("grpo", f"{config.variant}_{config.prompt}_seed{config.seed}", asdict(config)) as store:
        server = make_server(config.model, config.server_gpu, config.seed)
        try:
            server.start()
            policy, tokenizer = get_model_and_tokenizer(config.model, config.policy_device)
            optimizer = torch.optim.AdamW(
                policy.parameters(), lr=config.learning_rate, betas=(0.9, 0.95), weight_decay=0.0
            )
            server.init_weight_sync(config.policy_device)
            yield Session(config, policy, tokenizer, optimizer, server, train_examples, val_examples, store)
        finally:
            server.stop()
