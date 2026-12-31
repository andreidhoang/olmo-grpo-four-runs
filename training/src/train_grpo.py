"""Train a policy with GRPO on GSM8K.

python -m cs336_alignment.train_grpo --variant dr_grpo --seed 1 --num-rollout-steps 50
"""

import torch
from cs336_alignment.grpo import get_response_log_probs, grpo_train_step, tokenize_prompt_and_output
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from cs336_alignment.grpo_setup import (
    RolloutBatch,
    Session,
    open_session,
    parse_config,
    question_batches,
    sample_rollouts,
)


@torch.no_grad()
def compute_old_log_probs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rollouts: RolloutBatch,
    batch_size: int,
) -> torch.Tensor:
    """Return the sampling policy's log-probs, of shape (rollout_batch, seq), without gradients."""
    device = next(model.parameters()).device
    batch = tokenize_prompt_and_output(rollouts.prompts, rollouts.responses, tokenizer)

    chunks = []
    for start in range(0, len(rollouts.responses), batch_size):
        row = slice(start, start + batch_size)
        input_ids = batch["input_ids"][row].to(device)
        labels = batch["labels"][row].to(device)
        log_probs = get_response_log_probs(model, input_ids, labels)["log_probs"]
        chunks.append(log_probs)

    return torch.cat(chunks)


def train(session: Session) -> None:
    """Run the GRPO loop: sync weights, sample rollouts, take train steps, validate and log."""
    config, policy, tokenizer = session.config, session.policy, session.tokenizer
    microbatch_size = config.train_batch_size // config.gradient_accumulation_steps
    batches = question_batches(config, session.train_examples)

    for step in range(config.num_rollout_steps):
        session.server.sync_policy_weights(policy)
        if step % config.eval_every == 0:
            session.validate(step)

        rollouts = sample_rollouts(session.server, config, next(batches))
        if step % config.log_rollouts_every == 0:
            session.store.write_records(f"rollouts_step{step:04d}.jsonl", rollouts.records())

        train_batches = []
        for start in range(0, config.rollout_batch_size, config.train_batch_size):
            row = slice(start, start + config.train_batch_size)
            train_batches.append(RolloutBatch(**{name: column[row] for name, column in vars(rollouts).items()}))

        # All old log-probs come before the first update, while the policy still matches the sampler.
        if config.importance_reweighting_method == "none":
            old_log_probs = [None] * len(train_batches)
        else:
            old_log_probs = [compute_old_log_probs(policy, tokenizer, b, microbatch_size) for b in train_batches]

        metrics = []
        for batch, old in zip(train_batches, old_log_probs, strict=True):
            loss, info = grpo_train_step(
                model=policy,
                tokenizer=tokenizer,
                optimizer=session.optimizer,
                reward_fn=session.reward_fn,
                repeated_prompts=batch.prompts,
                rollout_responses=batch.responses,
                repeated_ground_truths=batch.ground_truths,
                old_log_probs=old,
                **config.train_step_kwargs(),
            )
            metrics.append({"loss": loss, **info})

        # A train batch where every advantage is zero has no token metrics, so average over the ones that do.
        averages = {}
        for name in dict.fromkeys(name for m in metrics for name in m):
            values = [m[name] for m in metrics if name in m]
            averages[f"train/{name}"] = sum(values) / len(values)
        session.store.log(step, **averages)

    session.server.sync_policy_weights(policy)
    session.validate(config.num_rollout_steps)


def main() -> None:
    with open_session(parse_config()) as session:
        train(session)


if __name__ == "__main__":
    main()
