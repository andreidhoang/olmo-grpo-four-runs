"""GRPO and its variants. Every function here is checked by tests/test_grpo.py."""

from collections.abc import Callable
from typing import Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

RewardFn = Callable[[str, str], dict[str, float]]
Baseline = Literal["mean", "none"]
AdvantageNormalizer = Literal["std", "none", "mean"]
ImportanceReweighting = Literal["none", "noclip", "grpo", "gspo"]
LossNormalization = Literal["sequence", "constant"]


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """Return input_ids, labels and response_mask, each of shape (batch, max_length - 1)."""
    prompts_ids = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompt_strs]
    outputs_ids = [tokenizer.encode(output, add_special_tokens=False) for output in output_strs]
    max_length = max(len(prompt_ids) + len(output_ids) for prompt_ids, output_ids in zip(prompts_ids, outputs_ids))

    rows, masks = [], []
    for prompt, output in zip(prompts_ids, outputs_ids):
        padding = max_length - len(prompt) - len(output)
        rows.append(prompt + output + [tokenizer.pad_token_id] * padding)
        masks.append([0] * len(prompt) + [1] * len(output) + [0] * padding)

    tokens = torch.tensor(rows)
    mask = torch.tensor(masks, dtype=torch.bool)

    return {
        "input_ids": tokens[:, :-1],
        "labels": tokens[:, 1:],
        "response_mask": mask[:, 1:],
    }


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """Return log_probs, and token_entropy if requested, each of shape (batch, seq)."""
    
    logits = model(input_ids).logits # [batch, seq, vocab]
    all_log_probs = torch.log_softmax(logits, dim=-1) # [batch, seq, vocab]
    log_probs = all_log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1) # [batch, seq]

    result = {
        "log_probs": log_probs,
    }
    if return_token_entropy:
        result["token_entropy"] = -(all_log_probs.exp() * all_log_probs).sum(dim=-1) # [batch, seq]
    
    return result



def compute_rollout_rewards(
    reward_fn: RewardFn,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return raw rewards of shape (rollout_batch,) and reward statistics to log."""
    scores = [reward_fn(response, answer) for response, answer in zip(rollout_responses, repeated_ground_truths, strict=True)]
    rewards = torch.tensor([score["reward"] for score in scores]) # [rollout_batch,]
    format_rewards = torch.tensor([score["format_reward"] for score in scores]) # [rollout_batch,]
    reward_info = {
        "reward_mean": rewards.mean().item(),
        "reward_std": rewards.std().item(),
        "format_reward_mean": format_rewards.mean().item(),
    }
    return rewards, reward_info # [rollout_batch,], {reward_mean, reward_std, format_reward_mean}


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Baseline = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: AdvantageNormalizer = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return advantages of shape (rollout_batch,) and statistics to log."""
    groups = raw_rewards.reshape(-1, group_size)  # [n_groups, group_size]
    group_mean = groups.mean(dim=1, keepdim=True)  # [n_groups, 1]

    if baseline == "mean":
        advantages = groups - group_mean
    elif baseline == "none":
        advantages = groups
    else:
        raise ValueError(f"Invalid baseline: {baseline}")

    if advantage_normalizer == "std":
        advantages = advantages / (groups.std(dim=1, keepdim=True) + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = advantages / (group_mean + advantage_eps)
    elif advantage_normalizer != "none":
        raise ValueError(f"Invalid advantage normalizer: {advantage_normalizer}")

    advantages = advantages.reshape(-1)  # [rollout_batch]
    return advantages, {
        "advantage_mean": advantages.mean().item(),
        "advantage_std": advantages.std().item(),
    }


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: ImportanceReweighting = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the loss at every token, of shape (batch, seq), and statistics such as the clip fraction."""
    
    advantages = raw_rewards_or_advantages.reshape(-1, 1) # [rollout_batch, 1]

    if importance_reweighting_method == "none":
        loss = -advantages * policy_log_probs
        return loss, {}

    log_ratio = policy_log_probs - old_log_probs # [batch, seq]
    mask = torch.ones_like(log_ratio) if response_mask is None else response_mask # [batch, seq]

    if importance_reweighting_method == "gspo":
        length = mask.sum(dim=1, keepdim=True).clamp(min=1) # [batch, 1]
        mean_log_ratio = (log_ratio * mask).sum(dim=1, keepdim=True) / length # [batch, 1]
        log_ratio = mean_log_ratio.expand_as(log_ratio) # [batch, seq]
    
    ratio = log_ratio.exp()
    objective = advantages * ratio
    if importance_reweighting_method == "noclip":
        return -objective, {}
    clipped = advantages * ratio.clamp(min=1 - cliprange, max=1 + cliprange)
    clip_fraction = ((clipped < objective) * mask).sum() / mask.sum().clamp(min=1)
    return -torch.min(objective, clipped), {"clip_fraction": clip_fraction.detach()}

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: LossNormalization = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Reduce the per-token loss to a scalar over the positions in mask."""
    sequence_loss = (per_token_policy_gradient_loss * mask).sum(dim=1)      # (4, 5) → (4,)
    if loss_normalization == "sequence":
        num_tokens = mask.sum(dim=1).clamp(min=1)                           # an empty response counts as 1, not 0
        return (sequence_loss / num_tokens).mean()                          # (4,) → ()
    if loss_normalization == "constant":
        if normalization_constant is None:  
            raise ValueError("normalization_constant is required for constant normalization")
        return sequence_loss.sum() / normalization_constant                 # (4,) → ()
    raise ValueError(f"Invalid loss normalization: {loss_normalization}")


def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: RewardFn,
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Baseline = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: AdvantageNormalizer = "std",
    importance_reweighting_method: ImportanceReweighting = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: LossNormalization = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Take one optimizer step on a batch of rollouts. Return the batch loss and metrics to log."""
    device = next(model.parameters()).device
    batch = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer) # each [batch, seq]
    rewards, reward_info = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths) # [batch]
    advantages, advantage_info = compute_group_normalized_rewards(rewards, group_size, baseline, advantage_eps, advantage_normalizer) # [batch]

    batch_size = len(rollout_responses)
    microbatch_size = batch_size // gradient_accumulation_steps
    kept = advantages.nonzero().squeeze(-1) # [n_kept], rows whose gradient is not zero
    batch_loss = torch.zeros((), device=device)
    token_metrics = {}
    total_tokens = 0
    optimizer.zero_grad()

    for start in range(0, len(kept), microbatch_size):
        rows = kept[start : start + microbatch_size] # [micro]
        input_ids = batch["input_ids"][rows].to(device) # [micro, seq]
        labels = batch["labels"][rows].to(device) # [micro, seq]
        mask = batch["response_mask"][rows].to(device) # [micro, seq]

        output = get_response_log_probs(model, input_ids, labels, return_token_entropy=True)
        entropy = output["token_entropy"].detach() # [micro, seq]
        token_loss, loss_info = compute_policy_gradient_loss(
            advantages[rows].to(device),
            output["log_probs"],
            importance_reweighting_method,
            old_log_probs[rows.to(old_log_probs.device)].to(device) if old_log_probs is not None else None,
            cliprange,
            mask,
        )
        loss = aggregate_loss_across_microbatch(token_loss, mask, loss_normalization, normalization_constant)
        if loss_normalization == "sequence":
            loss = loss * len(rows) / batch_size # mean over the whole batch, skipped rows included
        loss.backward()
        batch_loss += loss.detach()

        num_tokens = mask.sum().item()
        total_tokens += num_tokens
        info = {"token_entropy": (entropy * mask).sum() / max(num_tokens, 1), **loss_info}
        for name, value in info.items():
            token_metrics[name] = token_metrics.get(name, 0) + value * num_tokens

    if len(kept) == 0:
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter) # the optimizer skips a missing gradient, but not a zero one

    max_norm = max_grad_norm if max_grad_norm is not None else float("inf")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    optimizer.step()
    optimizer.zero_grad()

    token_metrics = {name: value / max(total_tokens, 1) for name, value in token_metrics.items()}
    return batch_loss, {
        **reward_info,
        **advantage_info,
        **token_metrics,
        "trained_fraction": len(kept) / batch_size,
        "grad_norm": grad_norm,
    }
