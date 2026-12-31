"""GSM8K loading, prompts, sampling and grading, shared by the baselines and RL.

RL should validate through evaluate(), so scores before and after training are comparable.
"""

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models/OLMo-2-0425-1B"
TRAIN_PATH = ROOT / "data/gsm8k/train.jsonl"
TEST_PATH = ROOT / "data/gsm8k/test.jsonl"


@dataclass(frozen=True)
class PromptSpec:
    filename: str
    reward_fn: Callable[[str, str], dict[str, float]]
    stop: tuple[str, ...] = ()


PROMPTS = {
    "question_only": PromptSpec("question_only.prompt", question_only_reward_fn),
    "r1_zero": PromptSpec("r1_zero.prompt", r1_zero_reward_fn, ("</answer>",)),
    "r1_zero_three_shot": PromptSpec("r1_zero_three_shot_gsm8k.prompt", r1_zero_reward_fn, ("</answer>",)),
}


def load_gsm8k(path: str | Path) -> list[dict[str, str]]:
    examples = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            _, marker, answer = row["answer"].rpartition("####")
            if not marker:
                raise ValueError(f"No #### answer for question: {row['question'][:80]}")
            examples.append({"question": row["question"], "ground_truth": answer.strip()})
    return examples


def build_prompts(prompt_name: str, questions: list[str]) -> list[str]:
    template = (Path(__file__).parent / "prompts" / PROMPTS[prompt_name].filename).read_text()
    return [template.format(question=question) for question in questions]


def sampling_params(prompt_name: str, n: int = 1, temperature: float = 1.0, max_tokens: int = 512) -> dict:
    """The handout's settings. generate_completions does not send top_p, so the server's default applies.

    The request seed stays None on purpose. generate_completions sends one seed with every prompt, and vLLM
    then gives every prompt the same random numbers, so answers to different questions are correlated.
    Seed the server instead, through make_server.
    """
    params = {"temperature": temperature, "max_tokens": max_tokens, "n": n, "seed": None}
    if PROMPTS[prompt_name].stop:
        params |= {"stop": list(PROMPTS[prompt_name].stop), "include_stop_str_in_output": True}
    return params


def make_server(model: str | Path = MODEL_DIR, gpu: int = 1, seed: int = 0) -> VLLMServer:
    """vLLM with room for weight sync: the default 0.9 ran out of memory on a 24 GB card."""
    return VLLMServer(model_id=str(model), gpu=gpu, seed=seed, gpu_memory_utilization=0.70)


def generate_groups(server: VLLMServer, prompts: list[str], params: dict) -> list[list[VLLMCompletion]]:
    """Return params["n"] completions for each prompt, in prompt order."""
    n = params["n"]
    flat = server.generate_completions(prompts, params)
    if len(flat) != len(prompts) * n:
        raise RuntimeError(f"Expected {len(prompts) * n} completions, got {len(flat)}")
    return [flat[start : start + n] for start in range(0, len(flat), n)]


def category(scores: dict[str, float]) -> int:
    """1: right format and answer. 2: right format, wrong answer. 3: wrong format."""
    if scores["answer_reward"] == 1:
        return 1
    return 2 if scores["format_reward"] == 1 else 3


def number_matches(response: str, ground_truth: str) -> bool:
    """Diagnostic only, never a reward: is the last number right, whatever the format?

    Reads the answer tag if there is one, else the whole response. It shows how much of an accuracy gain is
    formatting. It can also count a right number reached by accident.
    """
    tags = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tags[-1] if tags else response)
    return bool(numbers) and float(numbers[-1].replace(",", "")) == float(ground_truth.replace(",", ""))


def evaluate(server: VLLMServer, prompt_name: str, examples: list[dict]) -> tuple[list[dict], dict]:
    """Sample one answer per question and grade it. Returns the records and their summary."""
    prompts = build_prompts(prompt_name, [example["question"] for example in examples])
    started = time.perf_counter()
    groups = generate_groups(server, prompts, sampling_params(prompt_name))
    seconds = time.perf_counter() - started

    records = []
    for index, (example, prompt, [completion]) in enumerate(zip(examples, prompts, groups, strict=True)):
        scores = PROMPTS[prompt_name].reward_fn(completion.text, example["ground_truth"])
        records.append(
            {
                "index": index,
                **example,
                "prompt": prompt,
                "response": completion.text,
                "finish_reason": completion.finish_reason,
                "num_tokens": len(completion.token_ids),
                **scores,
                "category": category(scores),
                "number_matches": number_matches(completion.text, example["ground_truth"]),
            }
        )
    summary = {"prompt": prompt_name, **summarize(records), "generation_seconds": round(seconds, 1)}
    summary["output_tokens_per_second"] = round(sum(r["num_tokens"] for r in records) / seconds)
    return records, summary


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Unlike mean ± 1.96 SE, it behaves near 0."""
    p = successes / total
    centre = p + z**2 / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def summarize(records: list[dict]) -> dict:
    total = len(records)
    counts = {c: sum(record["category"] == c for record in records) for c in (1, 2, 3)}
    low, high = wilson_interval(counts[1], total)
    return {
        "total": total,
        "accuracy": counts[1] / total,
        "accuracy_ci95": [low, high],
        "number_match_rate": sum(record["number_matches"] for record in records) / total,
        "format_rate": (counts[1] + counts[2]) / total,
        "category_1": counts[1],
        "category_2": counts[2],
        "category_3": counts[3],
        "hit_max_tokens": sum(record["finish_reason"] == "length" for record in records),
        "mean_tokens": sum(record["num_tokens"] for record in records) / total,
    }
