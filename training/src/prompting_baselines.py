"""Measure the untrained model on GSM8K with each prompt.

python -m cs336_alignment.prompting_baselines --repeats 3
"""

import argparse
from pathlib import Path

from cs336_alignment.evaluation import MODEL_DIR, PROMPTS, TEST_PATH, evaluate, load_gsm8k, make_server, sampling_params
from cs336_alignment.run_store import RunStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--data", type=Path, default=TEST_PATH)
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--repeats", type=int, default=1, help="independent passes over the questions")
    parser.add_argument("--seed", type=int, default=0, help="seed of the vLLM server")
    parser.add_argument("--limit", type=int, help="use only the first N questions")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()

    examples = load_gsm8k(args.data)[: args.limit]
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["sampling"] = {name: sampling_params(name) for name in args.prompts}

    with RunStore("prompting_baselines", args.name, config) as run:
        server = make_server(args.model, args.gpu, args.seed)
        summaries = []
        try:
            server.start()
            for repeat in range(args.repeats):
                for prompt_name in args.prompts:
                    records, summary = evaluate(server, prompt_name, examples)
                    run.write_records(f"{prompt_name}_repeat{repeat}.jsonl", records)
                    summaries.append({"repeat": repeat, **summary})
                    run.write_json("summary.json", summaries)
                    print(
                        f"{prompt_name} repeat={repeat} accuracy={summary['accuracy']:.4f} "
                        f"categories={summary['category_1']}/{summary['category_2']}/{summary['category_3']} "
                        f"{summary['generation_seconds']}s {summary['output_tokens_per_second']} tok/s",
                        flush=True,
                    )
        finally:
            server.stop()
        print(f"Saved to {run.path}")


if __name__ == "__main__":
    main()
