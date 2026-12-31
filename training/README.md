# Reproduce the training runs

This directory contains our original training and evaluation files, the GPU operations scripts, the development notebook, the tests we added and the changes to the upstream test adapter. The seven modules in [src](src) are the files used for the reported runs. They retain their original package imports.

## Build a working tree

Start in the repository root with Git, Node.js 18 or later and uv. Use a fresh clone with no existing workspace directory.

```sh
node prepare.mjs
cd workspace
uv run --frozen --with matplotlib==3.11.2 pytest -q tests/test_grpo.py tests/test_grpo_setup.py tests/test_evaluation.py tests/test_plot_runs.py
```

[The preparation utility](../prepare.mjs) fetches the exact upstream revision `c2734a26308710949fe13226960a1e8cece94b7e` credited in [reference 4](../README.md#references). It checks out the upstream runtime, grading utilities, prompts, GSM8K data, dependency lock, tests and fixtures locally. It applies [our adapter changes](tests/adapters.patch), places the original modules in their expected package and verifies [15 file hashes](checksums.json). It leaves an existing workspace intact. The assembled files and dependencies stay local. An internet connection is required for initial setup.

The test selection covers the reported reasoning experiments. The upstream safety supplement is separate and incomplete. The [notebook](notebooks/grpo_build.ipynb) records development on small examples and may require selecting a local Python kernel.

## Run on two GPUs

Run the following from the assembled workspace on a Linux x86-64 machine with two compatible NVIDIA GPUs, CUDA 12.9 support and Python 3.12 development headers. The measured hosts provided 46,068 MiB per GPU. Reserve enough disk space for dependencies, model files and results. The frozen GPU environment uses a third-party FlashAttention wheel specified upstream. Review the dependency sources before installation.

```sh
uv sync --frozen --extra gpu
uvx --with click --from huggingface_hub==1.13.0 hf download allenai/OLMo-2-0425-1B --revision a1847dff35000b4271fa70afc5db10fd29fedbdf --local-dir models/OLMo-2-0425-1B
.venv/bin/python scripts/check_weight_sync.py
```

Confirm that the log-probability gap increases after perturbation and returns to the noise floor after restoration. The next command launches one full run on the current machine. Use seed 0, 1, 2 or 3 for separate starts. Running on rented hardware incurs charges.

```sh
.venv/bin/python -m cs336_alignment.train_grpo --variant grpo --prompt r1_zero --seed 0 --num-rollout-steps 200
```

The policy runs on device 0 and the sampling server on device 1. The [loop](src/train_grpo.py) writes to `runs/grpo/`. Expect 200 training records, 21 validation passes and five sampled rollout batches for a completed run. The script does not automatically export final weights or resumable optimizer state. Save the run directory before releasing a host. Exact trajectories can vary across devices and repeated runs.

To plot the local runs with the GPU environment retained, use the following command.

```sh
uv run --frozen --extra gpu --with matplotlib==3.11.2 python -m cs336_alignment.plot_runs
```

## Source map

| Component | Files |
|---|---|
| Loss, advantage, response masking and optimizer step | [grpo.py](src/grpo.py) |
| Training loop and runtime configuration | [train_grpo.py](src/train_grpo.py), [grpo_setup.py](src/grpo_setup.py) |
| Evaluation and prompting experiments | [evaluation.py](src/evaluation.py), [prompting_baselines.py](src/prompting_baselines.py) |
| Run records and plots | [run_store.py](src/run_store.py), [plot_runs.py](src/plot_runs.py) |
| GPU operations | [weight synchronization](scripts/check_weight_sync.py), [GPU and cache telemetry](scripts/gpu_memory.sh), [SSH helper](scripts/gpu.sh) |
| Validation | [tests and adapter patch](tests/) |

The SSH helper is optional. Use its assembled copy from the workspace, inspect its transfer exclusions and remote path, and set the host alias explicitly before any use. It transfers the working directory and can execute commands remotely. Its stop action leaves storage allocated. No rental or account credentials are included.
