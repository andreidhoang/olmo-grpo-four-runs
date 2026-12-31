#!/usr/bin/env bash
# Run on the Mac. Code goes Mac -> GPU machine; results come GPU machine -> Mac.
#   scripts/gpu.sh status            machine state and GPU memory
#   scripts/gpu.sh push              copy code and data to the machine
#   scripts/gpu.sh run CMD...        push, run CMD in the project, then pull results
#   scripts/gpu.sh start CMD...      like run, but detached: it survives a lost connection
#   scripts/gpu.sh wait              follow the started job, pulling results every minute
#   scripts/gpu.sh pull              copy results to runs/ on the Mac
#   scripts/gpu.sh offers N [GPU]    list machines with N GPUs, without renting
#   scripts/gpu.sh setup             install a fresh machine and download the model
#   scripts/gpu.sh stop ID           pull results, then stop the rental (storage is still billed)
set -euo pipefail
HOST=${A5_HOST:-cs336-a5}
REMOTE=/root/reasoning-llm-rl
MODEL_COMMIT=a1847dff35000b4271fa70afc5db10fd29fedbdf
cd "$(dirname "$0")/.."

remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }

# Replaced files are kept on the machine in /root/backups. Empty local files are never sent,
# so an empty grpo.py here cannot erase a written one there.
push() {
  rsync -az --min-size=1 --backup --backup-dir="/root/backups/$(date +%Y%m%d-%H%M%S)" \
    --exclude='*.local.md' --exclude='.git' --exclude='.venv' --exclude='.pytest_cache' --exclude='__pycache__' \
    --exclude='*.egg-info' --exclude='.DS_Store' --exclude='/models' --exclude='/runs' \
    ./ "$HOST:$REMOTE/"
  remote "touch $REMOTE/cs336_alignment/__init__.py $REMOTE/tests/__init__.py"
}

pull() { mkdir -p runs; rsync -az "$HOST:$REMOTE/runs/" runs/; echo "Results are in runs/"; }

case "${1:-}" in
  status) remote "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv; df -h / | tail -1" ;;
  push) push ;;
  pull) pull ;;
  run)
    shift; push
    status=0
    remote "cd $REMOTE && source .venv/bin/activate && $(printf '%q ' "$@")" || status=$?
    pull; exit $status ;;
  start)
    shift; push
    job="cd $REMOTE && source .venv/bin/activate && $(printf '%q ' "$@")"
    remote "tmux has-session -t job 2>/dev/null && { echo 'A job is already running'; exit 1; }
      mkdir -p /root/logs; rm -f /root/logs/job.exit
      printf '%s\n' $(printf '%q' "$job") > /root/logs/job.sh
      tmux new-session -d -s job 'bash /root/logs/job.sh > /root/logs/job.log 2>&1; echo \$? > /root/logs/job.exit'"
    echo "Started. Follow it with: scripts/gpu.sh wait" ;;
  wait)
    while true; do
      code=$(remote "cat /root/logs/job.exit 2>/dev/null || (tmux has-session -t job 2>/dev/null && echo running || echo lost)") || code=unreachable
      if [[ $code != unreachable ]]; then pull >/dev/null; remote "grep -vE 'INFO|WARNING' /root/logs/job.log | tail -n 3"; fi
      case "$code" in
        running|unreachable) echo "$(date +%T) $code"; sleep "${A5_POLL:-60}" ;;
        lost) echo "The job disappeared, probably because the machine restarted"; exit 1 ;;
        *) echo "Finished with exit code $code. Results are in runs/"; exit "$code" ;;
      esac
    done ;;
  offers)
    vastai search offers "gpu_name=${3:-RTX_3090} num_gpus=${2:-1} reliability>=0.99 cuda_max_good>=12.9 inet_down>=500 disk_space>=100 direct_port_count>=1 verified=true rentable=true" --storage 100 -o dph_total ;;
  setup)
    remote "command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync git tmux curl); command -v ~/.local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; mkdir -p $REMOTE/runs; touch ~/.no_auto_tmux"
    push
    remote "export PATH=\$HOME/.local/bin:\$PATH; cd $REMOTE; uv sync --frozen --extra gpu & a=\$!
      (cd /root && uvx --with click --from huggingface_hub==1.13.0 hf download allenai/OLMo-2-0425-1B --revision $MODEL_COMMIT --local-dir $REMOTE/models/OLMo-2-0425-1B) & b=\$!
      wait \$a && wait \$b" ;;
  stop) pull; vastai stop instance "${2:?give the rental ID}" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
