#!/bin/bash
# Live memory view: GPU memory reserved, and KV cache really in use. Ctrl+C to quit.
U=http://127.0.0.1:8000/metrics
while true; do
  G=$(nvidia-smi -i 1 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F", " '{printf "%.1f / %.1f GiB", $1/1024, $2/1024}')
  curl -sf $U | awk -v g="$G" -v t="$(date +%T)" '
    /^vllm:cache_config_info/ {match($0,/num_gpu_blocks="[0-9]+"/); b=substr($0,RSTART+16,RLENGTH-17); match($0,/[{,]block_size="[0-9]+"/); s=substr($0,RSTART+13,RLENGTH-14); cap=b*s}
    /^vllm:kv_cache_usage_perc/ {u=$NF} /^vllm:num_requests_running/ {r=$NF} /^vllm:num_requests_waiting\{/ {w=$NF}
    END {if(cap) printf "%s | GPU 1 reserved %s | KV cache in use %5.1f%% = %6d of %d tokens | running %d waiting %d\n", t,g,u*100,u*cap,cap,r,w}' || echo "server not reachable"
  sleep ${1:-1}
done
