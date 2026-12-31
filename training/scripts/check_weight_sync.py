"""Machine check only: does the course weight sync really reach vLLM?
Compares log-probs of fixed text, because greedy text can flip on tiny numeric noise."""
import time, torch
from cs336_alignment.evaluation import MODEL_DIR
from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.vllm_utils import VLLMServer, _http_json
M = str(MODEL_DIR)
texts = ["The capital of France is Paris, a city on the Seine.", "Water boils at 100 degrees Celsius at sea level.",
         "Question: What is 12 + 30?\nAnswer: 42", "Once upon a time there was a small village near the sea."]
s = VLLMServer(model_id=M, gpu=1, gpu_memory_utilization=0.70)
def score():
    out = []
    for x in texts:
        r = _http_json("POST", s.base_url + "/v1/completions", dict(model=M, prompt=x, max_tokens=1, temperature=0, prompt_logprobs=0, return_token_ids=True))
        c = r["choices"][0]
        out += [p[str(i)]["logprob"] for i, p in zip(c["prompt_token_ids"], c["prompt_logprobs"]) if p]
    return torch.tensor(out)
gap = lambda x, y: (x - y).abs().max().item()
try:
    t = time.time(); s.start(); print(f"server start {time.time()-t:.0f}s", flush=True)
    policy, _ = get_model_and_tokenizer(M, "cuda:0")
    base = score(); print("tokens scored", len(base))
    noise = max(gap(score(), base) for _ in range(3)); print(f"noise, no sync: {noise:.4f}")
    s.init_weight_sync("cuda:0")
    t = time.time(); s.sync_policy_weights(policy); print(f"sync time {time.time()-t:.1f}s")
    print(f"gap, unchanged weights: {gap(score(), base):.4f}")
    w = policy.model.norm.weight; keep = w.detach().clone()
    with torch.no_grad(): w.neg_()
    s.sync_policy_weights(policy); print(f"gap, changed weights: {gap(score(), base):.4f}")
    with torch.no_grad(): w.copy_(keep)
    s.sync_policy_weights(policy); print(f"gap, restored weights: {gap(score(), base):.4f}")
finally:
    s.stop()
