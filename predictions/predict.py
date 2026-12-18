import json

cfg = json.load(open("config.json"))
d, L = cfg["hidden_size"], cfg["num_hidden_layers"]
ffn, V = cfg["intermediate_size"], cfg["vocab_size"]
n_heads, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
head_dim = cfg.get("head_dim", d // n_heads)
BYTES = 2  # bf16

BW_SPEC, BW_REAL = 1008e9, 875e9
VRAM_GIB = 23.99
UTIL, OVERHEAD_GIB = 0.90, (1.0, 2.0)
F_PEAK, F_ACHIEVED = 165e12, 100e12   # check dense BF16 on NVIDIA's spec sheet
AVG_CTX = 300

def param_count():
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    attn = d * q_dim + 2 * d * kv_dim + q_dim * d
    mlp = 3 * d * ffn
    per_layer = attn + mlp + 2 * d
    embed = V * d
    lm_head = 0 if cfg["tie_word_embeddings"] else V * d
    return L * per_layer + embed + lm_head + d

def bytes_read_per_token():
    return (param_count() - V * d) * BYTES   # embedding is a row lookup

def ceiling_tok_s(bw):
    return bw / bytes_read_per_token()

def kv_capacity_tokens(overhead_gib):
    budget = VRAM_GIB * 1024**3 * UTIL - weight_bytes() - overhead_gib * 1024**3
    return budget // kv_bytes_per_token()

def flops_per_token():
    return 2 * (param_count() - V * d)

def ridge_batch(bw=BW_SPEC):
    return F_PEAK / bw

def step_time(B, ctx=AVG_CTX, bw=BW_REAL, f=F_ACHIEVED):
    weights = bytes_read_per_token() / bw
    compute = B * flops_per_token() / f
    kv = B * ctx * kv_bytes_per_token() / bw
    return max(weights, compute) + kv

def weight_bytes():
    return (param_count()) * BYTES

def kv_bytes_per_token():
    return 2 * L * n_kv * head_dim * BYTES
def predicted_total_tok_s(B):
    ## Returns the predicted total tokens per second for a given batch size B
    ctx = kv_capacity_tokens()
    return B / step_time(B, ctx)

if __name__ == "__main__":
    print("Parameter count:", param_count())
    print("Weight bytes (total):", weight_bytes(), f"= {weight_bytes()/1e9:.2f} GB = {weight_bytes()/1024**3:.2f} GiB")
    print("Bytes read per decoded token:", bytes_read_per_token(), f"= {bytes_read_per_token()/1e9:.2f} GB")
    for bw in (BW_REAL, BW_SPEC):
        print(f"Ceiling at {bw/1e9:.0f} GB/s: {ceiling_tok_s(bw):.1f} tok/s")
    print("KV bytes per token:", kv_bytes_per_token(), f"= {kv_bytes_per_token()/1024:.0f} KiB")
    for oh in OVERHEAD_GIB:
        print(f"KV capacity with {oh} GiB overhead: {int(kv_capacity_tokens(oh))} tokens")
    print("FLOPs per token:", flops_per_token())
    print(f"Ridge batch (F_PEAK/BW_SPEC): {ridge_batch():.0f}")
    for B in (1, 2, 4, 8, 16, 32, 64):
        print(f"B = {B:2d}: step {step_time(B)*1000:.2f} ms, total {B/step_time(B):.0f} tok/s")