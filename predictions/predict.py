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

def param_count():
    ## Returns total number of parameters in the model
    layers = cfg.get("num_hidden_layers")
    embed = cfg.get("hidden_size") * cfg.get("vocab_size")
    ffn = 2 * layers * cfg.get("hidden_size") * cfg.get("intermediate_size")
    attn = 4 * layers * cfg.get("hidden_size") * cfg.get("hidden_size")
    lm_head = cfg.get("hidden_size") * cfg.get("vocab_size")
    return embed + ffn + attn + lm_head
def weight_bytes():
    ## Shows bytes read per token
    return param_count() * BYTES
def bytes_read_per_token():
    return weight_bytes()
def ceiling_tok_s(bw):
    ## Returns the ceiling of token processing speed given bandwidth
    return bytes_read_per_token() / bw
def kv_bytes_per_token():
    ## Returns KV bytes read per token
    return 2 * cfg.get("num_hidden_layers") * cfg.get("num_key_value_heads") * head_dim * BYTES
def kv_capacity_tokens():
    ## Returns the number of tokens that can fit in KV cache given VRAM budget
    return (VRAM_GIB * 1024**3 * UTIL - OVERHEAD_GIB[0] * 1024**3) // kv_bytes_per_token()
def flops_per_token():
    ## Returns FLOPs required per token
    return 2 * param_count()
def ridge_batch():
    ## Returns the batch size where compute time equals weight-read time
    return weight_bytes() / (BW_SPEC / BYTES)  # Simplified estimate assuming bytes per FLOP ratio
def step_time(B, ctx):
    ## Returns the step time for a given batch size B and context length ctx
    weight_time = weight_bytes() / BW_SPEC
    compute_time = B * flops_per_token() / BW_SPEC  # Simplified, assuming BW_SPEC as proxy for FLOPs
    kv_time = kv_bytes_per_token() * ctx / BW_SPEC
    return max(weight_time, compute_time) + kv_time
def predicted_total_tok_s(B):
    ## Returns the predicted total tokens per second for a given batch size B
    ctx = kv_capacity_tokens()
    return B / step_time(B, ctx)

if __name__ == "__main__":
    # print every quantity with its formula, then the B = 1..64 curve
    print("Parameter count:", param_count())
    print("Weight bytes per token:", weight_bytes())
    print("KV bytes per token:", kv_bytes_per_token())
    print("KV capacity tokens:", kv_capacity_tokens())
    print("FLOPs per token:", flops_per_token())
    print("Ridge batch size:", ridge_batch())
    for B in range(1, 65):
        print(f"B = {B}, predicted total tokens/s: {predicted_total_tok_s(B)}")