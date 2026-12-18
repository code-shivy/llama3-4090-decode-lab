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

def param_count(): ...          # layers + embed + lm_head (+ norms), honor tie_word_embeddings
def weight_bytes(): ...         # params * BYTES
def bytes_read_per_token(): ... # exclude the embedding lookup
def ceiling_tok_s(bw): ...      # bytes read per token / bw
def kv_bytes_per_token(): ...   # 2 * L * n_kv * head_dim * BYTES
def kv_capacity_tokens(): ...   # budget after weights and overhead
def flops_per_token(): ...      # 2 * params read
def ridge_batch(): ...          # where compute time = weight-read time
def step_time(B, ctx): ...      # max(weights/BW, B*flops/F) + KV read
def predicted_total_tok_s(B): ...

if __name__ == "__main__":
    # print every quantity with its formula, then the B = 1..64 curve
    ...