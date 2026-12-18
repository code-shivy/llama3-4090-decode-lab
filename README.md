# Step 1: Predictions (frozen before any measurement)

Predicted decode speed and memory use for Llama 3 8B (bf16) on one RTX 4090,
computed only from `config.json` and published GPU specs. No GPU was used.

## Files
- `config.json`: model config from `unsloth/llama-3-8b` (ungated mirror)
- `predict.py`: computes every number below from the config
- `predictions.md`: output of `python3 predict.py` (do not edit by hand)

## Reproduce
```bash
python3 predict.py > predictions.md
```

## Inputs
| Kind | Values | Source |
|---|---|---|
| Config | hidden 4096, 32 layers, 32 heads, 8 KV heads, FFN 14336, vocab 128256 | `config.json` |
| Hardware | bandwidth 1,008 GB/s (spec), 875 GB/s (realistic), 23.99 GiB VRAM, 165 TFLOPS dense BF16
| Assumptions | 0.90 GPU memory utilization, 1 to 2 GiB overhead, 100 TFLOPS achieved, average context 300 tokens | stated in `predict.py` |

## Key predictions
| Quantity | Formula | Prediction |
|---|---|---|
| Parameters | layers + embedding + LM head + norms | 8,030,261,248 |
| Weight memory | params × 2 B | 16.06 GB (14.96 GiB) |
| Bytes read per token | (params − embedding) × 2 B | 15.01 GB |
| Single-user ceiling | bytes read ÷ bandwidth | 58 to 67 tok/s |
| KV cache per token | 2 × 32 × 8 × 128 × 2 B | 128 KiB |
| KV capacity in vLLM | (0.90 × VRAM − weights − overhead) ÷ 128 KiB | about 38k to 46k tokens |
| Ridge point | peak FLOPS ÷ bandwidth | about 164 rows |
| Total tok/s, B = 1 to 64 | B ÷ T_step(B) | see `predictions.md` |

## Rules
- Committed before any benchmark. Later steps compare against these numbers;
  differences are explained in the main README, not fixed here.
- Frozen at commit: `0b6b8f3e71ff46c36570b0230cb326c8be61f6b3`
