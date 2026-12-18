## Roadmap

| # | Step | What it answers | Folder | Status |
|---|---|---|---|---|
| 1 | Predictions | What should the numbers be, from config.json and GPU specs alone? | `predictions/` | Done |
| 2 | GPU microbenchmarks | What are this 4090's real memory bandwidth and matmul speed, and why does batching help? | `microbench/` | Planned |
| 3 | Serve with vLLM | Do weight memory and KV-cache size match the predictions? | `serve/` | Planned |
| 4 | Benchmark, batch 1 to 64 | How do per-user speed, total throughput and time to first token scale? | `bench/` | Planned |
| 5 | GPU telemetry | What do power, clocks and memory do during the benchmark? | `telemetry/` | Planned |
| 6 | Profile one decode step | Where does the time go, and does it match where the bytes are? | `profile/` | Planned |
| 7 | Compare and explain | Where and why does measurement differ from prediction? | `results/` | Planned |

# llama3-4090-decode-lab

Can the decode speed of Llama 3 8B on an RTX 4090 be predicted from config.json
and published GPU specs alone, and where does reality differ?

Status: Step 1 (predictions) done. Steps 2 to 7 in progress.

## Layout
predictions/ microbench/ serve/ bench/ telemetry/ profile/ results/
