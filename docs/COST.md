# Cost measurement

`eval/cost.py` measures two quantities on a 96-sample subset (per dataset, four
visual-token-count quartile bins with 8 samples each).

## Run the benchmark

From the repository root, use the Qwen2.5-VL-7B-Instruct checkpoint and
`samples.jsonl` prepared as described in the [README](../README.md#data).
The cost script requires a CUDA GPU and the cuBLAS setting shown below.

```bash
mkdir -p results/raw
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m eval.cost --model /path/Qwen2.5-VL-7B-Instruct \
    --samples samples.jsonl --out results/raw/cost.jsonl
python -m eval.summarize results/raw/cost.jsonl --out results/my_run
```

Each run replaces `results/raw/cost.jsonl`. The summary is written to
`results/my_run/cost.csv`.

Columns of `results/poster_cost.csv`:

| Column | Meaning |
|---|---|
| method | pruning method (`full` = no pruning) |
| ratio | fraction of visual tokens kept |
| prefill_tflops | mean operator count from the start of generation to the first generated token, in TFLOPs |
| request_ms | mean time of a complete request (image reading, preprocessing, generation, decoding), in ms |
| ttft_ms | mean time to the first generated token, in ms |

Request and first-token times were measured at the 20% ratio only, on one RTX 3090.
