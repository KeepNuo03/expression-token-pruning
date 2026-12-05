# Cost measurement

`eval/cost.py` measures prefill FLOPs and latency on 96 samples. For each
dataset (RefCOCO, RefCOCO+, and PR-Bench), it sorts samples by visual-token
count, splits them into four quartile bins, and takes eight per bin in a
deterministic order based on sample IDs. The poster used the same quartile
rule with a different set of samples, so rerun values can differ.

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

## Measurement and reported results

FLOPs are counted with `torch.utils.flop_counter` (one multiply–accumulate
equals two FLOPs). The count covers the vision encoder, decoder prefill,
auxiliary scoring, and the first-token head. It excludes element-wise
operations, CPU-side selection, preprocessing, and subsequent decoding.
Latency starts before image loading. The script warms up once, then by
default times each condition three times per sample and rotates the order
of conditions.

The [poster cost table](../results/poster_cost.csv) has these columns.

| Column | Meaning |
|---|---|
| method | pruning method (`full` = no pruning) |
| ratio | fraction of visual tokens kept |
| prefill_tflops | mean counted FLOPs from generation entry through the first generated token, in TFLOPs |
| request_ms | mean time of a complete request (image reading, preprocessing, generation, decoding), in ms |
| ttft_ms | mean elapsed time from the start of the request to the first generated token, in ms |

The poster reports latency on one RTX 3090 for the unpruned `full` run
(`ratio = 1.0`) and for FastV, SparseVLM, FEATHER, and the proposed method
(`ours`) at 20% retention. Blank latency cells indicate unreported values.
