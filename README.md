# Expression-guided visual token pruning for referring expression grounding

Code for the COMP 576 project. The method removes visual tokens inside the frozen
decoder of Qwen2.5-VL-7B in two stages and trains no parameter:

1. **Candidate pool (before block 8).** The attention of the last prompt token at the
   input of block 7 ranks the N visual tokens. The pool keeps the top tokens, a
   stride-3 grid, and per-cell quotas over a 6 x 6 partition of the image.
2. **Final set (before block 16).** The attention of the referring-expression tokens
   at the input of block 15 scores the pooled tokens. A greedy local-coverage
   selection over a radius-2 grid neighbourhood keeps exactly K = round(rN) tokens.

Kept tokens retain their original mRoPE positions; removal is physical, so later
blocks and decoding run on the shorter sequence.

## Layout

| Path | Content |
|---|---|
| `exprune/engine.py` | block-by-block prefill with a pruning hook before each block; greedy decoding with a per-block KV cache |
| `exprune/scoring.py` | auxiliary attention scores (last prompt token, expression tokens) |
| `exprune/selection.py` | candidate pool and local-coverage selection |
| `exprune/expression.py` | grounding prompt and the sequence positions of the expression tokens |
| `exprune/methods.py` | the proposed method and its three controlled variants |
| `baselines/` | FastV, SparseVLM, FEATHER, HAWK, VLM-Pruner at matched final budgets |
| `eval/data.py` | evaluation lists (RefCOCO, RefCOCO+, PR-Bench) |
| `eval/run.py` | one method at one or more ratios over a list; writes one JSON line per request |
| `eval/metrics.py` | box parsing, IoU, Acc@0.5, mIoU, image-cluster bootstrap |
| `eval/cost.py` | prefill FLOPs and measured request time on a 96-sample subset |
| `eval/summarize.py` | quality, paired-difference and cost tables |
| `data/` | the 500 COCO image ids and the 508 PR-Bench expressions that were evaluated |
| `results/` | the numbers reported on the poster |
| `tests/` | CPU tests, including comparisons with stored outputs of the research code |

## Installation

Python 3.10 or later, a CUDA GPU with at least 24 GB for the 7B models, and

```
pip install -r requirements.txt
```

The code targets `transformers==5.3.0` and `torch==2.6.0`; other versions change
module paths of the Qwen-VL implementations.

## Data

```
python -m eval.data --coco-images /path/coco/train2014 --prbench-images /path/PR-Bench/images --out samples.jsonl
```

* **RefCOCO / RefCOCO+** (UNC testA and testB): every expression of 500 COCO images,
  250 per split, giving 3,441 RefCOCO and 3,362 RefCOCO+ expressions. Annotations are
  read from the `jxu124/refcoco` and `jxu124/refcocoplus` parquet files at pinned
  revisions; images are COCO train2014.
* **PR-Bench**: 508 expressions on 256 images whose native resolution gives at least
  2,048 visual tokens, from `thisis1go/PR-Bench` (revision `d6fefc0`).

The image is passed at native resolution (min_pixels 3,136, max_pixels 12,845,056).
The prompt is `Please output the bounding box coordinates of: <expression>. Output ONLY the coordinates as [x1, y1, x2, y2], nothing else.`

## Experiments

Every command appends to its output file and skips finished requests. Add
`--datasets RefCOCO RefCOCO+` to restrict a run. `scripts/run_all.sh` runs every
experiment below in order.

| Poster item | Command (`python -m eval.run --model M --samples samples.jsonl --out results/raw/<name>.jsonl ...`) |
|---|---|
| Main comparison, 20/30/50/75% kept | `--method full`; `--method ours`; `--method fastv`; `--method sparsevlm`; `--method feather` |
| Ablation: no expression scoring (20%) | `--method ours_last_query --ratios 0.2` |
| Ablation: no spatial coverage (20%) | `--method ours_topk --ratios 0.2` |
| Extended: HAWK, VLM-Pruner | `--method hawk`; `--method vlm_pruner` |
| Extended: final choice at block 8 | `--method ours_early_lock --ratios 0.2` |
| Extended: Qwen2-VL-7B transfer | `--family qwen2 --method full`; `--method ours`, `feather` with `--ratios 0.2 0.5`; `fastv`, `sparsevlm`, `vlm_pruner` with `--ratios 0.5` |
| FLOPs and latency | `CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m eval.cost --model M --samples samples.jsonl --out results/raw/cost.jsonl` |

Tables: `python -m eval.summarize results/raw/*.jsonl --out results/my_run`.

Settings shared by every method: batch size one, greedy decoding with the
checkpoint's repetition penalty (1.05 for Qwen2.5-VL-7B, 1.0 for Qwen2-VL-7B), at most
32 new tokens, SDPA attention, FP16 for Qwen2.5-VL and BF16 for Qwen2-VL. Every
pruning method ends with exactly round(rN) visual tokens. A prediction is valid only
if four numbers can be read from the answer and generation ended with EOS; IoU is
computed against the original-image box, and Acc@0.5 counts IoU of at least 0.5.
Paired differences use a 95% bootstrap over images (4,000 draws, seed 7).

## Reported results

`results/poster_quality.csv` (Acc@0.5 and mIoU of every poster experiment) and
`results/poster_cost.csv` (prefill TFLOPs per sample at each ratio; request and
first-token time in ms at 20% on one RTX 3090) hold the numbers shown on the poster.

## Verification

`python -m unittest discover -s tests -t .` runs on CPU in under a minute.

* **Equivalence with the research code.** The research code was run on randomly
  initialized Qwen2.5-VL models with 28 decoder blocks (`tests/tiny.py`; three image
  grids, four ratios, up to 32 generated tokens), and its outputs are stored in
  `tests/reference/`. This implementation reproduces the generated tokens, the kept
  grid positions at every pruning step and the visual-token count at every block for
  the proposed method and its three variants (66 runs including FEATHER, FastV and
  SparseVLM) and for HAWK (12 runs). For VLM-Pruner the kept positions and counts
  match in 12 of 12 runs; generated tokens are not compared, because the research
  code decoded with its own engine, whose attention numerics differ from
  transformers at the hidden size this test needs.
* **Selection core.** The candidate pool and the coverage selection reproduce the
  research code on 40 random grids and 160 budgets.
* **Expression positions.** The expression-token positions match those recorded by the
  evaluated runs for six PR-Bench expressions (needs the Qwen2.5-VL tokenizer; set
  `QWEN25_VL_PATH` to a local checkpoint).
* **Engine.** Without pruning, the block-by-block engine generates the same tokens as
  `model.generate` on tiny Qwen2.5-VL and Qwen2-VL models.

Limits of this verification:

* No comparison has been run yet on the real 7B models. The reported runs used a
  development build of transformers 5.3 on an RTX 3090; small numerical differences
  between builds or GPUs can change some greedy outputs.
* The Qwen2-VL rows on the poster came from an earlier implementation that is not
  part of this repository. Here the same hooks run on Qwen2-VL; only the unpruned
  engine has been checked against `model.generate`. HAWK is not run on Qwen2-VL,
  because its published head weights are for Qwen2.5-VL-7B.
* The Qwen2-VL coordinate rule (four numbers in [0, 1] are fractions; other numbers
  have unresolved units and count as failures) follows the recorded protocol of that
  run; its parser source was not available.
* `eval.cost` counts operators with `torch.utils.flop_counter` and draws its 96-sample
  subset by the same quartile rule as the reported measurement, but not the identical
  samples, so absolute values can differ slightly from `results/poster_cost.csv`.
* The poster also lists recovering tokens near the target, which gave no consistent
  gain and is not part of the final method; it is not included here.

## Baseline adaptations

All baselines run on Qwen2.5-VL with their published scoring rules and keep exactly
round(rN) visual tokens. Details are in the docstring of each file.

* **FastV**: last-token attention at block 2; block 2 already attends only to the kept tokens.
* **SparseVLM** (v1.5, commit 734d900): text raters, contraction after blocks 2, 6 and 15, token recycling with density-peak clustering; stage budgets rescaled from the author schedule.
* **FEATHER**: last-token attention without RoPE at blocks 7 and 15; stage 1 keeps the top r^(1/3) fraction plus a stride-3 grid.
* **HAWK**: block-0 instruction queries weighted by the published per-head importance of Qwen2.5-VL-7B; pruning before block 0.
* **VLM-Pruner**: pivot and redundancy-aware selection before block 2 with the spatial term, followed by aggregation of discarded tokens into kept tokens.
