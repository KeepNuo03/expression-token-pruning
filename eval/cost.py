"""Prefill FLOPs and measured time per request on a fixed subset.

FLOPs: operator count from the generate entry to the first generated token
(vision encoder, decoder prefill, auxiliary scoring, first-token head), with
torch.utils.flop_counter (matrix products, convolutions and attention, dense
attention formula, 1 MAC = 2 FLOPs). Element-wise operations, CPU-side selection,
preprocessing and decoding are not counted.

Time: complete request (image reading and preprocessing, generation, decoding)
and time to the first generated token, each condition repeated three times with
the order of conditions rotated per image, on one GPU with deterministic kernels
(CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before the process starts).

Subset: per dataset, the samples are split into four bins by visual-token count
quartile and 8 samples are taken from each bin in hash order of their ids,
giving 32 per dataset and 96 in total.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m eval.cost --model /path/Qwen2.5-VL-7B-Instruct \
        --samples samples.jsonl --out results/raw/cost.jsonl
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from exprune.engine import generate
from eval.run import METHODS, load, prepare, request

CONDITIONS = [('full', 1.0)] + [(m, r) for r in (0.2, 0.3, 0.5, 0.75)
                                for m in ('ours', 'feather', 'fastv', 'sparsevlm', 'hawk', 'vlm_pruner')]


def prefill_flops(model, inputs, method, expression):
    with FlopCounterMode(display=False) as counter:
        generate(model, inputs, method, expression=expression, max_new_tokens=1)
    return counter.get_total_flops()


def subset(samples, visual_tokens, per_bin=8, bins=4):
    chosen = []
    for dataset in sorted({s['dataset'] for s in samples}):
        rows = sorted((s for s in samples if s['dataset'] == dataset), key=lambda s: (visual_tokens[s['id']], s['id']))
        size = len(rows)
        for b in range(bins):
            part = rows[b * size // bins:(b + 1) * size // bins]
            part.sort(key=lambda s: hashlib.sha256(('cost|' + s['id']).encode()).hexdigest())
            chosen += part[:per_bin]
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise SystemExit('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

    model, processor, offsets = load(args.model, 'qwen2.5')
    samples = [json.loads(line) for line in Path(args.samples).read_text().splitlines()]
    tokens = {}
    for s in samples:
        inputs, _ = prepare(model, processor, offsets, s)
        grid = inputs['image_grid_thw'][0]
        tokens[s['id']] = int(grid[1] * grid[2]) // 4
    chosen = subset(samples, tokens)
    with Path(args.out).open('w') as stream:
        request(model, processor, offsets, chosen[0], 'full', 1.0, 'qwen2.5')  # warm-up, not recorded
        for i, sample in enumerate(chosen):
            inputs, expression = prepare(model, processor, offsets, sample)
            for method, ratio in CONDITIONS:
                flops = prefill_flops(model, inputs, METHODS[method](ratio), expression)
                stream.write(json.dumps(dict(id=sample['id'], dataset=sample['dataset'], group=sample['group'],
                                             method=method, ratio=ratio, kind='flops', flops=flops)) + '\n')
            for repeat in range(args.repeats):
                shift = (i + repeat) % len(CONDITIONS)
                for method, ratio in CONDITIONS[shift:] + CONDITIONS[:shift]:
                    row = request(model, processor, offsets, sample, method, ratio, 'qwen2.5')
                    keep = ('id', 'dataset', 'group', 'method', 'ratio', 'request_sec', 'ttft_sec',
                            'peak_allocated_bytes', 'tokens')
                    stream.write(json.dumps(dict({k: row[k] for k in keep}, kind='time', repeat=repeat)) + '\n')
            stream.flush()


if __name__ == '__main__':
    main()
