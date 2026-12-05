"""Run one method at one or more retention ratios over an evaluation list.

    python -m eval.run --model /path/Qwen2.5-VL-7B-Instruct --family qwen2.5 \
        --samples samples.jsonl --method ours --ratios 0.2 0.3 0.5 0.75 --out results/raw/ours.jsonl

Settings shared by all methods: batch size one, native image resolution
(min_pixels 3136, max_pixels 12845056), greedy decoding with the checkpoint's
repetition penalty (1.05 for Qwen2.5-VL-7B; 1.0 for Qwen2-VL-7B as in the transfer
run), at most 32 new tokens, SDPA attention, FP16 for Qwen2.5-VL and BF16 for
Qwen2-VL. The output file is appended to, and finished (id, method, ratio)
entries are skipped, so an interrupted run can be resumed.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from baselines.fastv import FastV
from baselines.feather import Feather
from baselines.hawk import Hawk
from baselines.sparsevlm import SparseVLM
from baselines.vlm_pruner import VLMPruner
from exprune.engine import generate
from exprune.expression import expression_positions, messages
from exprune.methods import ExpressionPruner
from eval.metrics import score

METHODS = {
    'full': lambda r: None,
    'ours': lambda r: ExpressionPruner(r),
    'ours_last_query': lambda r: ExpressionPruner(r, query='last'),    # ablation: no expression scoring
    'ours_topk': lambda r: ExpressionPruner(r, late='topk'),           # ablation: no spatial coverage
    'ours_early_lock': lambda r: ExpressionPruner(r, lock='early'),    # extended: final choice at block 8
    'fastv': lambda r: FastV(r),
    'sparsevlm': lambda r: SparseVLM(r),
    'feather': lambda r: Feather(r),
    'hawk': lambda r: Hawk(r),                               # head weights published for Qwen2.5-VL-7B
    'vlm_pruner': lambda r: VLMPruner(r),
}
MIN_PIXELS, MAX_PIXELS = 3136, 12845056


def load(path, family):
    from transformers import AutoProcessor, AutoTokenizer
    if family == 'qwen2.5':
        from transformers import Qwen2_5_VLForConditionalGeneration as Model
        dtype = torch.float16
    elif family == 'qwen2':
        from transformers import Qwen2VLForConditionalGeneration as Model
        dtype = torch.bfloat16
    else:
        raise ValueError(family)
    torch.manual_seed(7)
    model = Model.from_pretrained(path, dtype=dtype, attn_implementation='sdpa').to('cuda').eval()
    if family == 'qwen2':
        model.generation_config.repetition_penalty = 1.0
    processor = AutoProcessor.from_pretrained(path, use_fast=False)
    images = processor.image_processor
    images.min_pixels, images.max_pixels = MIN_PIXELS, MAX_PIXELS
    images.size = {'shortest_edge': MIN_PIXELS, 'longest_edge': MAX_PIXELS}
    offsets = AutoTokenizer.from_pretrained(path, use_fast=True)  # only for expression character offsets
    return model, processor, offsets


def prepare(model, processor, offsets, sample):
    from PIL import Image
    image = Image.open(sample['image']).convert('RGB')
    rendered = processor.apply_chat_template(messages(sample['image'], sample['expression']),
                                             tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[rendered], images=[image], return_tensors='pt')
    if 'mm_token_type_ids' not in inputs:
        inputs['mm_token_type_ids'] = (inputs['input_ids'] == model.config.image_token_id).int()
    expression = expression_positions(offsets, rendered, sample['expression'], inputs['input_ids'][0].tolist())
    return {k: v.to(model.device) for k, v in inputs.items()}, expression


def request(model, processor, offsets, sample, method_name, ratio, family):
    """One complete request: read and preprocess the image, generate, decode, score."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    first = []
    began = time.perf_counter()
    inputs, expression = prepare(model, processor, offsets, sample)
    method = METHODS[method_name](ratio)
    out = generate(model, inputs, method, expression=expression, max_new_tokens=32,
                   on_token=lambda token: first or first.append(time.perf_counter()))
    text = processor.tokenizer.decode(out['tokens'], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    torch.cuda.synchronize()
    ended = time.perf_counter()
    visual = out['visual_per_block']
    if method is not None and visual[-1] != max(1, round(ratio * visual[0])):
        raise RuntimeError('final visual budget differs from round(ratio * N)')
    row = dict(id=sample['id'], dataset=sample['dataset'], split=sample['split'], group=sample['group'],
               method=method_name, ratio=ratio, visual_tokens=visual[0], visual_per_block=visual,
               tokens=out['tokens'], text=text, natural_end=out['natural_end'],
               request_sec=ended - began, ttft_sec=first[0] - began,
               peak_allocated_bytes=torch.cuda.max_memory_allocated())
    row.update(score(text, out['natural_end'], sample, family))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--family', choices=('qwen2.5', 'qwen2'), default='qwen2.5')
    parser.add_argument('--samples', required=True, help='JSON lines written by eval.data')
    parser.add_argument('--datasets', nargs='*', help='restrict to these datasets')
    parser.add_argument('--method', choices=sorted(METHODS), required=True)
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.2, 0.3, 0.5, 0.75])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    samples = [json.loads(line) for line in Path(args.samples).read_text().splitlines()]
    if args.datasets:
        samples = [s for s in samples if s['dataset'] in args.datasets]
    ratios = [1.0] if args.method == 'full' else args.ratios
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done.add((row['id'], row['method'], row['ratio']))
    model, processor, offsets = load(args.model, args.family)
    with out.open('a') as stream:
        for ratio in ratios:
            for sample in samples:
                if (sample['id'], args.method, ratio) in done:
                    continue
                row = request(model, processor, offsets, sample, args.method, ratio, args.family)
                stream.write(json.dumps(row) + '\n')
                stream.flush()


if __name__ == '__main__':
    main()
