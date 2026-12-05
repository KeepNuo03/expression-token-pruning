"""Box parsing, IoU, Acc@0.5, mIoU, and the image-cluster bootstrap.

Qwen2.5-VL (as in the original runs): the first four numbers of the answer are the
box in original-image pixels; when all four lie in [0, 1.05] they are read as
fractions of the image size. An answer is valid only if it parses and generation
ended with EOS; an invalid answer scores IoU 0. IoU is rounded to 4 decimals
before the 0.5 threshold.

Qwen2-VL: the model answers in fractions of the image size. Four numbers in
[0, 1] are mapped to pixels; four numbers outside that range have unresolved
units and count as failures (the original summary also reported the bound where
they would all be correct). Answers without EOS or without four numbers are invalid.
"""
import re
from collections import defaultdict

NUMBER = re.compile(r'[-+]?\d*\.?\d+')


def first_four(text):
    numbers = NUMBER.findall(text or '')
    return [float(x) for x in numbers[:4]] if len(numbers) >= 4 else None


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score(text, natural_end, sample, family='qwen2.5'):
    """Returns dict(kind, box, iou, correct) for one answer."""
    box = first_four(text)
    width, height = sample['width'], sample['height']
    if box is None or not natural_end:
        kind, box = 'invalid', None
    elif family == 'qwen2.5':
        kind = 'pixels'
        if all(0 <= v <= 1.05 for v in box) and any(v > 1.0 for v in sample['bbox_xyxy']):
            kind, box = 'fraction', [box[0] * width, box[1] * height, box[2] * width, box[3] * height]
    elif family == 'qwen2':
        if all(0 <= v <= 1 for v in box):
            kind, box = 'fraction', [box[0] * width, box[1] * height, box[2] * width, box[3] * height]
        else:
            kind, box = 'unresolved_units', None
    else:
        raise ValueError(family)
    value = round(iou(box, sample['bbox_xyxy']), 4) if box is not None else 0.0
    return dict(kind=kind, box=box, iou=value, correct=int(value >= 0.5))


def summarize(rows):
    """Acc@0.5 and mIoU in percent for a list of scored rows."""
    n = len(rows)
    return dict(n=n, acc=100 * sum(r['correct'] for r in rows) / n, miou=100 * sum(r['iou'] for r in rows) / n,
                invalid=sum(r['kind'] == 'invalid' for r in rows),
                unresolved=sum(r['kind'] == 'unresolved_units' for r in rows))


def cluster_bootstrap(values, groups, draws=4000, seed=7):
    """95% interval of a mean (e.g. a paired accuracy difference) resampling whole images.

    values : one number per expression; groups : the image of each expression.
    The estimand is expression-weighted, so resampled images keep their sizes.
    """
    import numpy as np
    bank = defaultdict(list)
    for value, group in zip(values, groups):
        bank[group].append(float(value))
    keys = sorted(bank)
    sums = np.array([sum(bank[k]) for k in keys])
    sizes = np.array([len(bank[k]) for k in keys])
    pick = np.random.default_rng(seed).integers(0, len(keys), size=(draws, len(keys)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return dict(point=float(np.mean(values)), low=float(low), high=float(high), images=len(keys), draws=draws, seed=seed)
