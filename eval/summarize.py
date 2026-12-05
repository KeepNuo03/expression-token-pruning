"""Tables from the raw result files of eval.run and eval.cost.

    python -m eval.summarize results/raw/*.jsonl --out results/my_run
writes quality.csv (Acc@0.5 and mIoU per dataset, method and ratio),
paired.csv (accuracy difference of the proposed method against every other method at the same
ratio, with a 95% image-cluster bootstrap interval, 4,000 draws, seed 7) and,
when cost rows are present, cost.csv (mean prefill TFLOPs, request and
first-token time in ms).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from eval.metrics import cluster_bootstrap, summarize


def read(paths):
    quality, cost = [], []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            (cost if 'kind' in row and row['kind'] in ('flops', 'time') else quality).append(row)
    return quality, cost


def write(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+')
    parser.add_argument('--out', required=True)
    parser.add_argument('--reference', default='ours')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    quality, cost = read(args.files)

    cells = defaultdict(list)
    for row in quality:
        cells[row['dataset'], row['method'], row['ratio']].append(row)
    table = []
    for (dataset, method, ratio), rows in sorted(cells.items()):
        s = summarize(rows)
        table.append(dict(dataset=dataset, method=method, ratio=ratio, n=s['n'], acc=round(s['acc'], 2),
                          miou=round(s['miou'], 2), invalid=s['invalid'], unresolved=s['unresolved']))
    write(out / 'quality.csv', table)

    paired = []
    for (dataset, method, ratio), rows in sorted(cells.items()):
        ref = cells.get((dataset, args.reference, ratio))
        if method == args.reference or not ref:
            continue
        ours = {r['id']: r for r in ref}
        common = [r for r in rows if r['id'] in ours]
        diff = [100 * (ours[r['id']]['correct'] - r['correct']) for r in common]
        ci = cluster_bootstrap(diff, [r['group'] for r in common])
        paired.append(dict(dataset=dataset, ratio=ratio, method=args.reference, versus=method, n=len(common),
                           acc_difference=round(ci['point'], 2), low=round(ci['low'], 2), high=round(ci['high'], 2),
                           images=ci['images']))
    write(out / 'paired.csv', paired)

    groups = defaultdict(lambda: defaultdict(list))
    for row in cost:
        key = (row['method'], row['ratio'])
        if row['kind'] == 'flops':
            groups[key]['tflops'].append(row['flops'] / 1e12)
        else:
            groups[key]['request_ms'].append(1000 * row['request_sec'])
            groups[key]['ttft_ms'].append(1000 * row['ttft_sec'])
    write(out / 'cost.csv', [dict(method=m, ratio=r, **{k: round(sum(v) / len(v), 2) for k, v in g.items()})
                             for (m, r), g in sorted(groups.items())])


if __name__ == '__main__':
    main()
