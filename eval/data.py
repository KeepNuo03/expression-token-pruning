"""Evaluation lists: RefCOCO and RefCOCO+ (500 COCO images) and PR-Bench (508 expressions).

RefCOCO / RefCOCO+ (UNC splits): every expression of the 500 images listed in
data/refcoco_images.json, read from the public jxu124 parquet files at pinned
revisions. The box is the COCO annotation box (x, y, w, h) converted to corners.

PR-Bench: the 508 expressions listed in data/prbench_508.jsonl, taken from
annotation.jsonl and images.zip of thisis1go/PR-Bench at a pinned revision
(256 images with at least 2,048 visual tokens at native resolution).

Each sample is a dict with id, dataset, split, image (path), group (the unit for
the image-cluster bootstrap), expression, bbox_xyxy, width, height.
"""
import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data'

REFCOCO_PARQUET = {
    ('RefCOCO', 'testA'): ('jxu124/refcoco', '9fba8200c5326e996f789191f095bd464ef1d09e',
                           'data/test-00000-of-00001-82af0c1b600890ac.parquet',
                           'd7d13f7b67b783d345b016f49e81d0499cab1039870e3e65c870f4457745df99'),
    ('RefCOCO', 'testB'): ('jxu124/refcoco', '9fba8200c5326e996f789191f095bd464ef1d09e',
                           'data/testB-00000-of-00001-60990e4598892dc1.parquet',
                           'd208cd210463ca7c50f12fdeeed315b8c726c079c22d164edd3bcc7041a35968'),
    ('RefCOCO+', 'testA'): ('jxu124/refcocoplus', '12e20b0b6039fbf656e89e2f26597e84c1037847',
                            'data/test-00000-of-00001-2b8e5d26906553b9.parquet',
                            'a4747ed6e8af64469ef00e13505c3f06aa41adda5dbfbc094fcd8cb0d5b00bb2'),
    ('RefCOCO+', 'testB'): ('jxu124/refcocoplus', '12e20b0b6039fbf656e89e2f26597e84c1037847',
                            'data/testB-00000-of-00001-4f1178d399f1874a.parquet',
                            '6ece6e2caa0fd316038f1f72c81686f5510814a368e055f68e511d06e6415d46'),
}
PRBENCH_REVISION = ('thisis1go/PR-Bench', 'd6fefc0cd779afddc5c83c8603cb34ae4f6c7e79')


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def refcoco_samples(coco_images):
    """coco_images: directory holding the COCO train2014 images (COCO_train2014_*.jpg)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    chosen = json.loads((DATA / 'refcoco_images.json').read_text())
    rows = []
    for (dataset, split), (repo, revision, path, digest) in REFCOCO_PARQUET.items():
        local = hf_hub_download(repo, path, repo_type='dataset', revision=revision)
        raw = Path(local).read_bytes()
        if _sha256(raw) != digest:
            raise ValueError(f'unexpected parquet content for {dataset} {split}')
        keep = set(chosen['image_ids'][split])
        for ref in pq.read_table(io.BytesIO(raw)).to_pylist():
            image = json.loads(ref['raw_image_info'])
            if int(image['id']) not in keep:
                continue
            x, y, w, h = json.loads(ref['raw_anns'])['bbox']
            for sentence in ref['sentences']:
                rows.append(dict(
                    id=f"{dataset}-{split}-r{ref['ref_id']}-s{sentence['sent_id']}",
                    dataset=dataset, split=split, group=f"coco_{image['id']}",
                    image=str(Path(coco_images) / image['file_name']),
                    expression=sentence['sent'], bbox_xyxy=[x, y, x + w, y + h],
                    width=image['width'], height=image['height']))
    counts = Counter(f"{r['dataset']}/{r['split']}" for r in rows)
    if dict(counts) != chosen['expected_expressions']:
        raise ValueError(f'expression counts differ from the evaluated lists: {dict(counts)}')
    rows.sort(key=lambda r: (r['dataset'], r['split'], r['id']))
    return rows


def prbench_samples(image_dir, verify=True):
    """image_dir: the extracted images/ folder of PR-Bench's images.zip."""
    rows = []
    for line in (DATA / 'prbench_508.jsonl').read_text().splitlines():
        item = json.loads(line)
        path = Path(image_dir) / item['image_file']
        if verify and _sha256(path.read_bytes()) != item['image_sha256']:
            raise ValueError('image bytes differ: ' + item['image_file'])
        rows.append(dict(id=item['id'], dataset='PR-Bench', split='test', group=item['image_group'],
                         image=str(path), expression=item['expression'], bbox_xyxy=item['bbox_xyxy'],
                         width=item['width'], height=item['height'], category=item['category']))
    return rows


def main():
    parser = argparse.ArgumentParser(description='Write the evaluation list as JSON lines.')
    parser.add_argument('--coco-images', required=True, help='COCO train2014 image directory')
    parser.add_argument('--prbench-images', required=True, help='PR-Bench images directory')
    parser.add_argument('--out', default='samples.jsonl')
    args = parser.parse_args()
    rows = refcoco_samples(args.coco_images) + prbench_samples(args.prbench_images)
    with open(args.out, 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(dict(Counter(r['dataset'] for r in rows)))


if __name__ == '__main__':
    main()
