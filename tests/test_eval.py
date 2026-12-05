"""Scoring rules, bootstrap, and one complete request on a tiny model (CPU)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from eval import run, summarize
from eval.metrics import cluster_bootstrap, score
from tests.tiny import tiny

SAMPLE = dict(id='s1', dataset='RefCOCO', split='testA', group='coco_1', image='x.jpg', expression='red cup',
              bbox_xyxy=[10.0, 16.0, 70.0, 64.0], width=100, height=80)


class MetricTest(unittest.TestCase):
    def test_pixel_boxes(self):
        self.assertEqual(score('[10, 16, 70, 64]', True, SAMPLE)['iou'], 1.0)
        self.assertEqual(score('[10, 16, 70, 64]', False, SAMPLE)['kind'], 'invalid')
        self.assertEqual(score('no box', True, SAMPLE)['correct'], 0)
        self.assertEqual(score('[40, 16, 100, 64]', True, SAMPLE)['iou'], round(30 / 90, 4))

    def test_fraction_boxes(self):
        self.assertEqual(score('[0.1, 0.2, 0.7, 0.8]', True, SAMPLE)['kind'], 'fraction')
        self.assertEqual(score('[0.1, 0.2, 0.7, 0.8]', True, SAMPLE)['correct'], 1)
        self.assertEqual(score('[0.1,0.2,0.7,0.8]', True, SAMPLE, 'qwen2')['correct'], 1)
        self.assertEqual(score('[100,200,700,800]', True, SAMPLE, 'qwen2')['kind'], 'unresolved_units')
        self.assertEqual(score('[0.1,0.2,0.7,0.8]', False, SAMPLE, 'qwen2')['correct'], 0)

    def test_bootstrap_is_deterministic_and_clustered(self):
        values, groups = [1, 0, 1, 1, 0, 0], ['a', 'a', 'b', 'c', 'c', 'd']
        a, b = cluster_bootstrap(values, groups), cluster_bootstrap(values, groups)
        self.assertEqual(a, b)
        self.assertEqual(a['images'], 4)
        self.assertLessEqual(a['low'], a['point'])
        self.assertLessEqual(a['point'], a['high'])


class RequestTest(unittest.TestCase):
    def test_request_and_summary(self):
        model, inputs, expression = tiny(6, 7, 71)
        processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **k: '[10, 16, 70, 64]'))
        cuda = {name: patch.object(torch.cuda, name) for name in ('synchronize', 'reset_peak_memory_stats')}
        with patch.object(run, 'prepare', return_value=(inputs, expression)), \
                patch.object(torch.cuda, 'max_memory_allocated', return_value=0), cuda['synchronize'], \
                cuda['reset_peak_memory_stats']:
            rows = [run.request(model, processor, None, SAMPLE, method, ratio, 'qwen2.5')
                    for method, ratio in [('full', 1.0), ('ours', 0.2), ('feather', 0.2)]]
        self.assertEqual([r['visual_per_block'][-1] for r in rows], [42, 8, 8])
        self.assertTrue(all(0 < r['ttft_sec'] <= r['request_sec'] for r in rows))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with patch('sys.argv', ['summarize', str(path), '--out', folder]):
                summarize.main()
            self.assertTrue((Path(folder) / 'quality.csv').exists())
            self.assertIn('feather', (Path(folder) / 'paired.csv').read_text())


if __name__ == '__main__':
    unittest.main()
