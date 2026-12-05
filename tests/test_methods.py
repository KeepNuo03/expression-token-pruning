"""Every pruning method against outputs recorded from the original research code.

The original code ran on the same randomly initialized tiny models (tests/tiny.py).
Compared: generated tokens, the kept grid positions at every pruning step, and the
number of visual tokens entering each of the 28 decoder blocks. For VLM-Pruner the
original runs used a custom decoding engine whose attention numerics differ from
transformers at hidden size 320, so only its selections and counts are compared.
"""
import json
import unittest
from pathlib import Path

import torch

from baselines.fastv import FastV
from baselines.feather import Feather
from baselines.hawk import Hawk
from baselines.sparsevlm import SparseVLM
from baselines.vlm_pruner import VLMPruner
from exprune.engine import generate
from exprune.methods import ExpressionPruner
from tests.tiny import tiny

REFERENCE = json.loads((Path(__file__).parent / 'reference/tiny_outputs.json').read_text())['outputs']
BUILD = {
    'OURS': lambda r: ExpressionPruner(r),
    'OURS_LAST_QUERY': lambda r: ExpressionPruner(r, query='last'),
    'OURS_TOPK': lambda r: ExpressionPruner(r, late='topk'),
    'OURS_EARLY_LOCK': lambda r: ExpressionPruner(r, lock='early'),
    'FEATHER': lambda r: Feather(r),
    'FASTV': lambda r: FastV(r),
    'SPARSEVLM': lambda r: SparseVLM(r),
    'HAWK': lambda r: Hawk(r, head_weights=(.4, .3, .2, .1)),
    'VLM_PRUNER': lambda r: VLMPruner(r),
}


class MethodTest(unittest.TestCase):
    def test_methods_match_original(self):
        torch.set_num_threads(4)
        for setting, grids in REFERENCE.items():
            depth, hidden = (int(part.split('=')[1]) for part in setting.split(','))
            for grid, arms in grids.items():
                seed, shape = grid.split('_')
                h, w = map(int, shape.split('x'))
                model, inputs, expression = tiny(h, w, int(seed), vision_depth=depth, hidden=hidden)
                for name, expected in arms.items():
                    arm, ratio = name.split('@')
                    with self.subTest(setting=setting, grid=grid, arm=name):
                        out = generate(model, inputs, BUILD[arm](float(ratio)), expression=expression)
                        self.assertEqual(out['visual_per_block'], expected['visual'])
                        if expected['selections'] is not None:
                            self.assertEqual([e['grid_positions'] for e in out['log']], expected['selections'])
                        if arm != 'VLM_PRUNER':
                            self.assertEqual(out['tokens'], expected['tokens'])


if __name__ == '__main__':
    unittest.main()
