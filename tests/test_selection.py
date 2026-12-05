"""Selection core against outputs recorded from the original research code."""
import json
import random
import unittest
from pathlib import Path

from exprune.selection import POOL_RATIO, candidate_pool, coverage_select

CASES = json.loads((Path(__file__).parent / 'reference/selection_cases.json').read_text())['cases']


class SelectionTest(unittest.TestCase):
    def test_pool_and_coverage_match_original(self):
        for case in CASES:
            h, w = case['height'], case['width']
            rng = random.Random(case['seed'])
            scores = [rng.random() for _ in range(h * w)]
            native = sorted(range(h * w), key=lambda p: -scores[p])[:int(h * w * POOL_RATIO)]
            pool = candidate_pool(scores, h, w, native)
            self.assertEqual(pool, case['pool'])
            late = [rng.random() for _ in pool]
            for ratio, expected in case['coverage'].items():
                keep = max(1, round(float(ratio) * (h * w)))
                self.assertEqual(coverage_select(late, pool, keep, w), expected)


if __name__ == '__main__':
    unittest.main()
