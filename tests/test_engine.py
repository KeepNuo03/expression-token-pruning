"""The unpruned block-by-block engine reproduces transformers' own greedy generation."""
import unittest

import torch

from exprune.engine import generate
from tests.tiny import tiny


class EngineTest(unittest.TestCase):
    def test_unpruned_matches_hf_generate(self):
        for family in ('qwen2.5', 'qwen2'):
            for seed, h, w in [(71, 12, 14), (72, 9, 16)]:
                model, inputs, expression = tiny(h, w, seed, family=family)
                with self.subTest(family=family, grid=(h, w)):
                    ours = generate(model, inputs, expression=expression)
                    hf = model.generate(**inputs, max_new_tokens=32, do_sample=False, eos_token_id=2, pad_token_id=0,
                                        repetition_penalty=model.generation_config.repetition_penalty)
                    self.assertEqual(ours['tokens'], hf[0, inputs['input_ids'].shape[1]:].tolist())
                    self.assertEqual(ours['visual_per_block'], [h * w] * 28)


if __name__ == '__main__':
    unittest.main()
