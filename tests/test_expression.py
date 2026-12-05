"""Expression token positions against positions recorded by the original runs.

Needs the Qwen2.5-VL-7B-Instruct fast tokenizer: set QWEN25_VL_PATH to a local
checkpoint directory, or let transformers fetch the tokenizer from the Hub.
"""
import json
import os
import unittest
from pathlib import Path

from exprune.expression import expression_positions, grounding_prompt

REFERENCE = json.loads((Path(__file__).parent / 'reference/expression_cases.json').read_text())


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(os.environ.get('QWEN25_VL_PATH', 'Qwen/Qwen2.5-VL-7B-Instruct'), use_fast=True)


class ExpressionTest(unittest.TestCase):
    def test_recorded_positions(self):
        try:
            tok = tokenizer()
        except Exception as error:  # no local checkpoint and no network
            self.skipTest(f'tokenizer unavailable: {error}')
        pad = tok.convert_tokens_to_ids('<|image_pad|>')
        for case in REFERENCE['cases']:
            rendered = REFERENCE['template'].format(prompt=grounding_prompt(case['expression']))
            short = tok(rendered, add_special_tokens=False)['input_ids']
            i = short.index(pad)
            full = short[:i] + [pad] * case['visual_tokens'] + short[i + 1:]
            positions = expression_positions(tok, rendered, case['expression'], full)
            self.assertEqual(positions, case['positions'])
            self.assertEqual([full[p] for p in positions], case['token_ids'])

    def test_rejects_token_joining_instruction_text(self):
        class Fake:
            def __call__(self, text, **kwargs):  # one token spanning "of: red"
                start = text.index('of: ')
                return dict(input_ids=[1, 2, 3], offset_mapping=[(0, start), (start, start + 7), (start + 7, len(text))])
        rendered = 'x ' + grounding_prompt('red cup') + ' y'
        with self.assertRaises(ValueError):
            expression_positions(Fake(), rendered, 'red cup', [1, 2, 3])


if __name__ == '__main__':
    unittest.main()
