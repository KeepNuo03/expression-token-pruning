"""FEATHER (Endo et al., 2025) adapted to a matched final budget on Qwen2.5-VL.

Both stages score visual tokens by the pre-RoPE attention of the last prompt
token (exprune.scoring.last_token_scores) at block inputs 7 and 15.
  block 8 : keep top floor(rho N) tokens, plus the stride-3 grid, rho = r^(1/3)
  block 16: keep top round(r N) of the remaining tokens (no grid protection)
Ties follow torch.topk, as in the official implementation.
"""
import torch

from exprune import scoring
from exprune.engine import Method
from exprune.selection import STRIDE


class Feather(Method):
    name = 'FEATHER'

    def __init__(self, ratio):
        self.ratio = ratio
        self.first_ratio = ratio ** (1 / 3)

    def start(self, state):
        self.n = state.height * state.width
        self.scores = None

    def before_block(self, index, layer, state):
        if index == 8:
            chosen = self.scores.topk(int(self.n * self.first_ratio)).indices
            grid = torch.arange(self.n, device=chosen.device).reshape(state.height, state.width)
            chosen = torch.cat((chosen, grid[::STRIDE, ::STRIDE].flatten()))
            state.keep_visual(chosen, index)
        elif index == 16:
            state.keep_visual(self.scores.topk(int(round(self.n * self.ratio))).indices, index)
        if index in (7, 15):
            self.scores = scoring.last_token_scores(layer, state.hidden, state.visual, state.last_prompt_index)
