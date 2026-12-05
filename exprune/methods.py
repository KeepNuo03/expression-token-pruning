"""The proposed method and its three controlled variants, as engine hooks.

Schedule on the 28-block Qwen2.5-VL-7B decoder (zero-based block indices):
  block 7 input  : early score b = attention of the last prompt token to all N visual tokens
  block 8 entry  : keep the candidate pool P (stage 1, see selection.candidate_pool)
  block 15 input : late score s = mean attention of the expression tokens to the tokens in P
  block 16 entry : keep the final K = max(1, round(r N)) tokens (stage 2)
Blocks 0-7 therefore see N visual tokens, blocks 8-15 see |P|, blocks 16-27 see K.

Ablations (same pool, same late hidden states, same K):
  query='last' : the late score uses the last prompt token instead of the expression tokens
  late='topk'  : stage 2 keeps the K highest late scores instead of greedy coverage
  lock='early' : the final set is chosen at block 7 from expression attention over P;
                 P still stays active until block 16, where the locked set is kept
"""
from . import scoring
from .engine import Method
from .selection import POOL_RATIO, candidate_pool, coverage_select, topk_select

SCORE_BLOCKS = (7, 15)
PRUNE_BLOCKS = (8, 16)


def final_count(n, ratio):
    return max(1, round(ratio * n))


def stage_one_pool(early, height, width):
    """Candidate pool P (sorted grid positions) from the early score tensor."""
    n = height * width
    native = early.topk(int(n * POOL_RATIO)).indices.tolist()  # torch tie order, as in FEATHER
    return candidate_pool(early.float().tolist(), height, width, native)


class ExpressionPruner(Method):
    def __init__(self, ratio, query='expression', late='coverage', lock='late'):
        variant = (query, late, lock)
        names = {('expression', 'coverage', 'late'): 'OURS',
                 ('last', 'coverage', 'late'): 'OURS_LAST_QUERY',
                 ('expression', 'topk', 'late'): 'OURS_TOPK',
                 ('expression', 'coverage', 'early'): 'OURS_EARLY_LOCK'}
        if variant not in names:
            raise ValueError('unknown variant')
        self.ratio, self.query, self.late, self.lock = ratio, query, late, lock
        self.name = names[variant]

    def start(self, state):
        if not state.expression:
            raise ValueError('expression positions are required')
        self.keep = final_count(state.height * state.width, self.ratio)
        self.early = self.late_scores = self.locked = None
        self.early_hidden = None

    def before_block(self, index, layer, state):
        if index == 8:
            pool = stage_one_pool(self.early, state.height, state.width)
            if self.lock == 'early':
                self.locked = self._lock_early(pool, state)
            state.keep_visual(pool, index)  # all N tokens are present, so local index == grid position
        elif index == 16:
            positions = state.grid_positions.tolist()
            values = self.late_scores.float().tolist()
            if self.lock == 'early':
                chosen = [j for j, p in enumerate(positions) if p in self.locked]
            elif self.late == 'topk':
                chosen = topk_select(values, positions, self.keep)
            else:
                chosen = coverage_select(values, positions, self.keep, state.width)
            state.keep_visual(chosen, index)
        if index == 7:
            self.early = scoring.last_token_scores(layer, state.hidden, state.visual, state.last_prompt_index)
            if self.lock == 'early':
                self.early_layer, self.early_hidden = layer, state.hidden
        elif index == 15:
            if self.query == 'last':
                self.late_scores = scoring.last_token_scores(layer, state.hidden, state.visual,
                                                             state.last_prompt_index)
            else:
                expression = state.current_index(state.expression)
                self.late_scores = scoring.expression_scores(layer, state.hidden, state.visual, expression)

    def _lock_early(self, pool, state):
        visual = state.visual  # still all N tokens, in grid order
        keys = visual[pool]
        expression = state.current_index(state.expression)
        scores = scoring.expression_scores(self.early_layer, self.early_hidden, keys, expression)
        chosen = coverage_select(scores.float().tolist(), pool, self.keep, state.width)
        self.early_hidden = None
        return {pool[j] for j in chosen}
