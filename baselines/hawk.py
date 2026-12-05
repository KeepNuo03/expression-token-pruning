"""HAWK (head-importance-aware visual token pruning) at a matched budget.

Follows the released Qwen2.5-VL inference path: before the first decoder block,
pre-RoPE block-0 queries of the instruction tokens (after the image, up to the
final <|im_end|>) attend to the visual keys; scores are averaged over the
instruction tokens, L2-normalized per head in FP32 and combined with the static
per-head importance weights. The top K = round(r N) visual tokens are kept
before any decoder block runs, with their original mRoPE positions.
"""
import math

import torch
import torch.nn.functional as F

from exprune.engine import Method
from exprune.methods import final_count

# Static Qwen2.5-VL-7B head importance published with HAWK (normalized to sum to one).
_RAW = (0.0875, 0.3000, 0.0480, 0.0321, 0.0104, 0.0102, 0.0336, 0.0460, 0.0540, 0.0472,
        0.0234, 0.0537, 0.0109, 0.0573, 0.0276, 0.0403, 0.0429, 0.0352, 0.0162, 0.0519,
        0.0553, 0.0266, 0.0222, 0.0480, 0.0337, 0.0250, 0.0000, 0.0224)
QWEN25_VL_7B_HEAD_WEIGHTS = tuple(w / sum(_RAW) for w in _RAW)
IM_END = 151645


def hawk_scores(layer, hidden, queries, visual, head_weights):
    attn = layer.self_attn
    normed = layer.input_layernorm(hidden)
    _, length, _ = normed.shape
    q = attn.q_proj(normed).view(1, length, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(normed).view(1, length, -1, attn.head_dim).transpose(1, 2)
    groups = q.shape[1] // k.shape[1]
    k = k[:, :, None].expand(1, k.shape[1], groups, length, attn.head_dim).reshape(1, q.shape[1], length, attn.head_dim)
    scores = torch.matmul(q.index_select(2, queries), k.index_select(2, visual).transpose(2, 3))
    scores = (scores / math.sqrt(attn.head_dim)).mean(dim=2)
    scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    scores = F.normalize(scores.float(), p=2, dim=-1)
    weights = torch.as_tensor(head_weights, device=hidden.device).to(torch.float32).view(1, -1, 1)
    return (scores * weights).sum(dim=1).squeeze(0)


class Hawk(Method):
    name = 'HAWK'

    def __init__(self, ratio, head_weights=QWEN25_VL_7B_HEAD_WEIGHTS, im_end_token_id=IM_END):
        self.ratio, self.head_weights, self.im_end = ratio, head_weights, im_end_token_id

    def start(self, state):
        """Instruction tokens: after the last vision-end token, before the final <|im_end|>."""
        row = state.input_ids[0]
        start = int(torch.where(row == state.vision_end_token_id)[0][-1]) + 1
        positions = torch.arange(row.numel(), device=row.device)
        later = torch.where((row == self.im_end) & (positions > start))[0]
        end = int(later[-1]) if later.numel() else row.numel()
        self.queries = torch.arange(start, end, device=row.device)

    def before_block(self, index, layer, state):
        if index != 0:
            return
        visual = state.visual
        scores = hawk_scores(layer, state.hidden, self.queries, visual, self.head_weights)
        chosen = scores.topk(final_count(state.height * state.width, self.ratio), sorted=False).indices
        state.keep_visual(chosen, index)
