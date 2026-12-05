"""SparseVLM (Zhang et al., ICML 2025) v1.5 mechanism, adapted to Qwen2.5-VL.

Follows the author implementation (Gumpest/SparseVLMs, commit 734d900):
  * raters: question tokens whose input-embedding relevance to the image exceeds the mean
  * after blocks 2, 6 and 15, visual tokens are ranked by the raters' attention
    (that block's own queries/keys with mRoPE and causal masking, mean over heads
    and raters); the top tokens are kept, the best 30% of the dropped tokens are
    recycled and merged into clusters by density-peak clustering (DPC)
Qwen adaptation: a merged token takes the original position (and mRoPE angle) of
its cluster center, and the sequence stays sorted by original position. Stage
budgets follow the author's 576 -> 309 -> 204 -> 113 deletion progress, rescaled
so that the final count, clusters included, equals round(r N).
Caches of earlier blocks are not trimmed.
"""
import math

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv

from exprune.engine import Method, run_layer
from exprune.methods import final_count

STAGES = (2, 6, 15)              # contraction after these blocks
AUTHOR_TOTALS = (309, 204, 113)  # author schedule for 576 visual tokens
SEED = 7


# ---------------------------------------------------------------- integer budgets
def stage_counts(n, keep):
    """Author recurrence: dropped, recycled donors, clusters, cluster-inclusive total."""
    if keep == n:
        return dict(dropped=0, donors=0, clusters=0, total=n)
    dropped = n - keep
    donors = int(dropped * .3) + 1
    clusters = int(donors / 10) + 1
    return dict(dropped=dropped, donors=donors, clusters=clusters, total=keep + clusters)


def ordinary_keep(n, total):
    """Largest ordinary keep whose cluster-inclusive total equals `total`."""
    if total == n:
        return n, stage_counts(n, n)
    lo, hi = 0, n - 1
    while lo <= hi:  # the total is non-decreasing in the keep count
        mid = (lo + hi) // 2
        if stage_counts(n, mid)['total'] <= total:
            lo = mid + 1
        else:
            hi = mid - 1
    if hi < 0 or stage_counts(n, hi)['total'] != total:
        raise ValueError('cluster-inclusive budget is unreachable')
    return hi, stage_counts(n, hi)


def stage_budgets(n, ratio):
    final = final_count(n, ratio)
    totals = [n - round((n - final) * (576 - a) / (576 - 113)) for a in AUTHOR_TOTALS]
    incoming, result = n, []
    for block, total in zip(STAGES, totals):
        keep, counts = ordinary_keep(incoming, total)
        result.append(dict(block=block, before=incoming, keep=keep, target=total, **counts))
        incoming = total
    return result


# ---------------------------------------------------------------- author kernels
def rater_positions(hidden, is_visual):
    """Question tokens whose embedding relevance to the image is above the mean."""
    visual = is_visual.nonzero().flatten()
    first, end = int(visual[0]), int(visual[-1]) + 1
    relevance = (hidden[:, first:end] @ hidden[:, end:].transpose(1, 2)).softmax(2).mean(1)
    raters = torch.where(relevance > relevance.mean())[1] + end
    if not raters.numel():
        raise ValueError('empty rater set')
    return raters


def rater_scores(layer, hidden, rotary, raters, visual):
    """Mean causal attention (with mRoPE) from the raters to each visual token."""
    attn = layer.self_attn
    normed = layer.input_layernorm(hidden)
    shape = (1, hidden.shape[1], -1, attn.head_dim)
    q = attn.q_proj(normed).view(shape).transpose(1, 2)
    k = attn.k_proj(normed).view(shape).transpose(1, 2)
    q, k = apply_multimodal_rotary_pos_emb(q, k, *rotary, attn.config.rope_parameters['mrope_section'])
    k = repeat_kv(k, q.shape[1] // k.shape[1])
    logits = q.index_select(2, raters) @ k.transpose(2, 3) * (1 / math.sqrt(q.shape[-1]))
    keys = torch.arange(k.shape[-2], device=k.device)
    logits = logits.masked_fill(keys[None, None, None, :] > raters[None, None, :, None], -math.inf)
    return logits.softmax(-1).mean(1).index_select(-1, visual).mean(1)[0]


def cluster_and_merge(x, clusters, generator):
    """Author density-peak clustering and averaging of the recycled tokens."""
    b, n, channels = x.shape
    distance = torch.cat([(x[:, s:s + 16].unsqueeze(2) - x.unsqueeze(1)).norm(dim=-1, p=2)
                          for s in range(0, n, 16)], dim=1)
    dist_matrix = distance / channels ** .5
    nearest, _ = torch.topk(dist_matrix, k=clusters, dim=-1, largest=False)
    density = (-(nearest ** 2).mean(dim=-1)).exp()
    noise = torch.rand(density.shape, device=density.device, dtype=density.dtype, generator=generator)
    density = density + noise * 1e-6
    mask = (density[:, None, :] > density[:, :, None]).type(x.dtype)
    dist_max = dist_matrix.flatten(1).max(dim=-1)[0][:, None, None]
    parent_dist, _ = (dist_matrix * mask + dist_max * (1 - mask)).min(dim=-1)
    _, centers = torch.topk(parent_dist * density, k=clusters, dim=-1)
    center_distance = dist_matrix[torch.arange(b, device=x.device)[:, None], centers]
    assignment = center_distance.argmin(dim=1)
    batch_index = torch.arange(b, device=x.device)[:, None].expand(b, clusters)
    cluster_index = torch.arange(clusters, device=x.device)[None, :].expand(b, clusters)
    assignment[batch_index.reshape(-1), centers.reshape(-1)] = cluster_index.reshape(-1)
    token_weight = x.new_ones(b, n, 1)
    flat_index = assignment + torch.arange(b, device=x.device)[:, None] * clusters
    all_weight = token_weight.new_zeros(b * clusters, 1)
    all_weight.index_add_(0, flat_index.reshape(b * n), token_weight.reshape(b * n, 1))
    all_weight = all_weight + 1e-6
    norm_weight = token_weight / all_weight[flat_index]
    merged = x.new_zeros(b * clusters, channels)
    merged.index_add_(0, flat_index.reshape(b * n), (x * norm_weight).reshape(b * n, channels).type(x.dtype))
    return merged.reshape(b, clusters, channels), centers[0]


# ---------------------------------------------------------------- engine hook
class SparseVLM(Method):
    name = 'SPARSEVLM'

    def __init__(self, ratio, seed=SEED):
        self.ratio, self.seed = ratio, seed

    def start(self, state):
        self.budgets = stage_budgets(state.height * state.width, self.ratio)
        self.raters = set(rater_positions(state.hidden, state.is_visual).tolist())
        self.generator = torch.Generator(device=state.hidden.device).manual_seed(self.seed)
        self.first_visual = int(state.visual[0])

    def run_block(self, index, layer, state, cache):
        if index not in STAGES:
            return False
        visual = state.visual
        raters = torch.tensor([i for i, p in enumerate(state.sequence.tolist())
                               if p in self.raters and not state.is_visual[i]], device=visual.device)
        scores = rater_scores(layer, state.hidden, state.rotary, raters, visual)
        state.hidden = run_layer(layer, state.hidden, state.rotary, cache)
        self._contract(index, state, scores, self.budgets[STAGES.index(index)])
        return True

    def _contract(self, index, state, scores, budget):
        visual = state.visual
        if budget['keep'] == len(visual):
            return
        selected = torch.topk(scores, budget['keep']).indices
        keep = torch.zeros(len(visual), dtype=torch.bool, device=visual.device)
        keep[selected] = True
        dropped = (~keep).nonzero().flatten()
        donors = visual[dropped[scores[dropped].topk(budget['donors']).indices]]
        merged, centers = cluster_and_merge(state.hidden.index_select(1, donors), budget['clusters'], self.generator)
        text = (~state.is_visual).nonzero().flatten()
        rows = torch.cat((visual[selected], text, donors[centers]))
        anchors = state.sequence.index_select(0, rows).tolist()
        order = torch.tensor(sorted(range(len(anchors)), key=anchors.__getitem__), device=rows.device)
        packed = torch.cat((state.hidden.index_select(1, rows[:len(rows) - len(centers)]), merged), dim=1)
        source = rows.index_select(0, order)
        state.hidden = packed.index_select(1, order)
        state.rotary = tuple(x.index_select(2, source) for x in state.rotary)
        state.sequence = state.sequence.index_select(0, source)
        state.is_visual = state.is_visual.index_select(0, source)
        state.grid_positions = state.sequence[state.is_visual] - self.first_visual
        state.log.append(dict(block=index + 1, visual_kept=int(state.is_visual.sum()),
                              grid_positions=state.grid_positions.tolist(), clusters=int(len(centers))))
