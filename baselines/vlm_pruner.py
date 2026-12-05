"""VLM-Pruner at a matched budget on Qwen2.5-VL (port of the released Qwen2-VL selector).

Before decoder block 2:
  1. pivots: the visual key (block-1 cache, after RoPE) with the largest L1 norm,
     then farthest-point additions, up to min(4, K) pivots;
  2. further tokens are added in rounds by low redundancy: cosine similarity of
     block-2 input states (256 highest-variance channels), scaled up by
     1 + 0.5 * (distance to the nearest selected token / grid diagonal); a candidate
     joins when its similarity to the selected set is below a threshold that rises
     by 0.1 per round (start 0.8), in batches of 16, until K tokens are selected;
  3. each discarded token is assigned to its most similar kept token, and kept
     tokens are updated to 0.3 * own state + 0.7 * similarity-weighted average.
Budget adaptation: the selector stops at exactly K = round(r N); if the rounds
stop early, the remaining slots go to the least redundant candidates.
"""
import math

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv

from exprune.engine import Method
from exprune.methods import final_count

LAYER = 2


def unique_pivots(keys, count):
    values = keys.float()
    pivots = torch.empty(count, dtype=torch.long, device=keys.device)
    pivots[0] = torch.linalg.vector_norm(values, ord=1, dim=-1).argmax()
    for i in range(1, count):
        nearest = torch.cdist(values, values[pivots[:i]]).min(dim=1).values
        nearest[pivots[:i]] = -1
        pivots[i] = nearest.argmax()
    return pivots


def spatial_positions(indices, width):
    return torch.stack([indices % width, indices // width], dim=-1).float()


def select_and_merge(hidden, keys, start, length, height, width, retain,
                     threshold=0.8, batch_size=16, channels=256):
    """Return (sorted kept sequence indices, hidden with kept tokens updated in place)."""
    device = hidden.device
    norm_factor = 1.0 / math.sqrt(height ** 2 + width ** 2)

    def similarity(sim, distance):
        return sim * (1.0 + 0.5 * torch.amin(distance, dim=1, keepdim=True) * norm_factor)

    flat = keys.permute(0, 2, 1, 3).reshape(keys.shape[0], keys.shape[2], -1)
    image_keys = flat[0][start:start + length, :].detach()
    selected = unique_pivots(image_keys, min(4, retain, length)).tolist()

    tokens = hidden[0, torch.arange(length, device=device) + start, :]
    screen = tokens[:, torch.topk(tokens.var(dim=0), k=channels).indices]
    sim_all = torch.cat([torch.nn.functional.cosine_similarity(
        screen[s:s + 16].unsqueeze(1), screen.unsqueeze(0), dim=-1) for s in range(0, length, 16)], dim=0)
    if not torch.isfinite(sim_all).all():
        raise ValueError('nonfinite visual similarities')
    grid = spatial_positions(torch.arange(length, device=device), width)
    spatial_all = torch.cdist(grid, grid)

    threshold -= 0.1
    previous = 0
    while len(selected) < retain:
        if previous == len(selected):
            break
        previous = len(selected)
        threshold += 0.1
        mask = torch.ones(length, dtype=torch.bool, device=device)
        mask[torch.tensor(selected, device=device)] = False
        candidates = torch.arange(length, device=device)[mask]
        if len(candidates) == 0:
            break
        chosen = torch.tensor(selected, device=device)
        scores = 1.0 - similarity(sim_all[candidates][:, chosen], spatial_all[candidates][:, chosen]).max(dim=1).values
        ordered = candidates[torch.argsort(scores, descending=True)]
        for i in range(0, len(ordered), batch_size):
            if i == batch_size and previous == len(selected):
                break
            batch = ordered[i:i + batch_size]
            chosen = torch.tensor(selected, device=device)
            max_sims, _ = similarity(sim_all[batch][:, chosen], spatial_all[batch][:, chosen]).max(dim=1)
            valid = batch[max_sims < threshold]
            if len(selected) + len(valid) > retain:
                valid = batch[torch.topk(1.0 - max_sims, retain - len(selected)).indices]
            if len(valid) > 0:
                selected.extend(valid.tolist())
                if len(selected) >= retain:
                    break

    if len(selected) < retain:  # budget adaptation: fill with the least redundant candidates
        candidates = torch.arange(length, device=device)
        chosen = torch.tensor(selected, device=device)
        candidates = candidates[~torch.isin(candidates, chosen)]
        scores = 1.0 - similarity(sim_all[candidates][:, chosen], spatial_all[candidates][:, chosen]).max(dim=1).values
        selected.extend(candidates[torch.argsort(scores, descending=True, stable=True)[:retain - len(selected)]].tolist())

    everything = torch.arange(length, device=device)
    discarded = everything[~torch.isin(everything, torch.tensor(list(set(selected)), device=device))]
    if len(discarded) > 0:
        chosen = torch.tensor(selected, device=device)
        vectors = hidden[0, start + discarded, :]
        sims = sim_all[discarded][:, chosen]
        _, nearest = sims.max(dim=1)
        one_hot = torch.zeros_like(sims)
        one_hot.scatter_(1, nearest.unsqueeze(1), 1)
        weights = sims * one_hot
        weights = weights / weights.sum(dim=0, keepdim=True).clamp(min=1e-8)
        aggregated = torch.mm(weights.T, vectors)
        update = weights.sum(dim=0) > 0
        rows = start + chosen[update]
        hidden[0, rows] = 0.3 * hidden[0, rows] + 0.7 * aggregated[update]
    return torch.tensor([start + i for i in sorted(selected)], device=device), hidden


class VLMPruner(Method):
    name = 'VLM_PRUNER'

    def __init__(self, ratio, layer=LAYER):
        self.ratio, self.layer = ratio, layer

    def before_block(self, index, layer, state):
        if index != self.layer:
            return
        visual = state.visual
        previous = state.cache.layers[index - 1]
        groups = layer.self_attn.num_key_value_groups
        keys = repeat_kv(previous.keys, groups)
        keep = final_count(state.height * state.width, self.ratio)
        kept, state.hidden = select_and_merge(state.hidden, keys, int(visual[0]), len(visual),
                                              state.height, state.width, keep)
        state.keep_visual(torch.searchsorted(visual, kept), index)
