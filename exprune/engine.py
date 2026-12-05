"""Batch-one Qwen2.5-VL / Qwen2-VL generation with in-decoder visual token pruning.

The engine runs the decoder blocks one by one. Before each block it calls the
pruning method's `before_block` hook, which may read the block-input hidden
states and remove visual tokens. Removal is physical: hidden states and rotary
embeddings are index-selected, so later blocks attend over a shorter sequence.

Kept tokens retain their original mRoPE positions. Every block keeps its own key
and value cache (blocks after a removal store fewer entries), and decoding feeds
each new token through all blocks against that block's cache. New tokens take the
positions they would have had without pruning. Greedy decoding applies the
model's repetition penalty from its generation config and stops at EOS or after
`max_new_tokens` tokens.
"""
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache


@dataclass
class PrefillState:
    """Mutable per-request state visible to the pruning hook during prefill."""
    hidden: torch.Tensor          # (1, L_current, D)
    rotary: tuple                 # (cos, sin), each (3, 1, L_current, d)
    sequence: torch.Tensor        # original sequence index of each current token
    is_visual: torch.Tensor       # bool, current tokens that are visual
    grid_positions: torch.Tensor  # original row-major grid index of each current visual token
    height: int
    width: int
    expression: tuple = ()        # original sequence indices of the expression tokens
    input_ids: torch.Tensor = None
    vision_end_token_id: int = None
    cache: object = None          # per-block key/value cache (read-only for methods)
    log: list = field(default_factory=list)

    @property
    def visual(self):
        """Current sequence indices of the visual tokens."""
        return self.is_visual.nonzero().flatten()

    @property
    def last_prompt_index(self):
        return self.hidden.shape[1] - 1

    def current_index(self, original_positions):
        lookup = {int(p): i for i, p in enumerate(self.sequence.tolist())}
        return [lookup[int(p)] for p in original_positions]

    def keep_visual(self, local, block):
        """Keep the visual tokens with these local indices (0 .. V-1); keep all text."""
        local = torch.as_tensor(local, dtype=torch.long, device=self.hidden.device).unique(sorted=True)
        visual = self.visual
        text = (~self.is_visual).nonzero().flatten()
        kept = torch.cat((visual[local], text)).sort().values
        self.hidden = self.hidden.index_select(1, kept)
        self.rotary = tuple(x.index_select(2, kept) for x in self.rotary)
        self.sequence = self.sequence.index_select(0, kept)
        self.is_visual = self.is_visual.index_select(0, kept)
        self.grid_positions = self.grid_positions.index_select(0, local)
        self.log.append(dict(block=block, visual_kept=int(local.numel()),
                             grid_positions=self.grid_positions.tolist()))


class Method:
    """Pruning method interface. The default keeps every token."""
    name = 'FULL'

    def start(self, state):
        pass

    def before_block(self, index, layer, state):
        pass

    def run_block(self, index, layer, state, cache):
        """Optionally replace one prefill block; return True when handled."""
        return False


def _parts(model):
    inner = model.model
    return inner, inner.language_model


@torch.no_grad()
def embed(model, inputs):
    """Token embeddings with the image features scattered into the placeholders."""
    inner, language = _parts(model)
    ids = inputs['input_ids']
    embeds = language.embed_tokens(ids)
    features = inner.get_image_features(inputs['pixel_values'], inputs['image_grid_thw'])
    features = getattr(features, 'pooler_output', features)
    if isinstance(features, (list, tuple)):
        features = torch.cat(features, dim=0)
    features = features.to(embeds.device, embeds.dtype)
    mask = (ids == model.config.image_token_id)[..., None].expand_as(embeds)
    return embeds.masked_scatter(mask, features)


@torch.no_grad()
def rope_positions(model, inputs):
    inner, _ = _parts(model)
    kwargs = dict(image_grid_thw=inputs['image_grid_thw'], attention_mask=inputs.get('attention_mask'))
    if 'mm_token_type_ids' in inputs:
        kwargs['mm_token_type_ids'] = inputs['mm_token_type_ids']
    return inner.get_rope_index(inputs['input_ids'], **kwargs)


def run_layer(layer, hidden, rotary, cache):
    # No mask: SDPA applies causal masking for a multi-token prefill and full
    # visibility for a single decoding token over that block's own cache.
    out = layer(hidden, attention_mask=None, position_ids=None, past_key_values=cache,
                use_cache=True, position_embeddings=rotary)
    return out[0] if isinstance(out, tuple) else out


def _next_token(model, language, hidden, history, penalty):
    raw = model.lm_head(language.norm(hidden[:, -1:]))[:, -1].float()
    logits = raw
    if penalty is not None and penalty != 1.0:
        seen = torch.tensor([history], device=logits.device)
        score = logits.gather(1, seen)
        score = torch.where(score < 0, score * penalty, score / penalty)
        logits = logits.scatter(1, seen, score)
    return int(logits.argmax(-1)), raw


@torch.no_grad()
def generate(model, inputs, method=None, expression=(), max_new_tokens=32, return_logits=False,
             on_token=None):
    """Greedy generation for one image and one prompt.

    inputs     : processor output for a single image (batch size one, no padding)
    method     : a `Method`; None runs the unpruned model
    expression : original sequence positions of the referring expression
    on_token   : optional callable, called with each generated token id (a Python int)
    returns    : dict(tokens, natural_end, visual_per_block, log, cache_lengths[, logits])
    """
    if model.config._attn_implementation != 'sdpa':
        raise ValueError('load the model with attn_implementation="sdpa"')
    method = method or Method()
    _, language = _parts(model)
    ids = inputs['input_ids']
    if ids.shape[0] != 1:
        raise ValueError('batch size one only')
    grid = inputs['image_grid_thw']
    if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
        raise ValueError('exactly one still image is supported')
    merge = model.config.vision_config.spatial_merge_size
    height, width = int(grid[0, 1]) // merge, int(grid[0, 2]) // merge
    is_visual = ids[0] == model.config.image_token_id
    if int(is_visual.sum()) != height * width:
        raise ValueError('visual placeholder count differs from the image grid')

    position_ids, rope_deltas = rope_positions(model, inputs)
    hidden = embed(model, inputs)
    length = ids.shape[1]
    state = PrefillState(
        hidden=hidden, rotary=language.rotary_emb(hidden, position_ids),
        sequence=torch.arange(length, device=ids.device), is_visual=is_visual.clone(),
        grid_positions=torch.arange(height * width, device=ids.device),
        height=height, width=width, expression=tuple(int(p) for p in expression),
        input_ids=ids, vision_end_token_id=model.config.vision_end_token_id,
        cache=DynamicCache(config=language.config))
    cache = state.cache
    method.start(state)
    visual_per_block = []
    for index, layer in enumerate(language.layers):
        method.before_block(index, layer, state)
        visual_per_block.append(int(state.is_visual.sum()))
        if not method.run_block(index, layer, state, cache):
            state.hidden = run_layer(layer, state.hidden, state.rotary, cache)

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    penalty = model.generation_config.repetition_penalty
    history = ids[0].tolist()
    token, logits = _next_token(model, language, state.hidden, history, penalty)
    if on_token is not None:
        on_token(token)
    tokens, all_logits = [token], [logits]
    while token not in eos and len(tokens) < max_new_tokens:
        history.append(token)
        step = torch.tensor([[token]], device=ids.device)
        hidden = language.embed_tokens(step)
        position = (length + len(tokens) - 1) + rope_deltas.to(ids.device)
        position = position.view(1, 1, 1).expand(3, 1, 1)
        rotary = language.rotary_emb(hidden, position)
        for layer in language.layers:
            hidden = run_layer(layer, hidden, rotary, cache)
        token, logits = _next_token(model, language, hidden, history, penalty)
        if on_token is not None:
            on_token(token)
        tokens.append(token)
        all_logits.append(logits)
    result = dict(tokens=tokens, natural_end=tokens[-1] in eos,
                  visual_per_block=visual_per_block, log=state.log,
                  cache_lengths=[layer.keys.shape[-2] for layer in cache.layers])
    if return_logits:
        result['logits'] = all_logits
    return result
