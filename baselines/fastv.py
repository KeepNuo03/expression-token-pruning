"""FastV (Chen et al., 2024) at a matched final budget on Qwen2.5-VL.

At block 2 the attention of the last prompt token (after RoPE, softmax over the
whole sequence, mean over heads) ranks the visual tokens; the top K = round(r N)
are kept. Block 2 itself already attends only to the kept keys: every query of the
full sequence sees the kept tokens that precede it in the original order, and
block 2 caches only the kept keys and values. From block 3 on the removed tokens
are absent, and the caches of blocks 0 and 1 are trimmed to the same kept tokens,
so the removed tokens are invisible to every block during decoding.
"""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv

from exprune.engine import Method
from exprune.methods import final_count

LAYER = 2


class FastV(Method):
    name = 'FASTV'

    def __init__(self, ratio, layer=LAYER):
        self.ratio, self.layer = ratio, layer

    def run_block(self, index, layer, state, cache):
        if index != self.layer:
            return False
        attn = layer.self_attn
        hidden = state.hidden
        normed = layer.input_layernorm(hidden)
        batch, length, _ = normed.shape
        shape = (batch, length, -1, attn.head_dim)
        q = attn.q_proj(normed).view(shape).transpose(1, 2)
        k = attn.k_proj(normed).view(shape).transpose(1, 2)
        v = attn.v_proj(normed).view(shape).transpose(1, 2)
        cos, sin = state.rotary
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, attn.config.rope_parameters['mrope_section'])

        visual = state.visual
        keys = repeat_kv(k, attn.num_key_value_groups)
        logits = torch.matmul(q[:, :, -1:].float(), keys.float().transpose(-2, -1)) * attn.scaling
        importance = logits.softmax(-1).mean(dim=(0, 1, 2)).index_select(0, visual)
        chosen = importance.topk(final_count(state.height * state.width, self.ratio), sorted=False).indices

        keep = torch.ones(length, dtype=torch.bool, device=hidden.device)
        keep[visual] = False
        keep[visual[chosen]] = True
        kept = keep.nonzero().flatten()
        k, v = cache.update(k.index_select(2, kept), v.index_select(2, kept), attn.layer_idx)
        for earlier in cache.layers[:index]:
            earlier.keys = earlier.keys.index_select(2, kept)
            earlier.values = earlier.values.index_select(2, kept)
        mask = (torch.arange(length, device=hidden.device)[:, None] >= kept[None, :])[None, None]
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, None)
        out, _ = interface(attn, q, k, v, mask, dropout=0.0, scaling=attn.scaling,
                           sliding_window=attn.sliding_window)
        hidden = hidden + attn.o_proj(out.reshape(batch, length, -1).contiguous())
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        state.hidden = hidden
        state.keep_visual(chosen, index + 1)
        return True
