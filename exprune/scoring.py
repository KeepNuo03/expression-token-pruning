"""Auxiliary attention scores computed from a decoder block's input hidden states.

Both scores use pre-RoPE queries and keys projected from the block's input
normalization. The model's own attention (with mRoPE and causal masking) is not
changed. Grouped key heads are repeated to match the query heads.
"""
import math

import torch


def _project(layer, hidden):
    attn = layer.self_attn
    normed = layer.input_layernorm(hidden)
    batch, length, _ = normed.shape
    q = attn.q_proj(normed).view(batch, length, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(normed).view(batch, length, -1, attn.head_dim).transpose(1, 2)
    groups = q.shape[1] // k.shape[1]
    if groups * k.shape[1] != q.shape[1]:
        raise ValueError('query heads must be a multiple of key heads')
    k = k[:, :, None].expand(batch, k.shape[1], groups, length, attn.head_dim)
    k = k.reshape(batch, q.shape[1], length, attn.head_dim)
    return q, k, attn.head_dim


@torch.no_grad()
def query_scores(layer, hidden, visual, queries):
    """Mean attention from `queries` to the visual keys.

    For every head h and query t, a softmax over the visual keys only is taken in
    FP32 and cast back to the query dtype; the result is averaged over heads and
    then over queries (mean of separate softmaxes, not a softmax of a mean query).

    hidden  : (1, L, D) block-input hidden states
    visual  : 1-D LongTensor of visual-token sequence indices
    queries : list of query sequence indices
    returns : 1-D tensor, one score per visual token, in `visual` order
    """
    if hidden.shape[0] != 1:
        raise ValueError('batch size one only')
    q, k, head_dim = _project(layer, hidden)
    logits = (q[:, :, queries] @ k[:, :, visual].transpose(2, 3)) / math.sqrt(head_dim)
    probabilities = logits.softmax(-1, dtype=torch.float32).to(q.dtype)
    return probabilities.mean(1)[0].mean(0)


def last_token_scores(layer, hidden, visual, query_index):
    """Early score: a single query, the last prompt token (FEATHER-style)."""
    return query_scores(layer, hidden, visual, [int(query_index)])


def expression_scores(layer, hidden, visual, expression):
    """Late score: queries are the referring-expression tokens."""
    if not expression or len(set(expression)) != len(expression):
        raise ValueError('empty or duplicated expression positions')
    if int(visual.max()) >= min(expression):
        raise ValueError('every expression token must follow the image')
    return query_scores(layer, hidden, visual, list(expression))
