"""Randomly initialized miniature Qwen2.5-VL / Qwen2-VL models with the 7B block count (28)."""
import torch


def _text(hidden):
    section = [2, 3, 3] if hidden == 64 else [hidden // 32, 3 * hidden // 64, 3 * hidden // 64]
    return dict(vocab_size=96, hidden_size=hidden, intermediate_size=96, num_hidden_layers=28,
                num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4,
                rope_parameters={'rope_type': 'default', 'rope_theta': 1000000.0, 'mrope_section': section},
                pad_token_id=0, bos_token_id=1, eos_token_id=2, initializer_range=0.3)


def tiny(height=12, width=14, seed=71, text=(5, 6, 7, 8, 9, 10, 11, 12), vision_depth=4, hidden=64,
         family='qwen2.5'):
    tokens = dict(image_token_id=90, video_token_id=91, vision_start_token_id=92, vision_end_token_id=93,
                  attn_implementation='sdpa')
    if family == 'qwen2.5':
        from transformers import Qwen2_5_VLConfig as Config, Qwen2_5_VLForConditionalGeneration as Model
        vision = dict(depth=vision_depth, hidden_size=16, intermediate_size=24, num_heads=2,
                      out_hidden_size=hidden, patch_size=2, temporal_patch_size=1, spatial_merge_size=2,
                      window_size=8,
                      fullatt_block_indexes=[1, 3] if vision_depth == 4 else [7, 15, 23, 31])
    elif family == 'qwen2':
        from transformers import Qwen2VLConfig as Config, Qwen2VLForConditionalGeneration as Model
        vision = dict(depth=vision_depth, embed_dim=16, hidden_size=hidden, mlp_ratio=1.5, num_heads=2,
                      patch_size=2, temporal_patch_size=1, spatial_merge_size=2)
    else:
        raise ValueError(family)
    config = Config(text_config=_text(hidden), vision_config=vision, **tokens)
    torch.manual_seed(seed)
    model = Model(config).eval()
    model.generation_config.eos_token_id = 2
    model.generation_config.pad_token_id = 0
    model.generation_config.repetition_penalty = 1.05 if family == 'qwen2.5' else 1.0
    ids = torch.tensor([[1, 4, 92] + [90] * (height * width) + [93, *text]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                  mm_token_type_ids=(ids == 90).int(),
                  image_grid_thw=torch.tensor([[1, 2 * height, 2 * width]]),
                  pixel_values=torch.randn(4 * height * width, 3 * 2 * 2))
    expression = list(range(3 + height * width + 2, 3 + height * width + 5))
    return model, inputs, expression
