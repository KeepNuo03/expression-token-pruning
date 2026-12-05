"""Grounding prompt and the sequence positions of the referring expression.

The expression tokens are found from the prompt text alone (never from the
answer). Character offsets of a fast tokenizer select every token that overlaps
the expression span; a token that also covers a letter or digit outside the span
is rejected. The chat template is tokenized with a single image placeholder, so
the positions are shifted by suffix alignment onto the expanded model input,
where the placeholder has become one token per merged visual patch.
"""
PREFIX = 'Please output the bounding box coordinates of: '
SUFFIX = '. Output ONLY the coordinates as [x1, y1, x2, y2], nothing else.'


def grounding_prompt(expression):
    return PREFIX + expression + SUFFIX


def messages(image, expression):
    return [{'role': 'user', 'content': [
        {'type': 'image', 'image': image},
        {'type': 'text', 'text': grounding_prompt(expression)}]}]


def expression_positions(tokenizer, rendered, expression, input_ids):
    """Positions of the expression tokens in the expanded `input_ids`.

    tokenizer : a fast tokenizer (offset mapping support is required)
    rendered  : chat-template text with one image placeholder token
    expression: the referring expression exactly as placed in the prompt
    input_ids : 1-D sequence of the expanded model input
    """
    prompt = grounding_prompt(expression)
    if rendered.count(prompt) != 1:
        raise ValueError('prompt must occur exactly once in the rendered text')
    start = rendered.index(prompt) + len(PREFIX)
    end = start + len(expression)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    short, offsets = list(encoded['input_ids']), [tuple(o) for o in encoded['offset_mapping']]
    picked = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not picked:
        raise ValueError('expression has no tokens')
    for i in picked:
        a, b = offsets[i]
        spill = rendered[a:max(a, start)] + rendered[min(b, end):b]
        if any(c.isalnum() for c in spill):
            raise ValueError('a token joins the expression with instruction text')
    full = [int(x) for x in input_ids]
    shift = len(full) - len(short)
    if shift < 0 or full[shift + picked[0]:] != short[picked[0]:]:
        raise ValueError('prompt suffix does not align with the model input')
    return [i + shift for i in picked]
