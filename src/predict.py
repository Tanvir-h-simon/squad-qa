import torch

from src.postprocess import get_candidates

def answer_question(question, context, model, tokenizer, max_length=384, stride=128):
    """Return (answer_text, score). Works for paragraphs of any length."""
    inputs = tokenizer(
        question.strip(),
        context,
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    # Keep only context offsets, like in preprocess_validation
    all_offsets = []
    for window, offsets in enumerate(inputs.pop("offset_mapping").tolist()):
        sequence_ids = inputs.sequence_ids(window)
        context_offsets = []
        for offset, sequence_id in zip(offsets, sequence_ids):
            context_offsets.append(offset if sequence_id == 1 else None)
        all_offsets.append(context_offsets)
    inputs.pop("overflow_to_sample_mapping")

    inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    start_logits = outputs.start_logits.cpu().numpy()
    end_logits = outputs.end_logits.cpu().numpy()

    candidates = []
    for window in range(len(all_offsets)):
        candidates += get_candidates(start_logits[window], end_logits[window], all_offsets[window], context)

    if not candidates:
        return "", 0.0
    score, text = max(candidates)
    return text, score
