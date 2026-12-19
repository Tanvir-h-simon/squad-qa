import collections
import numpy as np


def get_candidates(start_logit, end_logit, offsets, context, n_best=20, max_answer_length=30):
    """All valid answer spans in one window, as a list of (score, text).
    offsets must be None for tokens that are not part of the context.
    """
    start_indexes = np.argsort(start_logit)[-1:-n_best - 1:-1]   # top n_best, highest first
    end_indexes = np.argsort(end_logit)[-1:-n_best - 1:-1]

    candidates = []
    for start_index in start_indexes:
        for end_index in end_indexes:
            if offsets[start_index] is None or offsets[end_index] is None:
                continue  # points at the question or a special token
            if end_index < start_index or end_index - start_index + 1 > max_answer_length:
                continue  # ends before it starts, or too long
            text = context[offsets[start_index][0]:offsets[end_index][1]]
            score = float(start_logit[start_index] + end_logit[end_index])
            candidates.append((score, text))
    return candidates


def postprocess_predictions(start_logits, end_logits, features, examples, n_best=20, max_answer_length=30):
    """Pick the best answer for every question, across all of its windows."""
    # Read the columns once (much faster than indexing the dataset row by row)
    feature_example_ids = features["example_id"]
    feature_offsets = features["offset_mapping"]

    example_to_features = collections.defaultdict(list)
    for feature_index, example_id in enumerate(feature_example_ids):
        example_to_features[example_id].append(feature_index)

    predicted_answers = []
    for example in examples:
        candidates = []
        for feature_index in example_to_features[example["id"]]:
            candidates += get_candidates(
                start_logits[feature_index], end_logits[feature_index], feature_offsets[feature_index],
                example["context"], n_best, max_answer_length,
            )

        best_text = max(candidates)[1] if candidates else ""
        predicted_answers.append({"id": example["id"], "prediction_text": best_text})

    return predicted_answers
