import re
import string

from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(model_name) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name)

def load_squad(train_size=None, eval_size=None, seed=42):
    dataset = load_dataset("rajpurkar/squad")
    train_data = dataset["train"]
    validation_data = dataset["validation"]

    if train_size is not None:
        train_data = train_data.shuffle(seed=seed).select(range(train_size))
    if eval_size is not None:
        validation_data = validation_data.select(range(eval_size))
    return train_data, validation_data

def tokenize_pairs(examples, tokenizer, max_length, stride):
    questions = [q.strip() for q in examples["question"]]
    return tokenizer(
        questions,
        examples["context"],
        max_length=max_length,
        truncation="only_second", # Only ever cut the context, never the question
        stride=stride, # Tokens shared between neighboring windows
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )


def find_answer_tokens(offsets, sequence_ids, start_char, end_char):
    """Turn the answer's character positions into (start_token, end_token).
    Returns (0, 0) when the answer is not fully inside this window.
    """
    # Find where the context starts and ends in this window (sequence id 1 = context)
    idx = 0
    while sequence_ids[idx] != 1:
        idx += 1
    context_start = idx
    while sequence_ids[idx] == 1:
        idx += 1
    context_end = idx - 1

    if offsets[context_start][0] > start_char or offsets[context_end][1] < end_char:
        return 0, 0

    # Move forward to the first token that starts after start_char, then step back one
    idx = context_start
    while idx <= context_end and offsets[idx][0] <= start_char:
        idx += 1
    start_token = idx - 1

    # Move backward to the last token that ends before end_char, then step forward one
    idx = context_end
    while idx >= context_start and offsets[idx][1] >= end_char:
        idx -= 1
    end_token = idx + 1

    return start_token, end_token


def preprocess_train(examples, tokenizer, max_length=384, stride=128):
    """Training features: input ids plus start_positions and end_positions labels."""
    inputs = tokenize_pairs(examples, tokenizer, max_length, stride)
    offset_mapping = inputs.pop("offset_mapping")
    sample_map = inputs.pop("overflow_to_sample_mapping")

    start_positions = []
    end_positions = []
    for i, offsets in enumerate(offset_mapping):
        answer = examples["answers"][sample_map[i]]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])

        start, end = find_answer_tokens(offsets, inputs.sequence_ids(i), start_char, end_char)
        start_positions.append(start)
        end_positions.append(end)

    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs


def preprocess_validation(examples, tokenizer, max_length=384, stride=128):
    """Validation features: no labels, but keep example_id and context-only offsets
    so predictions can be turned back into text."""
    inputs = tokenize_pairs(examples, tokenizer, max_length, stride)
    sample_map = inputs.pop("overflow_to_sample_mapping")

    example_ids = []
    for i in range(len(inputs["input_ids"])):
        example_ids.append(examples["id"][sample_map[i]])

        # Set offsets of question and special tokens to None, so an answer can only come from the context
        sequence_ids = inputs.sequence_ids(i)
        offsets = inputs["offset_mapping"][i]
        inputs["offset_mapping"][i] = [o if sequence_ids[k] == 1 else None for k, o in enumerate(offsets)]

    inputs["example_id"] = example_ids
    return inputs


def normalize_answer(text):
    """Normalize an answer the way the SQuAD metric does, then also drop spaces.
    Lowercase, remove punctuation and the articles a/an/the. Spaces are removed
    because decoding can change spacing (BERT decodes "19.7%" as "19. 7 %").
    """
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return "".join(text.split())


def check_labels(examples, tokenizer, max_length=384, stride=128):
    """Decode every labeled span and compare it with the true answer.
    Both are compared after normalize_answer, so differences the SQuAD metric
    ignores (case, punctuation, articles, spacing) do not count as mismatches.
    This matters for RoBERTa, whose tokens can glue punctuation onto the answer
    ("%)." is one token, so "19.7%" can only be labeled as "19.7%).").
    Returns (matched, total, list of mismatches).
    """
    inputs = tokenize_pairs(examples, tokenizer, max_length, stride)
    matched, total, mismatches = 0, 0, []

    for i, offsets in enumerate(inputs["offset_mapping"]):
        answer = examples["answers"][inputs["overflow_to_sample_mapping"][i]]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])

        start, end = find_answer_tokens(offsets, inputs.sequence_ids(i), start_char, end_char)
        if start == 0 and end == 0:
            continue  # answer is not in this window

        total += 1
        labelled = tokenizer.decode(inputs["input_ids"][i][start:end + 1])
        true = answer["text"][0]
        if normalize_answer(labelled) == normalize_answer(true):
            matched += 1
        else:
            mismatches.append((labelled, true))

    return matched, total, mismatches
