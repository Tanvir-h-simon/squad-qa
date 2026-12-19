"""Push a fine-tuned model to the Hugging Face Hub with a short model card.

Log in once first (needs a token with "write" access from huggingface.co/settings/tokens):
    hf auth login

Then, from the project folder:
    python scripts/push_to_hub.py --model roberta-base --repo_id YOUR_HF_NAME/roberta-base-squad-v1
"""
import argparse
import json

from huggingface_hub import HfApi
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

LICENSES = {
    "bert-base-uncased": "apache-2.0",
    "distilbert-base-uncased": "apache-2.0",
    "roberta-base": "mit",
}

# From the error analysis notebook
LIMITATIONS = """
* Trained on SQuAD v1.1, where every question has an answer. The model always returns some span, even when the paragraph does not contain the answer.
* Weakest on "why" questions (F1 83.8 vs 92.05 overall) and on long answers of 4+ words (EM 76.7), where it often finds the right place but not the exact boundaries.
* About 72% of its wrong answers are boundary errors (a few words too many or too few); the rest come from confusing roles, multi-step reasoning or word overlap.
* English Wikipedia text only; quality drops on other domains and languages. Answers are limited to 30 tokens.
"""


def make_model_card(metrics, repo_id):
    settings = metrics["settings"]
    return f"""---
license: {LICENSES.get(metrics["model_name"], "apache-2.0")}
language: en
datasets:
- rajpurkar/squad
base_model: {metrics["model_name"]}
pipeline_tag: question-answering
metrics:
- exact_match
- f1
---

# {repo_id.split("/")[-1]}

`{metrics["model_name"]}` fine-tuned for extractive question answering on SQuAD v1.1.
Given a question and a paragraph, it returns the span of the paragraph that answers the question.

## Results (SQuAD v1.1 validation, {metrics["eval_questions"]:,} questions)

| Exact Match | F1 |
|---|---|
| {metrics["exact_match"]} | {metrics["f1"]} |

## Training

* {settings["epochs"]:g} epochs, learning rate {settings["lr"]}, effective batch size {settings["batch_size"] * settings["grad_accum"]} ({settings["batch_size"]} x {settings["grad_accum"]} gradient accumulation), fp16, seed {settings["seed"]}
* max length {settings["max_length"]}, stride {settings["stride"]} (long paragraphs are split into overlapping windows)
* Trained in {metrics["train_minutes"]} minutes on an NVIDIA RTX 4050 Laptop GPU (6 GB)

## Usage

```python
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForQuestionAnswering.from_pretrained("{repo_id}")

question = "What sweet is Cumilla famous for?"
context = "Cumilla is a city in eastern Bangladesh. It is famous for a sweet called rasmalai."

inputs = tokenizer(question, context, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
start = outputs.start_logits.argmax()
end = outputs.end_logits.argmax()
print(tokenizer.decode(inputs["input_ids"][0][start:end + 1]))
```

## Limitations
{LIMITATIONS}
Code: https://github.com/Tanvir-h-simon/squad-bert-qa
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="folder name in outputs/full_run, e.g. roberta-base")
    parser.add_argument("--repo_id", required=True, help="e.g. YOUR_HF_NAME/roberta-base-squad-v1")
    args = parser.parse_args()

    run_dir = f"outputs/full_run/{args.model}"
    with open(f"{run_dir}/metrics.json") as file:
        metrics = json.load(file)

    model = AutoModelForQuestionAnswering.from_pretrained(f"{run_dir}/model")
    tokenizer = AutoTokenizer.from_pretrained(f"{run_dir}/model")
    model.push_to_hub(args.repo_id)
    tokenizer.push_to_hub(args.repo_id)

    card = make_model_card(metrics, args.repo_id)
    HfApi().upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
    )
    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
