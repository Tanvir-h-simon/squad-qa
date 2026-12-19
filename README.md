# Extractive Question Answering on SQuAD v1.1: BERT vs DistilBERT vs RoBERTa

**Task.** Given a question and a paragraph, find the exact span in the paragraph that answers the question. The model scores every token as a possible start and end of the answer, and the best valid start/end pair is the answer.

**Research question.** Which pre-trained transformer gives the best accuracy for its size and speed on extractive QA, and where does it still fail?

**Approach.** Fine-tune `bert-base-uncased`, `distilbert-base-uncased` and `roberta-base` with the same settings, compare EM, F1, size and inference speed on GPU and CPU, then analyse the errors of the best model.

**Model:** [Tanvir-H-Simon/roberta-base-squad-v1](https://huggingface.co/Tanvir-H-Simon/roberta-base-squad-v1) on the Hugging Face Hub.  
**Live demo:** [squad-qa-demo](https://huggingface.co/spaces/Tanvir-H-Simon/squad-qa-demo) on Hugging Face Spaces.

## Results

An earlier Colab run of `bert-base-uncased` (2 epochs, batch 16, T4 GPU, about 59 minutes) reached 81.07 EM and 88.42 F1, in line with the BERT paper (80.8 EM, 88.5 F1).

### Model comparison

All three models trained with the same settings, evaluated on the full validation set (10,570 questions). Speed is the time to answer one question on an RTX 4050 Laptop GPU and its CPU.

| Model | EM | F1 | Parameters | Size on disk | GPU time per question | CPU time per question | Training time |
|---|---|---|---|---|---|---|---|
| **roberta-base** | **85.65** | **92.05** | 124.1M | 473 MB | 10.9 milliseconds | 74.6 milliseconds | 110 min |
| bert-base-uncased | 80.71 | 88.10 | 108.9M | 415 MB | 9.9 milliseconds | 74.6 milliseconds | 113 min |
| distilbert-base-uncased | 77.05 | 85.29 | 66.4M | 253 MB | 6.2 milliseconds | 37.5 milliseconds | 38 min |

![F1 vs CPU speed](results/f1_vs_speed.png)

**Which model would I deploy? RoBERTa.** It is about 4 F1 points more accurate than BERT at the same CPU speed and almost the same size, so BERT has no advantage over it. DistilBERT is 2x faster and half the size, but it gets about 1.6x as many answers wrong (22.95% vs 14.35% not exactly right). At about 75 milliseconds per question on CPU, RoBERTa is already fast enough for an interactive demo. DistilBERT would only be the better choice on very limited hardware, such as a phone or a small CPU server with heavy traffic.

### Error analysis

Error analysis of RoBERTa on all 10,570 validation questions (`notebooks/03_error_analysis.ipynb`):

![F1 by group](results/error_analysis.png)

* **Weakest question type: "why"** (F1 83.8, EM 63.2). Why-answers are long explanations without clear edges. The strongest are "when" (96.9) and "who" (95.1), whose answers are short dates and names.
* **Long answers are harder:** EM drops from 89.9 for 1-word answers to 76.7 for answers of 4+ words.
* **Context length barely matters** (F1 91.5 to 92.7), so the sliding windows handle long paragraphs well.
* **Most mistakes are boundary errors:** of 1,517 wrong answers, 1,088 (72%) overlap the true answer and are only off by a few words. Only 429 (4.1% of all questions) pick a completely wrong span, mostly from confusing roles, multi-step reasoning or word overlap.
* **Limitation:** trained on SQuAD v1.1, where every question has an answer, so the model always returns a span, even when the paragraph does not contain the answer.

## Dataset

[SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad): 87,599 training and 10,570 validation questions written by people about Wikipedia paragraphs. Every answer is a span inside its paragraph, stored with its character start position. Scored with Exact Match (EM) and F1.

## Method

* **Preprocessing** (`src/data.py`): question and context are tokenized together with `max_length = 384`. Longer contexts are split into overlapping windows (`stride = 128`). The answer's character position is turned into start and end token positions with the offset mapping; windows that do not contain the answer are labelled `(0, 0)`.
* **Training** (`src/train.py`): Hugging Face `Trainer`, 2 epochs, learning rate 3e-5, effective batch 16 (batch 4 x 4 gradient accumulation, to fit a 6 GB GPU), 5% warmup, weight decay 0.01, fp16, seed 42. The same settings for every model.
* **Post-processing** (`src/postprocess.py`): for each window take the top 20 start and end positions, drop spans outside the context, reversed or longer than 30 tokens, and keep the highest scoring span across all windows of the question.

## Project structure

```
squad-qa/
├── src/
│   ├── data.py              # load SQuAD, preprocessing, label check
│   ├── postprocess.py       # logits -> answer text
│   ├── predict.py           # answer one question (used for timing)
│   └── train.py             # fine-tune one model, save model + metrics + predictions
├── notebooks/
│   ├── 01_explore.ipynb               # data, tokenizers, windows, label check
│   ├── 02_compare.ipynb               # comparison table and speed
│   └── 03_error_analysis.ipynb        # where the best model fails
├── scripts/
│   ├── check_gpu.py         # checks PyTorch can see the GPU
│   └── push_to_hub.py       # upload a model with a model card
├── app/                     # Gradio demo for Hugging Face Spaces
├── results/                 # tables and charts (in Git)
├── outputs/                 # models and predictions (not in Git)
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Install PyTorch with CUDA from https://pytorch.org/get-started/locally/, then:
pip install -r requirements.txt
python scripts/check_gpu.py

# 2. Quick test on a subset (a few minutes)
python -m src.train --model distilbert-base-uncased --train_size 2000 --eval_size 500

# 3. Full runs (each saves to outputs/full_run/<model>/)
python -m src.train --model distilbert-base-uncased
python -m src.train --model bert-base-uncased
python -m src.train --model roberta-base

# 4. Compare and analyse: run notebooks/02_compare.ipynb, then 03_error_analysis.ipynb

# 5. Publish the best model and try the demo
hf auth login
python scripts/push_to_hub.py --model roberta-base --repo_id Tanvir-H-Simon/roberta-base-squad-v1
python app/app.py
hf upload Tanvir-H-Simon/squad-qa-demo app . --repo-type space
```
