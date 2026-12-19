import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL_ID = "YOUR_HF_NAME/roberta-base-squad-v1"   # Change after pushing the model to the Hub

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID)
model.eval()


def answer(context, question):
    """Same idea as src/predict.py, copied here so the Space needs only this file."""
    if not context.strip() or not question.strip():
        return "Please enter a paragraph and a question."

    inputs = tokenizer(
        question.strip(),
        context,
        max_length=384,
        truncation="only_second",
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    offset_mapping = inputs.pop("offset_mapping").tolist()
    inputs.pop("overflow_to_sample_mapping")

    with torch.no_grad():
        outputs = model(**inputs)
    start_logits = outputs.start_logits.numpy()
    end_logits = outputs.end_logits.numpy()

    best_score, best_text = None, ""
    for window in range(len(offset_mapping)):  # One window at a time
        sequence_ids = inputs.sequence_ids(window)
        offsets = offset_mapping[window]
        top_starts = np.argsort(start_logits[window])[-20:]  # 20 best start positions
        top_ends = np.argsort(end_logits[window])[-20:] # 20 best end positions

        for start_index in top_starts:
            for end_index in top_ends:
                if sequence_ids[start_index] != 1 or sequence_ids[end_index] != 1:
                    continue  # Must be inside the paragraph
                if end_index < start_index or end_index - start_index + 1 > 30:
                    continue  # Ends before it starts, or too long
                score = start_logits[window][start_index] + end_logits[window][end_index]
                if best_score is None or score > best_score:
                    best_score = score
                    best_text = context[offsets[start_index][0]:offsets[end_index][1]]

    return best_text if best_text else "No answer found."


examples = [
    [
        "Technische Hochschule Ingolstadt (THI) is a university of applied sciences in Bavaria, Germany. "
        "It was founded in 1994 and is known for its close links to the automotive industry, "
        "especially Audi, which has its headquarters in Ingolstadt.",
        "Which car company has its headquarters in Ingolstadt?",
    ],
    [
        "Cumilla is a city in eastern Bangladesh, located about 100 kilometres southeast of Dhaka. "
        "It is famous for the Mainamati archaeological site, which contains the ruins of Buddhist "
        "monasteries from the 7th to 12th centuries, and for a sweet called rasmalai.",
        "How far is Cumilla from Dhaka?",
    ],
]

demo = gr.Interface(
    fn=answer,
    inputs=[
        gr.Textbox(lines=8, label="Paragraph"),
        gr.Textbox(label="Question"),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="Extractive Question Answering (SQuAD v1.1)",
    description="Paste a paragraph and ask a question. The model copies the answer out of the paragraph.",
    examples=examples,
)

if __name__ == "__main__":
    demo.launch()
