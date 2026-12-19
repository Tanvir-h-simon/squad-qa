import gradio as gr
import numpy as np
import spaces  # Hugging Face ZeroGPU: gives the function a GPU only while it runs
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL_ID = "Tanvir-H-Simon/roberta-base-squad-v1"   # the fine-tuned model on the Hugging Face Hub

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


@spaces.GPU  # needed on ZeroGPU Spaces; does nothing when run locally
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

    model_inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
    with torch.no_grad():
        outputs = model(**model_inputs)
    start_logits = outputs.start_logits.cpu().numpy()
    end_logits = outputs.end_logits.cpu().numpy()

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

# Page layout: inputs on the left, answer on the right
with gr.Blocks(title="Extractive Question Answering") as demo:
    gr.Markdown(
        "# Extractive Question Answering (SQuAD v1.1)\n"
        "Paste a paragraph and ask a question. The model copies the answer out of the paragraph."
    )
    with gr.Row():
        with gr.Column():
            context_box = gr.Textbox(lines=8, label="Paragraph")
            question_box = gr.Textbox(label="Question")
            with gr.Row():
                clear_button = gr.ClearButton(value="Clear")
                submit_button = gr.Button("Submit", variant="primary")
        with gr.Column():
            answer_box = gr.Textbox(label="Answer")
            copy_button = gr.Button("Copy")

    gr.Examples(examples=examples, inputs=[context_box, question_box])

    # What each button does
    submit_button.click(fn=answer, inputs=[context_box, question_box], outputs=answer_box)
    clear_button.add([context_box, question_box, answer_box])
    # Copy runs in the browser only (JavaScript), it does not call Python
    # The button shows "Copied!" for 1.5 seconds after a successful copy, then goes back to "Copy"
    copy_button.click(
        fn=None,
        inputs=answer_box,
        outputs=copy_button,
        js="async (text) => { await navigator.clipboard.writeText(text); return 'Copied!'; }",
    ).then(
        fn=None,
        outputs=copy_button,
        js="async () => { await new Promise((resolve) => setTimeout(resolve, 1500)); return 'Copy'; }",
    )

if __name__ == "__main__":
    demo.launch()
