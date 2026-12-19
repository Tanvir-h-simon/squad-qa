import argparse
import json
import time
from pathlib import Path

import evaluate
import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

from src.data import check_labels, load_squad, preprocess_train, preprocess_validation
from src.postprocess import postprocess_predictions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--train_size", type=int, default=None, help="None = full training set")
    parser.add_argument("--eval_size", type=int, default=None, help="None = full validation set")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4, help="effective batch = batch_size x grad_accum")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    run_name = "full_run" if args.train_size is None else "small_run"
    output_dir = Path("outputs") / run_name / args.model.replace("/", "-")
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Model:", args.model)
    print("Output folder:", output_dir)

    # Data
    train_data, validation_data = load_squad(args.train_size, args.eval_size, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tok_args = {"tokenizer": tokenizer, "max_length": args.max_length, "stride": args.stride}

    # Stop early if the labels are wrong for this tokenizer
    matched, total, mismatches = check_labels(train_data.select(range(200))[:], **tok_args)
    print(f"Label check: {matched} / {total} labelled spans match the true answer")
    for labelled, true in mismatches[:5]:
        print("   mismatch:", repr(labelled), "vs", repr(true))
    if matched < 0.95 * total:
        raise SystemExit("Too many label mismatches, fix preprocessing before training.")

    train_dataset = train_data.map(
        preprocess_train, batched=True, remove_columns=train_data.column_names, fn_kwargs=tok_args
    )
    validation_dataset = validation_data.map(
        preprocess_validation, batched=True, remove_columns=validation_data.column_names, fn_kwargs=tok_args
    )
    print(f"Train: {len(train_data)} questions -> {len(train_dataset)} features")
    print(f"Validation: {len(validation_data)} questions -> {len(validation_dataset)} features")

    # Train
    model = AutoModelForQuestionAnswering.from_pretrained(args.model)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=16,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.05, # A float means 5% of all steps
        eval_strategy="no",
        save_strategy="no", # The final model is saved below
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=default_data_collator,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    trainer.train()
    train_minutes = (time.time() - start_time) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    print(f"Training took {train_minutes:.1f} minutes, peak GPU memory {peak_gb:.2f} GB")

    # Evaluate
    predictions = trainer.predict(validation_dataset.remove_columns(["example_id", "offset_mapping"]))
    start_logits, end_logits = predictions.predictions
    predicted_answers = postprocess_predictions(start_logits, end_logits, validation_dataset, validation_data)
    true_answers = [{"id": example["id"], "answers": example["answers"]} for example in validation_data]
    results = evaluate.load("squad").compute(predictions=predicted_answers, references=true_answers)
    print(f"Exact Match: {results['exact_match']:.2f}   F1: {results['f1']:.2f}")

    # Save model, metrics, predictions and the loss history
    trainer.save_model(str(output_dir / "model"))
    tokenizer.save_pretrained(str(output_dir / "model"))

    metrics = {
        "model_name": args.model,
        "exact_match": round(results["exact_match"], 2),
        "f1": round(results["f1"], 2),
        "train_minutes": round(train_minutes, 1),
        "peak_gpu_gb": round(peak_gb, 2),
        "train_questions": len(train_data),
        "train_features": len(train_dataset),
        "eval_questions": len(validation_data),
        "settings": vars(args),
    }
    with open(output_dir / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=2)

    rows = []
    for example, prediction in zip(validation_data, predicted_answers):
        rows.append({
            "id": example["id"],
            "question": example["question"],
            "context": example["context"],
            "prediction": prediction["prediction_text"],
            "answers": example["answers"]["text"],
        })
    with open(output_dir / "predictions.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=1, ensure_ascii=False)

    losses = []
    for log in trainer.state.log_history:
        if "loss" in log:
            losses.append({"step": log["step"], "loss": log["loss"]})
    with open(output_dir / "loss_history.json", "w") as file:
        json.dump(losses, file)

    print("Saved everything to", output_dir)


if __name__ == "__main__":
    main()
