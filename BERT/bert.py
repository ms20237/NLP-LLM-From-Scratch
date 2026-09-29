"""Project 2: fine-tune BERT (or DistilBERT) for IMDB sentiment classification.

Uses the same data and the same 80/20 test split as Project 1 (TF-IDF + LogReg),
so the accuracy numbers are directly comparable.

Quick smoke test:  python bert_classifier.py --sample 2000 --epochs 1
Full run:          python bert_classifier.py
"""
import argparse
import random
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

DATASET_PATH = './BERT/dataset/IMDB Dataset.csv'
OUTPUT_PATH = './BERT/output'


def init():
    parser = argparse.ArgumentParser(description="Fine-tune BERT/DistilBERT for IMDB sentiment classification.")
    parser.add_argument("--dataset_path",
                        default=DATASET_PATH,
                        help="Path to the IMDB CSV (columns: review, sentiment).")

    parser.add_argument("--model", 
                        default="distilbert-base-uncased",
                        help='Name (or local path) of the pretrained Hugging Face transformer checkpoint to fine-tune. ' \
                             'Defaults to distilbert-base-uncased (smaller/faster); use bert-base-uncased for the full-size model.')  # try bert-base-uncased
    
    parser.add_argument("--max_len", 
                        type=int, 
                        default=256,
                        help='Maximum token sequence length. Reviews longer than this are truncated and shorter ones are padded per batch. Defaults to 256 (a good speed/accuracy trade-off for IMDB). ' \
                             'Increase to 512 to cover full reviews at the cost of more memory and compute.')
    
    parser.add_argument("--epochs", 
                        type=int, 
                        default=2,
                        help='Number of full passes over the training set. Defaults to 2, which is usually enough when fine-tuning BERT-style models.')
    
    parser.add_argument("--batch_size", 
                        type=int, 
                        default=16,
                        help='Number of examples per training batch. Defaults to 16. Lower it (e.g. 8) if you run out of GPU memory; raise it if you have memory to spare.')
    
    parser.add_argument("--lr", 
                        type=float, 
                        default=2e-5,
                        help='Peak learning rate for the AdamW optimizer. Defaults to 2e-5, the standard value for fine-tuning BERT. Too high causes divergence; too low trains slowly.')
    
    parser.add_argument("--sample", 
                        type=int, 
                        default=0, 
                        help="Use only the first N reviews from the dataset (after a fixed random shuffle). Useful for quick smoke tests / debugging. Defaults to 0, which means use the full dataset.")
    
    parser.add_argument("--output_path", 
                        default="bert_sentiment_model",
                        help='Directory where the fine-tuned model weights and tokenizer are saved (via save_pretrained). Defaults to bert_sentiment_model.')
    
    return parser.parse_args()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean(text):
    # BERT's tokenizer handles casing/punctuation itself; only strip IMDB's HTML.
    return re.sub(r"<br\s*/?>", " ", text).strip()


class ReviewDataset(Dataset):
    """Tokenizes once up front, WITHOUT padding. The collator pads per batch."""

    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item
    

def predict(text, device, model, tokenizer, max_len):
    model.eval()
    enc = tokenizer(clean(text), truncation=True, max_length=max_len, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0].cpu()
    label = "positive" if probs[1] > 0.5 else "negative"
    return label, round(probs[1].item(), 3)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        all_preds.extend(logits.argmax(-1).cpu().tolist())
        all_labels.extend(batch["labels"].cpu().tolist())
    return np.array(all_preds), np.array(all_labels)


def run(dataset_path: str,
        model: str,
        max_len: int,
        epochs: int,
        batch_size: int,
        sample: int,
        lr: float,
        output_path: str):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Data (same split as Project 1: test_size=0.2, random_state=42, stratified)
    df = pd.read_csv(dataset_path)
    if sample:
        df = df.sample(sample, random_state=42).reset_index(drop=True)
    df["text"] = df["review"].apply(clean)
    df["label"] = (df["sentiment"] == "positive").astype(int)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    # Hold out 10% of train for validation so we never tune on the test set.
    train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42, stratify=train_df["label"])
    print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    # Tokenizer + datasets
    tokenizer = AutoTokenizer.from_pretrained(model)
    collator = DataCollatorWithPadding(tokenizer)
    make = lambda d: ReviewDataset(d["text"], d["label"], tokenizer, max_len)
    train_dl = DataLoader(make(train_df), batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_dl = DataLoader(make(val_df), batch_size=64, collate_fn=collator)
    test_dl = DataLoader(make(test_df), batch_size=64, collate_fn=collator)

    # Model: pretrained encoder + a new, randomly initialised classification head
    model = AutoModelForSequenceClassification.from_pretrained(model, num_labels=2, id2label={0: "negative", 1: "positive"},label2id={"negative": 0, "positive": 1},).to(device)

    # Optimizer + linear warmup/decay schedule
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_dl) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Training loop
    best_val, best_state = 0.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_dl, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(train_dl)}  loss {running / step:.4f}")

        preds, labels = evaluate(model, val_dl, device)
        val_acc = accuracy_score(labels, preds)
        print(f"== epoch {epoch}: val accuracy {val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Final evaluation on the untouched test set, using the best-validation weights
    model.load_state_dict(best_state)
    preds, labels = evaluate(model, test_dl, device)
    print("\nTest accuracy:", accuracy_score(labels, preds))
    print(classification_report(labels, preds, target_names=["negative", "positive"]))
    print(confusion_matrix(labels, preds))

    # Save misclassified reviews for error analysis
    test_df = test_df.reset_index(drop=True)
    wrong = test_df[preds != labels].copy()
    wrong["predicted"] = preds[preds != labels]
    wrong[["review", "sentiment", "predicted"]].to_csv("misclassified.csv", index=False)
    print(f"Saved {len(wrong)} misclassified reviews to misclassified.csv")

    # Save model + tokenizer, then try custom text
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    for s in [
        "I really enjoyed this movie.",
        "What a boring, terrible waste of time.",
        "This movie was not good at all.",  # negation: TF-IDF's weak spot
        "I expected to hate it, but I was wrong. Brilliant.",]:
        print(s, "->", predict(s, device, model, tokenizer, max_len))


if __name__ == "__main__":
    args = init()
    run(args.dataset_path,
        args.model,
        args.max_len,
        args.epochs,
        args.batch_size,
        args.sample,
        args.lr,
        args.output_path)