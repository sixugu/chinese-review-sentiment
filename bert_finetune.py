"""Fine-tune bert-base-chinese on the same train/val/test split as train.py.

Needs a GPU (Google Colab's free T4 works, ~10 min). In Colab:
    !pip install transformers jieba scikit-learn
    # upload the repo folder (with data/pos.csv and data/neg.csv), then
    !python bert_finetune.py
Results are merged into results/metrics.json under "bert".
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import load_reviews, stratified_split
from train import scores, set_seed


def encode(tok, items, max_len):
    enc = tok([t for t, _ in items], truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return list(zip(enc["input_ids"], enc["attention_mask"], torch.tensor([l for _, l in items])))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for ids, mask, y in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        ps += logits.argmax(1).cpu().tolist()
        ys += y.tolist()
    return ys, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="bert-base-chinese")
    ap.add_argument("--max_len", type=int, default=256)  # BERT works on characters, so longer than the word-level 160
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    texts, labels, _ = load_reviews("data/pos.csv", "data/neg.csv")
    splits = stratified_split(texts, labels, seed=args.seed)  # identical split to train.py

    tok = AutoTokenizer.from_pretrained(args.model_name)
    loaders = {k: DataLoader(encode(tok, v, args.max_len), batch_size=args.batch_size, shuffle=(k == "train"))
               for k, v in splits.items()}
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loaders["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    history, best_acc, best_state = [], -1, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for ids, mask, y in loaders["train"]:
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(out.loss.item())
        y_val, p_val = predict(model, loaders["val"], device)
        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
               "val_acc": round(accuracy_score(y_val, p_val), 4)}
        history.append(row)
        print(row, flush=True)
        if row["val_acc"] > best_acc:
            best_acc = row["val_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    result = {"history": history, "best_epoch": max(history, key=lambda r: r["val_acc"])["epoch"],
              "params": sum(p.numel() for p in model.parameters())}
    for k in ("val", "test"):
        y, p = predict(model, loaders[k], device)
        result[k] = scores(y, p)
    print("test:", result["test"])

    path = "results/metrics.json"
    metrics = json.load(open(path)) if os.path.exists(path) else {"models": {}}
    metrics["models"]["bert"] = result
    json.dump(metrics, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
