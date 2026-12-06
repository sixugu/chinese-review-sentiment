"""Train and compare sentiment classifiers on the Chinese review dataset.

Usage:
    python train.py                     # TF-IDF baseline + MLP + BiLSTM
    python train.py --models lstm       # just one model
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data import build_loaders, load_reviews, stratified_split, tokenize
from src.models import MODELS

RESULTS = "results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scores(y_true, y_pred):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "confusion": confusion_matrix(y_true, y_pred).tolist()}


def run_tfidf(splits):
    """Classic baseline: TF-IDF over jieba words (1-2 grams) + logistic regression."""
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vec.fit_transform([t for t, _ in splits["train"]])  # fit on train only
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X_train, [l for _, l in splits["train"]])
    out = {}
    for k in ("val", "test"):
        y = [l for _, l in splits[k]]
        out[k] = scores(y, clf.predict(vec.transform([t for t, _ in splits[k]])))
    return out


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, preds = [], []
    for x, lengths, y in loader:
        preds += model(x, lengths).argmax(1).tolist()
        ys += y.tolist()
    return ys, preds


def run_neural(name, loaders, vocab, args):
    set_seed(args.seed)
    model = MODELS[name](len(vocab), args.embed_dim, args.hidden_dim, pad_idx=vocab.pad)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    history, best_acc, best_state, bad_epochs = [], -1, None, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, lengths, y in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        y_tr, p_tr = predict(model, loaders["train"])
        y_val, p_val = predict(model, loaders["val"])
        row = {"epoch": epoch, "train_loss": round(total / n, 4),
               "train_acc": round(accuracy_score(y_tr, p_tr), 4),
               "val_acc": round(accuracy_score(y_val, p_val), 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(name, row, flush=True)

        if row["val_acc"] > best_acc:  # keep the epoch with the best validation accuracy
            best_acc, bad_epochs = row["val_acc"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"{name}: early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    out = {"history": history, "best_epoch": max(history, key=lambda r: r["val_acc"])["epoch"],
           "params": sum(p.numel() for p in model.parameters())}
    for k in ("val", "test"):
        y, p = predict(model, loaders[k])
        out[k] = scores(y, p)
        if k == "test":
            out["test_preds"] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--models", nargs="+", default=["tfidf", "mlp", "lstm"])
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    texts, labels, stats = load_reviews(f"{args.data_dir}/pos.csv", f"{args.data_dir}/neg.csv")
    splits = stratified_split(texts, labels, seed=args.seed)
    stats.update({k: len(v) for k, v in splits.items()})
    print("data:", stats)

    loaders, vocab = build_loaders(splits, args.max_len)
    stats["vocab_size"] = len(vocab)
    test_unk = sum(i == vocab.unk for x, _, _ in loaders["test"] for i in x.flatten().tolist())
    test_tok = sum(int(l.sum()) for _, l, _ in loaders["test"])
    stats["test_oov_rate"] = round(test_unk / test_tok, 4)

    results = {"data": stats, "config": vars(args), "models": {}}
    if os.path.exists(f"{RESULTS}/metrics.json"):  # keep results of models not re-run this time
        with open(f"{RESULTS}/metrics.json") as f:
            results["models"] = json.load(f).get("models", {})
    for name in args.models:
        results["models"][name] = run_tfidf(splits) if name == "tfidf" else run_neural(name, loaders, vocab, args)
        print(name, "test:", results["models"][name]["test"])

    # save misclassified test reviews for error analysis
    for name, r in results["models"].items():
        if "test_preds" in r:
            preds = r.pop("test_preds")
            wrong = [{"text": t, "label": l, "pred": p} for (t, l), p in zip(splits["test"], preds) if l != p]
            with open(f"{RESULTS}/errors_{name}.json", "w", encoding="utf-8") as f:
                json.dump(wrong, f, ensure_ascii=False, indent=1)

    with open(f"{RESULTS}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
