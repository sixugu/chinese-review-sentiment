"""Data loading, cleaning, splitting and vocabulary for the Chinese review dataset."""
import collections
import random

import jieba
import torch
from torch.utils.data import DataLoader, Dataset

jieba.setLogLevel(60)

PAD, UNK = "<pad>", "<unk>"


def load_reviews(pos_path, neg_path):
    """Read both files, drop empty lines, exact duplicates, and texts that appear with both labels."""
    pos = [l.strip() for l in open(pos_path, encoding="utf-8") if l.strip()]
    neg = [l.strip() for l in open(neg_path, encoding="utf-8") if l.strip()]
    raw = len(pos) + len(neg)

    conflict = set(pos) & set(neg)
    pos = sorted(set(pos) - conflict)
    neg = sorted(set(neg) - conflict)
    texts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    stats = {"raw": raw, "after_dedup": len(texts), "conflicting_removed": len(conflict),
             "pos": len(pos), "neg": len(neg)}
    return texts, labels, stats


def stratified_split(texts, labels, ratios=(0.8, 0.1, 0.1), seed=42):
    """Shuffle within each class, then split so train/val/test keep the same pos/neg ratio."""
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for label in sorted(set(labels)):
        items = [(t, l) for t, l in zip(texts, labels) if l == label]
        rng.shuffle(items)
        n = len(items)
        n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
        splits["train"] += items[:n_train]
        splits["val"] += items[n_train:n_train + n_val]
        splits["test"] += items[n_train + n_val:]
    for k in splits:
        rng.shuffle(splits[k])
    return splits


def tokenize(text):
    return [w for w in jieba.lcut(text) if w.strip()]


class Vocab:
    """Token <-> index mapping. Built from the training split only."""

    def __init__(self, token_lists, min_freq=2):
        counter = collections.Counter(t for toks in token_lists for t in toks)
        self.idx_to_token = [PAD, UNK] + sorted(
            [t for t, c in counter.items() if c >= min_freq], key=lambda t: -counter[t])
        self.token_to_idx = {t: i for i, t in enumerate(self.idx_to_token)}

    def __len__(self):
        return len(self.idx_to_token)

    @property
    def pad(self):
        return self.token_to_idx[PAD]

    @property
    def unk(self):
        return self.token_to_idx[UNK]

    def encode(self, tokens):
        return [self.token_to_idx.get(t, self.unk) for t in tokens]


class ReviewDataset(Dataset):
    def __init__(self, token_lists, labels, vocab, max_len):
        self.ids = [vocab.encode(toks)[:max_len] or [vocab.unk] for toks in token_lists]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def make_collate(pad_idx):
    def collate(batch):
        seqs, labels = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs])
        x = torch.full((len(seqs), int(lengths.max())), pad_idx, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        return x, lengths, torch.tensor(labels)
    return collate


def build_loaders(splits, max_len=160, batch_size=64, min_freq=2):
    tokens = {k: [tokenize(t) for t, _ in v] for k, v in splits.items()}
    labels = {k: [l for _, l in v] for k, v in splits.items()}
    vocab = Vocab(tokens["train"], min_freq=min_freq)
    collate = make_collate(vocab.pad)
    loaders = {
        k: DataLoader(ReviewDataset(tokens[k], labels[k], vocab, max_len),
                      batch_size=batch_size, shuffle=(k == "train"), collate_fn=collate)
        for k in splits
    }
    return loaders, vocab
