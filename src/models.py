import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class AvgEmbeddingMLP(nn.Module):
    """Average the word embeddings of the real (non-pad) tokens, then a small MLP."""

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes))

    def forward(self, x, lengths):
        mask = (x != self.pad_idx).unsqueeze(-1).float()
        summed = (self.embedding(x) * mask).sum(dim=1)
        avg = summed / lengths.unsqueeze(1).clamp(min=1).float()
        return self.mlp(avg)


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM. Padding is packed away so the final states come from the real last token."""

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=2, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        h = torch.cat([h[-2], h[-1]], dim=1)  # last forward + last backward state
        return self.fc(self.dropout(h))


MODELS = {"mlp": AvgEmbeddingMLP, "lstm": BiLSTMClassifier}
