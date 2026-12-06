# Chinese Review Sentiment Classification

Binary sentiment classification (positive / negative) on ~17k Chinese user reviews of books, hotels and electronics. I compare a TF-IDF baseline, an averaged-embedding MLP, a BiLSTM and fine-tuned BERT on one fixed split.

This started as a weekly assignment in a deep learning / NLP research mentorship (Week 5: RNNs and LSTMs). My first version reported 62% test accuracy. That number turned out to be wrong, so I rebuilt the pipeline. The section below explains what was broken.

## Results

Test set: 1,675 reviews (804 neg / 871 pos), never used for model selection.

| Model | Val acc | Test acc | Test macro-F1 | Params |
|---|---|---|---|---|
| Fine-tuned `bert-base-chinese` | 0.943 | **0.939** | **0.939** | 102M |
| TF-IDF (word 1–2 grams) + logistic regression | 0.913 | 0.899 | 0.899 | – |
| Averaged word embeddings + MLP | 0.894 | 0.872 | 0.871 | 2.8M |
| BiLSTM (packed sequences) | 0.881 | 0.861 | 0.861 | 3.0M |

![learning curves](results/learning_curves.png)

What I take from this:

- **Pretraining is what makes the difference.** Fine-tuned BERT gets 93.9%, cutting test errors from 169 (TF-IDF) to 102. It converges in two epochs; the third epoch slightly lowered validation accuracy, so the epoch-2 checkpoint is kept.
- **Among models trained from scratch, the simple baseline wins.** Sentiment in short reviews is mostly carried by individual words and short phrases (好评, 太差, 不推荐), and TF-IDF bigrams capture those directly. With 13k training examples and embeddings learned from scratch, neither neural model beats it.
- **Both neural models overfit quickly.** Train accuracy goes above 98% while validation stays below 90% and peaks around epoch 7. I keep the checkpoint with the best validation accuracy instead of the last epoch.
- **The BiLSTM struggles with long reviews.** Its error rate on reviews longer than 160 words (which are truncated) is 22.7%, against 10.7% for the MLP. On shorter reviews the two are about the same.
- **Mixed-sentiment reviews are the hardest.** Reviews with contrast words (但, 不过, 可是) make up 23% of the test set but 27–29% of the errors. A typical one is 东西不错，客服服务态度挺好，就是快递太差劲, which is labeled negative. Some labels look noisy too.

## What was wrong in the first version

| Problem | Effect | Fix |
|---|---|---|
| Positive and negative files were concatenated and the last 10% taken as the test set, with no shuffling | The test set was **100% negative** (2,113 reviews), so "62% accuracy" only meant 62% of negative reviews were classified correctly | Shuffle and split by class (80/10/10), so every split keeps the same pos/neg ratio |
| Vocabulary built from the whole dataset before splitting | Test words leaked into the vocabulary | Vocabulary is built from the training split only. 4.6% of test tokens are now `<unk>` |
| `unk` returned index 0, but index 0 was `<pad>` | Unknown words would have been treated as padding (hidden only because of the leak above) | Fixed indices: `<pad>`=0, `<unk>`=1 |
| LSTM read right-padded sequences and used the final hidden state | For short reviews the "last" state came after dozens of `<pad>` tokens | `pack_padded_sequence`, bidirectional, last real forward/backward states |
| ~4,400 exact duplicate reviews, 9 texts labeled both pos and neg | Duplicates could land in train and test | Exact duplicates and conflicting texts removed before splitting |
| Only the last batch's loss printed, no validation set | No way to see overfitting | Validation set, per-epoch train/val accuracy, early stopping |

## Data

| | Count |
|---|---|
| Raw lines | 21,122 |
| After removing duplicates and conflicting labels | 16,732 (8,703 pos / 8,029 neg) |
| Train / val / test | 13,385 / 1,672 / 1,675 |

Text is segmented with [jieba](https://github.com/fxsjy/jieba). Median length is 39 words. Sequences are truncated at 160 words, which covers 95% of reviews.

The data files (`pos.csv`, `neg.csv`, one review per line) came with the course materials and are not included in this repo. Put them in `data/` to reproduce the results.

## Repo layout

```
src/data.py        loading, de-duplication, stratified split, jieba tokenization, vocabulary, DataLoaders
src/models.py      AvgEmbeddingMLP, BiLSTMClassifier
train.py           trains TF-IDF + LR, MLP and BiLSTM; writes results/metrics.json and misclassified examples
bert_finetune.py   fine-tunes bert-base-chinese on the same split (GPU)
plot_results.py    learning curves
results/           metrics.json, learning_curves.png, errors_mlp.json, errors_lstm.json
```

## How to run

```bash
pip install -r requirements.txt
python train.py                 # ~1 min for TF-IDF + MLP, ~10 min for the BiLSTM on a laptop CPU
python plot_results.py
```

For BERT, open a Google Colab notebook with a GPU runtime, upload the repo with the data, and run:

```bash
pip install transformers
python bert_finetune.py         # 3 epochs, about 9 min per epoch on a free Colab T4
```

All runs use seed 42. Hyperparameters: embedding dim 128, hidden dim 128, dropout 0.3, Adam with lr 1e-3, batch size 64, early stopping with patience 2.
