"""Draw learning curves from results/metrics.json."""
import json

import matplotlib.pyplot as plt

m = json.load(open("results/metrics.json"))["models"]
names = {"mlp": "Avg-embedding MLP", "lstm": "BiLSTM", "bert": "BERT (fine-tuned)"}
neural = [k for k in names if k in m]

fig, axes = plt.subplots(1, len(neural), figsize=(4.6 * len(neural), 3.6), sharey=True)
axes = [axes] if len(neural) == 1 else axes
for ax, k in zip(axes, neural):
    h = m[k]["history"]
    ep = [r["epoch"] for r in h]
    if "train_acc" in h[0]:
        ax.plot(ep, [r["train_acc"] for r in h], "o-", label="train acc")
    ax.plot(ep, [r["val_acc"] for r in h], "s-", color="tab:orange", label="val acc")
    ax.set_xticks(ep)
    ax.axvline(m[k]["best_epoch"], color="gray", ls=":", lw=1)
    ax.set_title(names[k])
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("accuracy")
axes[0].legend(loc="lower right")
fig.suptitle("Train vs. validation accuracy (dotted line = epoch kept)")
fig.tight_layout()
fig.savefig("results/learning_curves.png", dpi=150)
print("saved results/learning_curves.png")
