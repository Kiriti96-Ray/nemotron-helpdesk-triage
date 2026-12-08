"""Regenerate the two report figures with matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
runs = json.loads((HERE.parent / "triage_adapter/metrics.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8.8, 3.6), layout="constrained")
for i, (key, title, color) in enumerate([
    ("base", "Base model", "#8998A9"), ("adapter", "LoRA adapter", "#087E83")
]):
    d = runs[key]
    counts = [(d["correct"], d["count"]), (d["review_caught"], d["review_needed"]),
              (d["correct_auto_routes"], d["auto_routed"])]
    pos = np.arange(3) + (i - 0.5) * 0.34
    bars = ax.barh(pos, [n / total for n, total in counts], height=0.29, label=title, color=color)
    ax.bar_label(bars, labels=[f"{n}/{total}" for n, total in counts], padding=4)
ax.set_yticks(range(3), ["Exact decisions", "Review cases flagged", "Automatic routes correct"])
ax.set_xlim(0, 1.16)
ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.invert_yaxis()
ax.set_title("Help-desk triage on 32 synthetic tickets", loc="left", fontweight="bold", pad=14)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
fig.savefig(HERE / "triage-results.png", dpi=180)
plt.close(fig)

labels = ["identity", "network", "hardware", "software", "clarify", "split_request", "out_of_scope"]
names = ["Identity", "Network", "Hardware", "Software", "Clarify", "Split", "Outside IT"]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
for ax, (key, title) in zip(axes, [("base", "Base model"), ("adapter", "LoRA adapter")]):
    matrix = np.zeros((7, 7), dtype=int)
    for row in runs[key]["tickets"]:
        matrix[labels.index(row["expected"]), labels.index(row["predicted"])] += 1
    ax.imshow(matrix, cmap="BuGn", vmin=0, vmax=5)
    for (y, x), n in np.ndenumerate(matrix):
        if n:
            ax.text(x, y, str(n), ha="center", va="center", color="white" if n >= 4 else "#142D33")
    ax.set_xticks(range(7), names, rotation=35, ha="right")
    ax.set_yticks(range(7), names)
    ax.set(xlabel="Predicted decision", ylabel="Expected decision", title=title)
fig.suptitle("Where the routing decisions landed", fontweight="bold")
fig.savefig(HERE / "confusion-matrices.png", dpi=180)
