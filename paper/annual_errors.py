"""Rebuild the four panels in Figure 4 from the saved model predictions.

Run with Python after notebook 05. Only the paper's copy of the chart changes.
The calculation follows notebook 05. ChatGPT (OpenAI) wrote this layout code.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
predictions = HERE.parent / "results" / "predictions.csv"
if not predictions.exists():
    predictions = HERE / "predictions.csv"  # Standalone Overleaf project

df = pd.read_csv(predictions)
df["squared_error"] = (df["target"] - df["pred"]) ** 2
groups = df.groupby(["model", "features", "origin"])
if not groups.size().eq(156).all():
    raise ValueError("Expected 156 predictions per model, feature set and year.")
rmse = np.sqrt(groups["squared_error"].mean()).unstack("origin")
models = [
    ("ridge", "Ridge regression"),
    ("random_forest", "Random forest"),
    ("boosting", "Gradient boosting"),
    ("mlp", "Neural network"),
]
lines = [
    ("housing", "Housing only", "#4065A7", "o"),
    ("housing+rates", "Housing + rates", "#D56A26", "s"),
]

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.55})
fig, axes = plt.subplots(2, 2, figsize=(6.18, 2.45), sharex=True, sharey=True)
fig.subplots_adjust(left=0.067, right=0.99, top=0.89, bottom=0.18,
                    wspace=0.18, hspace=0.47)
years = rmse.columns
for ax, (model, title) in zip(axes.flat, models):
    ax.set_title(title, fontsize=9, loc="left", pad=3)
    ax.set_xlim(2015.82, 2025.18)
    ax.set_ylim(0.21, 0.77)
    ax.set_xticks([2016, 2018, 2020, 2022, 2024])
    ax.set_yticks([0.3, 0.5, 0.7])
    ax.tick_params(length=0, pad=3, colors="#30363b")
    ax.grid(axis="y", linewidth=0.4, color="#d7dce0")
    ax.axvline(2020.5, color="#686e76", lw=0.8, ls=":")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.plot(years, rmse.loc[("no_change", "none")], color="#707070", lw=1,
            ls="--", label="No change")
    for features, label, colour, marker in lines:
        ax.plot(years, rmse.loc[(model, features)], color=colour, marker=marker,
                markersize=2.7, lw=1.2, markeredgewidth=0.0, label=label)

handles, labels = axes[0, 0].get_legend_handles_labels()
handles.append(Line2D([], [], color="#686e76", lw=0.8, ls=":"))
labels.append("Start of test period")
fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4,
           handlelength=2.2, columnspacing=2, handletextpad=0.65, borderaxespad=0)
fig.savefig(HERE / "annual_errors.pdf", metadata={"CreationDate": None})
plt.close(fig)
