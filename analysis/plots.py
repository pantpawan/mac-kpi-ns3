"""Figure functions used by the analysis scripts."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FIGS, MODELS

S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _finish(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 1))
    fig.savefig(os.path.join(FIGS, name), dpi=300)
    plt.close(fig)


def _bar_labels(ax, bars, fmt="{:.1f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)


def plot_r8(res):
    """res[model]: accuracy (%) for the run-wise split and the three held-out regimes."""
    keys = [("runwise", None, "Run-wise (seed 5)", S1, "o"), ("unseen_nl_mean", "unseen_nl_sd", "Unseen (N, L) pairs", S2, "s"),
            ("unseen_load_mean", "unseen_load_sd", "Unseen load levels", S3, "D"), ("unseen_density", None, "Unseen N \u2208 {45, 50}", INK2, "^")]
    fig, ax = plt.subplots(figsize=(6.6, 3.6)); x = np.arange(len(MODELS))
    for i, (k, sd, lab, c, mk) in enumerate(keys):
        ax.errorbar(x + (i - 1.5) * 0.18, [res[m][k] for m in MODELS], yerr=[res[m][sd] for m in MODELS] if sd else None,
                    fmt=mk, ms=7, color=c, ecolor=c, elinewidth=1.2, capsize=3, mec="white", mew=0.8, label=lab)
    ax.set_xticks(x, MODELS); ax.set_ylabel("Throughput-class accuracy (%)", color=INK2, fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _style(ax); _finish(fig, "figR8_config_heldout.png")


def plot_r9(res):
    """res[model][task] = macro-F1 (0-1); the LR and Majority baselines are plotted too."""
    rows = MODELS + ["LR", "Majority"]; tasks = ["throughput", "collision", "packet_loss"]
    M = np.array([[res[r][t] for t in tasks] for r in rows])
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#eaf2fc", "#9cc3f0", "#257de0", "#0f4a8a"])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 else INK)
    ax.set_xticks(range(3), ["Throughput", "Collision rate", "Packet loss"])
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.set_label("Macro-F1", fontsize=8, color=INK2)
    _finish(fig, "figR9_macro_f1.png")


def plot_r10(res):
    """res = list of {'pair': 'ANN-KNN', 'diff': pp, 'lo': pp, 'hi': pp, 'p_holm': p}"""
    res = sorted(res, key=lambda r: r["diff"])
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    y = np.arange(len(res))
    for i, r in enumerate(res):
        sig = r["p_holm"] < 0.05
        ax.plot([r["lo"], r["hi"]], [i, i], color=S1, lw=2)
        ax.plot(r["diff"], i, "o", ms=7, mfc=S1 if sig else "white", mec=S1, mew=2)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(y, [r["pair"] for r in res])
    ax.set_xlabel("Accuracy difference, percentage points (run-level bootstrap 95% CI)", color=INK2, fontsize=8.5)
    ax.text(0.99, 0.02, "Filled: Holm-adjusted p < 0.05", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    _style(ax); ax.grid(axis="x", color=GRID, lw=0.8); ax.grid(axis="y", visible=False)
    _finish(fig, "figR10_run_bootstrap.png")


def plot_r11(res):
    """res[model] = {'paper': test acc %, 'uniform': test acc %, 'cv_uniform': cv acc %}"""
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    x = np.arange(len(MODELS))
    for i, m in enumerate(MODELS):
        ax.plot([i, i], [res[m]["paper"], res[m]["uniform"]], color=GRID, lw=3, zorder=1)
    ax.plot(x, [res[m]["paper"] for m in MODELS], "o", ms=8, color=S1, label="Manuscript hyperparameters", zorder=2)
    ax.plot(x, [res[m]["uniform"] for m in MODELS], "D", ms=7, color=S2, label="Uniform GroupKFold search", zorder=3)
    ax.set_xticks(x, MODELS); ax.set_ylabel("Test accuracy, throughput (%)", color=INK2, fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    _style(ax); _finish(fig, "figR11_uniform_tuning.png")


def plot_r12(res):
    """res[model] = {'single_ms': median single-sample latency, 'batch_ms': batch-amortised, 'size_kb': model size}"""
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    x = np.arange(len(MODELS)); w = 0.38
    b1 = ax.bar(x - w / 2, [res[m]["batch_ms"] for m in MODELS], w - 0.03, color=S1, label="Batch-amortised")
    b2 = ax.bar(x + w / 2, [res[m]["single_ms"] for m in MODELS], w - 0.03, color=S2, label="Single sample (median)")
    ax.set_yscale("log"); ax.set_xticks(x, MODELS)
    ax.set_ylabel("Inference latency (ms per sample, log)", color=INK2, fontsize=9)
    for b in list(b1) + list(b2):
        ax.annotate(f"{b.get_height():.3g}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(ax); _finish(fig, "figR12_latency.png")
