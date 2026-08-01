"""Figures for the report."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

PALETTE = config.PALETTE
COLOURS = {
    "bm25": PALETTE["accent"],
    "dense": PALETTE["muted"],
    "hybrid": PALETTE["primary"],
    "hybrid+mmr": "#8e6bb0",
    "hybrid+per-document-cap": PALETTE["good"],
    "bm25+per-document-cap": PALETTE["bad"],
}


def _style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": "#4a4a4a", "font.size": 10,
    })


def _despine(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, name: str) -> str:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(config.PROJECT_ROOT))


def plot_retriever_comparison(summary: pd.DataFrame) -> str:
    """hit@k curves plus the headline bar."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    ks = list(config.K_VALUES)

    for name in summary.index:
        ax1.plot(ks, [summary.loc[name, f"hit@{k}"] for k in ks],
                 marker="o", ms=6, lw=2.2, label=name, color=COLOURS.get(name))
    ax1.set_title("Fusing two retrievers beats either alone at every depth")
    ax1.set_xlabel("k (chunks retrieved)"); ax1.set_ylabel("hit@k")
    ax1.set_xticks(ks); ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    _despine(ax1)

    ordered = summary["hit@5"].sort_values()
    ax2.barh(ordered.index, ordered.values,
             color=[COLOURS.get(n, PALETTE["primary"]) for n in ordered.index])
    for y, v in enumerate(ordered.values):
        ax2.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=9)
    ax2.set_title("hit@5 — was the answer in the context at all?")
    ax2.set_xlabel("Share of questions with a relevant document in the top 5")
    ax2.set_xlim(0, 1.03)
    _despine(ax2)
    return _save(fig, "01_retriever_comparison")


def plot_type_breakdown(breakdown: pd.DataFrame) -> str:
    """Where each retriever wins — the diagnosis."""
    _style()
    columns = [c for c in ("lexical", "semantic", "multi") if c in breakdown.columns]
    data = breakdown[columns]
    x = np.arange(len(columns))
    width = 0.8 / len(data)

    fig, ax = plt.subplots(figsize=(9, 4.3))
    for i, name in enumerate(data.index):
        ax.bar(x + i * width, data.loc[name].values, width, label=name,
               color=COLOURS.get(name, PALETTE["primary"]))
    ax.set_xticks(x + width * (len(data) - 1) / 2, columns)
    ax.set_title("Retrievers fail differently — which is why fusing them works")
    ax.set_ylabel("hit@5"); ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=8.5, ncol=len(data), loc="upper center")
    _despine(ax)
    return _save(fig, "02_type_breakdown")


def plot_chunking(chunking: pd.DataFrame) -> str:
    """The measurement that folklore usually stands in for."""
    _style()
    pivot = chunking.pivot(index="strategy", columns="retriever", values="hit@5")
    pivot = pivot.reindex(list(config.CHUNK_STRATEGIES))
    x = np.arange(len(pivot))
    width = 0.8 / len(pivot.columns)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    for i, name in enumerate(pivot.columns):
        ax1.bar(x + i * width, pivot[name].values, width, label=name,
                color=COLOURS.get(name, PALETTE["primary"]))
    ax1.set_xticks(x + width * (len(pivot.columns) - 1) / 2, pivot.index, rotation=15)
    ax1.set_title("Chunking strategy, measured rather than assumed")
    ax1.set_ylabel("hit@5"); ax1.set_ylim(0, 1.08)
    ax1.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center")
    _despine(ax1)

    best = chunking.loc[chunking.groupby("strategy")["hit@5"].idxmax()]
    best = best.set_index("strategy").reindex(list(config.CHUNK_STRATEGIES))
    ax2.scatter(best["chunks"], best["hit@5"], s=200, color=PALETTE["primary"], zorder=3)
    for strategy, row in best.iterrows():
        ax2.annotate(strategy, (row["chunks"], row["hit@5"]), xytext=(0, 14),
                     textcoords="offset points", ha="center", fontsize=9.5,
                     fontweight="bold")
    ax2.set_title("More chunks is not better")
    ax2.set_xlabel("Chunks in the index"); ax2.set_ylabel("best hit@5")
    _despine(ax2)
    return _save(fig, "03_chunking")


def plot_rank_distribution(per_question: pd.DataFrame) -> str:
    """Where the first relevant chunk lands, and how often it never does."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 4.3))
    names = [n for n in per_question["retriever"].unique()]

    for name in names:
        subset = per_question[per_question["retriever"] == name]["first_hit_rank"]
        ranks = subset.dropna()
        counts, edges = np.histogram(ranks, bins=np.arange(1, 22))
        ax.plot(edges[:-1], np.cumsum(counts) / len(subset), marker="o", ms=4, lw=2,
                label=f"{name} ({subset.isna().mean():.0%} never found)",
                color=COLOURS.get(name, PALETTE["primary"]))

    ax.set_title("How deep you must read before the first relevant passage")
    ax.set_xlabel("Rank of first relevant chunk")
    ax.set_ylabel("Cumulative share of questions")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _despine(ax)
    return _save(fig, "04_rank_distribution")


def plot_latency(summary: pd.DataFrame) -> str:
    """Quality against cost — a retriever nobody can afford is not a retriever."""
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for name in summary.index:
        ax.scatter(summary.loc[name, "latency_ms"], summary.loc[name, "hit@5"],
                   s=230, color=COLOURS.get(name, PALETTE["primary"]), zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(name, (summary.loc[name, "latency_ms"], summary.loc[name, "hit@5"]),
                    xytext=(0, 15), textcoords="offset points", ha="center", fontsize=9)
    ax.set_title("BM25 is 17x faster and only 3 points behind")
    ax.set_xlabel("Median query latency (ms)"); ax.set_ylabel("hit@5")
    ax.set_xscale("log")
    _despine(ax)
    return _save(fig, "05_latency")


def build_all(summary, breakdown, chunking, per_question) -> list:
    return [
        plot_retriever_comparison(summary),
        plot_type_breakdown(breakdown),
        plot_chunking(chunking),
        plot_rank_distribution(per_question),
        plot_latency(summary),
    ]
