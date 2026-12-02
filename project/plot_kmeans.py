"""Figures for the report from kmeans_recommender.py's output.

    .venv/bin/python plot_kmeans.py results/kmeans      # -> results/kmeans/figures/*.png
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

# Same validated palette as the other plot scripts (categorical slots in fixed order)
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("rb", ["#a32c2d", "#ec4647", "#efefef", "#519ced", "#1757ac"])
RULES = {"top_rated": "Top-rated", "popular": "Most popular", "popular_recent": "Popular last year"}
RULES_WRAPPED = ["Top-\nrated", "Most\npopular", "Popular\nlast year"]
SEGMENTS = ["1 review", "2-4 reviews", "5-19 reviews", "20+ reviews"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


def fig_sweep(sweep, best_k, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(a1, "wssse", "WSSSE (lower = tighter; look for the elbow)"),
                           (a2, "silhouette", "Silhouette (higher = better separated)")]:
        ax.plot(sweep.k, sweep[col], "-o", color=S1, ms=6, mec="white", mew=1)
        b = sweep[sweep.k == best_k].iloc[0]
        ax.plot(best_k, b[col], "o", ms=11, mfc="none", mec=TEXT, mew=1.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sweep.k, [str(k) for k in sweep.k])
        ax.minorticks_off()
        ax.set_xlabel("k (number of clusters)")
        ax.set_title(title, loc="left", fontweight="bold")
    a1.set_ylabel("Within-cluster sum of squared errors")
    a2.set_ylabel("Silhouette")
    a2.annotate(f"chosen k = {best_k}", (best_k, sweep[sweep.k == best_k].silhouette.iloc[0]),
                xytext=(8, 8), textcoords="offset points", fontsize=9)
    save(fig, out, "k_sweep.png")


def fig_compare(m, best_k, out, kk=10):
    """Global baseline vs. K-Means cluster version, for each scoring rule and metric."""
    a = m[(m.segment == "all") & (((m.k == 0) & m.method.str.startswith("global_")) |
                                  ((m.k == best_k) & m.method.str.startswith("cluster_")))]
    metrics = [f"precision@{kk}", f"recall@{kk}", f"ndcg@{kk}"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"wspace": 0.35})
    x = np.arange(len(RULES))
    w = 0.38
    for ax, met in zip(axs, metrics):
        for j, (prefix, color, label) in enumerate([("global", S1, "Global baseline"),
                                                    ("cluster", S2, f"K-Means clusters (k={best_k})")]):
            vals = [a[a.method == f"{prefix}_{r}"][met].iloc[0] for r in RULES]
            bars = ax.bar(x + (j - 0.5) * w, vals, w - 0.04, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.1e}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7, color=TEXT)
        ax.set_xticks(x, RULES_WRAPPED)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.set_title(met.replace("@", " @ "), loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="upper left")
    n = int(a.users.iloc[0])
    fig.suptitle(f"Recommendation quality on future (test-period) reviews, {n:,} users", x=0.01, ha="left",
                 fontweight="bold", y=1.03)
    save(fig, out, "ranking_global_vs_cluster.png")


def fig_vs_k(m, out, kk=10):
    met = f"ndcg@{kk}"
    a = m[m.segment == "all"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for (r, label), color in zip(RULES.items(), (S1, S2, S3)):
        c = a[a.method == f"cluster_{r}"].sort_values("k")
        g = a[a.method == f"global_{r}"][met].iloc[0]
        ax.plot(c.k, c[met], "-o", color=color, ms=6, mec="white", mew=1, label=f"{label}: clusters")
        ax.axhline(g, color=color, lw=1.2, ls="--")
        ax.annotate(f"{label}: global", (c.k.max(), g), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_xscale("log", base=2)
    ks = sorted(a[a.k > 0].k.unique())
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel(met.upper().replace("@", " @ "))
    ax.set_title(f"Does more clusters = better recommendations? (dashed: global baseline)",
                 loc="left", fontweight="bold")
    ax.legend(loc="best", fontsize=8)
    save(fig, out, "ndcg_vs_k.png")


def fig_segments(m, best_k, out, kk=10):
    met = f"ndcg@{kk}"
    a = m[m.segment.isin(SEGMENTS)]
    # strongest global baseline vs. strongest cluster method, chosen on the overall NDCG
    allu = m[m.segment == "all"]
    g_best = allu[allu.method.str.startswith("global_")].sort_values(met).iloc[-1].method
    c_best = allu[(allu.k == best_k) & allu.method.str.startswith("cluster_")].sort_values(met).iloc[-1].method
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(SEGMENTS))
    w = 0.38
    for j, (meth, k, color) in enumerate([(g_best, 0, S1), (c_best, best_k, S2)]):
        d = a[(a.method == meth) & (a.k == k)].set_index("segment").reindex(SEGMENTS)
        label = meth.replace("_", " ") + (f" (k={k})" if k else "")
        ax.bar(x + (j - 0.5) * w, d[met], w - 0.04, color=color, label=label)
    users = a[(a.method == g_best) & (a.k == 0)].set_index("segment").reindex(SEGMENTS).users
    ax.set_xticks(x, [f"{s}\n({int(u):,} users)" if pd.notna(u) else s for s, u in zip(SEGMENTS, users)])
    ax.set_ylabel(met.upper().replace("@", " @ "))
    ax.set_xlabel("User's activity in the training period")
    ax.set_title("Who benefits from clustering?", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out, "ndcg_by_user_segment.png")


def fig_profiles(prof, out):
    """Cluster centroids as z-scores vs. the user-weighted average: what makes each cluster different."""
    feats = [c for c in prof.columns if c not in ("cluster", "users", "reviews", "n_train")]
    w = prof.users / prof.users.sum()
    mean = (prof[feats].mul(w, axis=0)).sum()
    sd = np.sqrt(((prof[feats] - mean) ** 2).mul(w, axis=0).sum()).replace(0, 1)
    z = ((prof[feats] - mean) / sd).T
    z.columns = [f"C{int(c)}\n{u / 1e3:,.0f}K" for c, u in zip(prof.cluster, prof.users)]
    lim = 3.0    # cap the colour scale so one extreme cluster doesn't wash out the rest
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(z.columns), 0.28 * len(feats) + 1.5))
    im = ax.imshow(z.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    nice = [("genre: " + f[2:]) if f.startswith("g_") else ("format: " + f[2:]) if f.startswith("f_") else f
            for f in feats]
    ax.set_yticks(range(len(feats)), nice, fontsize=8)
    ax.set_xticks(range(len(z.columns)), z.columns, fontsize=8)
    ax.grid(False)
    ax.set_title("Cluster profiles: how each cluster differs from the average user", loc="left",
                 fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("z-score of cluster mean (0 = average user; capped at ±3)")
    cb.outline.set_visible(False)
    save(fig, out, "cluster_profiles.png")


def fig_rating(rating, out):
    r = rating.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(r) + 1.2))
    bars = ax.barh(r.predictor.str.replace("_", " "), r.rmse, color=S1, height=0.6)
    for b, v in zip(bars, r.rmse):
        ax.annotate(f"{v:.4f}", (v, b.get_y() + b.get_height() / 2), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8)
    lo = r.rmse.min()
    ax.set_xlim(lo * 0.95, r.rmse.max() * 1.02)
    ax.set_xlabel("RMSE on test-period ratings (lower = better; axis does not start at 0)")
    ax.set_title("Rating prediction baselines", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    save(fig, out, "rating_prediction_rmse.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="?", default="results/kmeans")
    a = p.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(a.results, "kmeans_metrics.json")) as f:
        best_k = json.load(f)["best_k_by_silhouette"]
    sweep = pd.read_csv(os.path.join(a.results, "k_sweep.csv"))
    m = pd.read_csv(os.path.join(a.results, "ranking_metrics.csv"))
    fig_sweep(sweep, best_k, out)
    fig_compare(m, best_k, out)
    fig_vs_k(m, out)
    fig_segments(m, best_k, out)
    fig_profiles(pd.read_csv(glob.glob(os.path.join(a.results, f"cluster_profiles_k{best_k}.csv"))[0]), out)
    fig_rating(pd.read_csv(os.path.join(a.results, "rating_metrics.csv")), out)


if __name__ == "__main__":
    main()
