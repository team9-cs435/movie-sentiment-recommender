"""Figures for the report from the CSV/JSON written by temporal_regression.py.

Needs matplotlib (not in the py313 env); e.g.
    python -m venv --system-site-packages .venv && .venv/bin/pip install matplotlib
    .venv/bin/python plot_temporal.py results/temporal
Writes PNGs into <results dir>/figures/.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

# Validated reference palette (light mode): categorical slots in fixed order
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("rb", ["#a32c2d", "#ec4647", "#efefef", "#519ced", "#1757ac"])
MIN_N = 1000          # same threshold as the yearly trend tests

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def line(ax, x, y, color=S1, label=None, n=None):
    """2px line; points from years with < MIN_N reviews drawn hollow and faint."""
    ax.plot(x, y, color=color, label=label, zorder=2)
    if n is None:
        ax.plot(x, y, "o", ms=4, color=color, mec="white", mew=1, zorder=3)
    else:
        big = n >= MIN_N
        ax.plot(x[big], y[big], "o", ms=4, color=color, mec="white", mew=1, zorder=3)
        ax.plot(x[~big], y[~big], "o", ms=4, mfc="white", mec=color, alpha=0.6, zorder=3)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


def fig_review_year(d, out):
    t = pd.read_csv(f"{d}/by_review_year.csv")
    x, n = t.review_year.to_numpy(), t.n.to_numpy()
    fig, axs = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True, height_ratios=[3, 3, 2])
    line(axs[0], x, t.mean_rating.to_numpy(), n=n)
    axs[0].set_ylabel("Mean rating (stars)")
    axs[0].set_title("Mean star rating by review year", loc="left", fontweight="bold")
    line(axs[1], x, t.mean_rating_minus_item_mean.to_numpy(), n=n)
    axs[1].axhline(0, color=TEXT2, lw=1)
    axs[1].set_ylabel("Rating − item's mean")
    axs[1].set_title("Within-product: rating relative to the same title's average", loc="left",
                     fontweight="bold")
    axs[2].bar(x, n / 1e6, color=S1, width=0.8)
    axs[2].set_ylabel("Reviews (M)")
    axs[2].set_xlabel("Review year")
    axs[0].text(0.99, 0.97, f"hollow points: < {MIN_N:,} reviews", transform=axs[0].transAxes,
                ha="right", va="top", color=TEXT2, fontsize=8)
    save(fig, out, "rating_by_review_year.png")


def fig_star_shares(d, out):
    t = pd.read_csv(f"{d}/by_review_year.csv")
    t = t[t.n >= MIN_N]
    fig, axs = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    for ax, col, title in [(axs[0], "share_5star", "Share of 5★ reviews"),
                           (axs[1], "share_1star", "Share of 1★ reviews")]:
        line(ax, t.review_year.to_numpy(), 100 * t[col].to_numpy())
        ax.set_ylabel("% of reviews")
        ax.set_title(title, loc="left", fontweight="bold")
    axs[1].set_xlabel("Review year")
    save(fig, out, "star_shares_by_review_year.png")


def fig_verified(d, out):
    t = pd.read_csv(f"{d}/by_review_year_verified.csv")
    t = t[t.n >= MIN_N]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for flag, color, label in [(True, S1, "Verified purchase"), (False, S2, "Not verified")]:
        s = t[t.verified_purchase == flag]
        line(ax, s.review_year.to_numpy(), s.mean_rating.to_numpy(), color=color, label=label)
        ax.annotate(label, (s.review_year.iloc[-1], s.mean_rating.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.legend(loc="lower left")
    ax.set_xlabel("Review year")
    ax.set_ylabel("Mean rating (stars)")
    ax.set_title(f"Mean rating by review year, verified vs. not (years ≥ {MIN_N:,} reviews)",
                 loc="left", fontweight="bold")
    save(fig, out, "rating_by_review_year_verified.png")


def fig_item_age(d, out):
    t = pd.read_csv(f"{d}/by_item_age.csv").dropna(subset=["item_age_years"])
    x, n = t.item_age_years.to_numpy(), t.n.to_numpy()
    fig, axs = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    line(axs[0], x, t.mean_rating.to_numpy(), n=n)
    axs[0].set_ylabel("Mean rating (stars)")
    axs[0].set_title("Mean rating by item age at review", loc="left", fontweight="bold")
    line(axs[1], x, t.mean_rating_minus_item_mean.to_numpy(), n=n)
    axs[1].axhline(0, color=TEXT2, lw=1)
    axs[1].set_ylabel("Rating − item's mean")
    axs[1].set_title("Within-product", loc="left", fontweight="bold")
    axs[1].set_xlabel("Years since the item's first Amazon review")
    save(fig, out, "rating_by_item_age.png")


def fig_release(d, out):
    t = pd.read_csv(f"{d}/by_release_year_source.csv")
    t = t[(t.n >= 200) & (t.release_year >= 1930)]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for src, color, label in [("prime_video_year", S1, "Prime Video (original year)"),
                              ("edition_release_date", S2, "Physical media (edition date)")]:
        s = t[t.release_year_source == src]
        if len(s):
            line(ax, s.release_year.to_numpy(), s.mean_rating.to_numpy(), color=color, label=label)
    ax.legend(loc="lower left")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Mean rating (stars)")
    ax.set_title("Mean rating by release year (years with ≥ 200 reviews)", loc="left", fontweight="bold")
    save(fig, out, "rating_by_release_year.png")


def fig_cohort(d, out):
    t = pd.read_csv(f"{d}/cohort_first_x_review_year.csv").dropna(subset=["first_review_year"])
    t = t[t.n >= 200]
    grand = np.average(t.mean_rating, weights=t.n)
    m = t.pivot(index="first_review_year", columns="review_year", values="mean_rating")
    span = np.nanmax(np.abs(m.to_numpy() - grand))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.pcolormesh(m.columns, m.index, m.to_numpy(), cmap=DIVERGING,
                       norm=TwoSlopeNorm(grand, grand - span, grand + span),
                       edgecolors="white", linewidth=0.5, shading="nearest")
    ax.grid(False)
    ax.set_xlabel("Review year")
    ax.set_ylabel("Item's first-review year (cohort)")
    ax.set_title("Mean rating by item cohort and review year (cells ≥ 200 reviews)",
                 loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(f"Mean rating (midpoint = overall {grand:.2f})")
    cb.outline.set_visible(False)
    save(fig, out, "cohort_heatmap.png")


def fig_forest(d, out):
    with open(f"{d}/temporal_metrics.json") as f:
        reg = json.load(f)["regressions"]
    rows = []
    for name, r in reg.items():
        if not r or "coef" not in r:
            continue
        for var, c in r["coef"].items():
            nice = {"t": "review time", "item_age": "item age", "release_age": "release age"}[var]
            rows.append((f"{name}  [{nice}]", 10 * c["slope"], 10 * 1.96 * c["se_cluster"], var))
    rows = rows[::-1]
    colors = {"t": S1, "item_age": S2, "release_age": S3}
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(rows) + 1.2))
    for i, (lab, b, h, var) in enumerate(rows):
        ax.plot([b - h, b + h], [i, i], color=colors[var], lw=2)
        ax.plot(b, i, "o", ms=6, color=colors[var], mec="white", mew=1)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Effect on rating, stars per decade (95% CI, clustered SE)")
    ax.set_title("Regression slopes: negative = harsher", loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=l)
               for c, l in [(S1, "review time"), (S2, "item age"), (S3, "release age")]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.8 / (0.38 * len(rows))), ncol=3)
    save(fig, out, "regression_slopes.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default="results/temporal", help="output dir of temporal_regression.py")
    a = p.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    for f in (fig_review_year, fig_star_shares, fig_verified, fig_item_age, fig_release, fig_cohort, fig_forest):
        f(a.results, out)


if __name__ == "__main__":
    main()
