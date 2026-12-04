"""Side-by-side comparison of every recommender, organised around the project proposal.

The proposal asks for:
  * K-Means++ cluster-based recommendations: "recommend top-rated items from the user's cluster"
  * a comparison against a global / user-average baseline predictor and a simple popularity baseline
  * cluster quality: Silhouette Score and WSSSE
  * recommendation quality: Precision@K and Recall@K
  * (timeline) a baseline rating predictor and an ALS recommendation model
and this script lays the results out in exactly that order. The hybrid K-Means + ALS model is an
extension beyond the proposal and is labelled as such.

Reads the output folders of kmeans_recommender.py, als_recommender.py and hybrid_recommender.py
(any of them may be missing; that part is just left out) and writes to --out:
  comparison.md             all tables below as Markdown, ready to paste into the report
  ranking_comparison.csv    test ranking metrics at --at for every model, all users
  precision_recall_at_k.csv Precision@K / Recall@K for every K the scripts computed
  ranking_by_segment.csv    Precision@K per user-activity segment
  cluster_quality.csv       Silhouette and WSSSE per k (K-Means sweep)
  rating_comparison.csv     RMSE / MAE of every rating predictor
  figures/ranking_comparison.png, figures/precision_by_segment.png, figures/rating_rmse.png

    python compare_results.py                      # results/{kmeans,als,hybrid} -> results/comparison
    python compare_results.py --hybrid results/hybrid_quick --out results/comparison_quick

Only pandas + matplotlib; runs on a laptop from the CSV/JSON files, no Spark.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# same palette / style as plot_kmeans.py
S1, S2, S3, GREY = "#257de0", "#f47230", "#00b894", "#9aa5b1"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FAM_COLOR = {"baseline": GREY, "kmeans": S2, "als": S1, "hybrid": S3}
ROLE = {"baseline": "baseline (proposal)", "kmeans": "K-Means cluster-based (proposal)",
        "als": "ALS (proposal timeline)", "hybrid": "hybrid K-Means + ALS (extension)"}
SEGMENTS = ["1 review", "2-4 reviews", "5-19 reviews", "20+ reviews"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})
RULE_NAMES = {"top_rated": "top-rated items", "popular": "most popular items",
              "popular_recent": "popular in the last year"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kmeans", default="results/kmeans")
    p.add_argument("--als", default="results/als")
    p.add_argument("--hybrid", default="results/hybrid")
    p.add_argument("--out", default="results/comparison")
    p.add_argument("--at", type=int, default=10, help="cut-off K of the ranking metrics shown")
    p.add_argument("--baseline", default="global_popular",
                   help="method the 'vs baseline' column is measured against (the proposal's simple "
                        "popularity baseline; use global_popular_recent for the stronger one)")
    return p.parse_args()


def read_csv(folder, name):
    path = os.path.join(folder, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def read_json(folder, name):
    path = os.path.join(folder, name)
    return json.load(open(path)) if os.path.exists(path) else None


def describe_hybrid(method, k, rule):
    if method.startswith("hybrid_fallback_t"):
        t = method[len("hybrid_fallback_t"):]
        return f"Hybrid: cluster list if < {t} liked titles, else ALS"
    if method.startswith("hybrid_blend_a"):
        return f"Hybrid: rank-fusion blend, weight {method[len('hybrid_blend_a'):]} on ALS"
    return {"als_only": "ALS (hybrid run)",
            "cluster_only": f"K-Means cluster list, k={k}, {RULE_NAMES.get(rule, rule)} (hybrid run)"}[method]


def collect_ranking(args):
    """One frame with every model's test metrics (all segments), labelled for the tables.
    Returns (frame, notes, info) - notes say which settings each row came from."""
    parts, notes = [], []
    km = read_csv(args.kmeans, "ranking_metrics.csv")
    km_info = read_json(args.kmeans, "kmeans_metrics.json") or {}
    hy_info = read_json(args.hybrid, "hybrid_metrics.json") or {}
    als_info = read_json(args.als, "als_metrics.json") or {}
    if km is not None:
        k = int(hy_info.get("k") or km_info.get("best_k_by_silhouette") or km[km.k > 0].k.min())
        base_names = {"top_rated": "Global top-rated items (no personalization)",
                      "popular": "Global popularity, all-time (no personalization)",
                      "popular_recent": "Global popularity, last year (no personalization)"}
        for r in ["popular", "popular_recent", "top_rated"]:
            parts.append(km[km.method == f"global_{r}"].assign(model=base_names[r], family="baseline",
                                                              source="kmeans"))
        for r in ["top_rated", "popular", "popular_recent"]:
            label = f"K-Means cluster list (k={k}): {RULE_NAMES[r]}" + ("  [proposal's method]" if r == "top_rated" else "")
            parts.append(km[(km.method == f"cluster_{r}") & (km.k == k)].assign(
                model=label, family="kmeans", source="kmeans"))
        notes.append(f"Baseline and K-Means rows: kmeans_recommender.py, k={k}. The proposal's method is the "
                     "cluster's top-rated items; the other two list rules are variants.")
    als = read_csv(args.als, "ranking_metrics.csv")
    if als is not None:
        parts.append(als.assign(model="ALS, implicit feedback (als_recommender.py)", family="als", source="als"))
        notes.append(f"ALS row: als_recommender.py, rank={als_info.get('best_rank')}, "
                     f"regParam={als_info.get('best_regParam')} (chosen on a validation period).")
    hy = read_csv(args.hybrid, "ranking_metrics.csv")
    if hy is not None:
        serving = hy_info.get("serving_method")
        rule = hy_info.get("cluster_list", "popular_recent")
        for m in hy.method.unique():
            label = describe_hybrid(m, hy_info.get("k"), rule) + ("  [served by the app]" if m == serving else "")
            fam = "hybrid" if m.startswith("hybrid") else ("als" if m == "als_only" else "kmeans")
            parts.append(hy[hy.method == m].assign(model=label, family=fam, source="hybrid"))
        notes.append(f"Hybrid rows: hybrid_recommender.py, ALS rank={hy_info.get('als_rank')}, "
                     f"k={hy_info.get('k')}; fallback threshold / blend weight chosen on a validation period.")
    if not parts:
        raise SystemExit("no ranking_metrics.csv found in any of the result folders")
    return pd.concat(parts, ignore_index=True), notes, {"kmeans": km_info, "als": als_info, "hybrid": hy_info}


def collect_rating(args):
    parts = []
    km = read_csv(args.kmeans, "rating_metrics.csv")
    if km is not None:
        parts.append(km.assign(rows=km.get("rows", "all test"), source="kmeans"))
    als = read_csv(args.als, "rating_metrics.csv")
    if als is not None:
        parts.append(als.assign(source="als"))
    if not parts:
        return None
    r = pd.concat(parts, ignore_index=True)
    # both scripts compute global_mean / user_item_bias on all test ratings: keep one copy (K-Means')
    r = r.drop_duplicates(["predictor", "rows"], keep="first")
    names = {"global_mean": "Global mean rating  [baseline in the proposal]",
             "user_mean": "User's mean rating  [baseline in the proposal]",
             "item_mean": "Title's mean rating",
             "user_item_bias": "Global mean + user bias + title bias",
             "als_explicit": "Explicit ALS on top of the biases"}
    r["model"] = [names.get(p, p.replace("cluster_item_bias_k", "K-Means cluster + title bias, k="))
                  for p in r.predictor]
    return r


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.3f}%"


def md_table(df, cols, fmt):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|\n"
    return head + "".join("| " + " | ".join(fmt[c](row[c]) if c in fmt else str(row[c]) for c in cols) + " |\n"
                          for _, row in df.iterrows())


def ranking_tables(rank, at, baseline):
    P, R, N, H, C = (f"precision@{at}", f"recall@{at}", f"ndcg@{at}", f"hit@{at}", f"coverage_items@{at}")
    allu = rank[rank.segment == "all"].copy()
    base = allu[allu.method == baseline]
    base_p, base_users = (base[P].iloc[0], base.users.iloc[0]) if len(base) else (np.nan, np.nan)
    # a ratio is only meaningful when numerator and denominator were measured on the same users
    allu["vs_baseline"] = np.where(allu.users == base_users, allu[P] / base_p - 1, np.nan)
    allu = allu.sort_values(P, ascending=False)
    table = allu[["model", "family", "source", "users", P, R, N, H, C, "vs_baseline"]]
    seg = (rank[rank.segment.isin(SEGMENTS)].pivot_table(index="model", columns="segment", values=P)
           .reindex(columns=SEGMENTS).reindex(allu.model))
    return table, seg


def precision_recall_by_k(rank):
    ks = sorted({int(c.split("@")[1]) for c in rank.columns if c.startswith("precision@")})
    allu = rank[rank.segment == "all"]
    out = allu[["model", "users"]].copy()
    for k in ks:
        out[f"P@{k}"], out[f"R@{k}"] = allu[f"precision@{k}"], allu[f"recall@{k}"]
    return out.sort_values(f"P@{ks[len(ks) // 2]}", ascending=False), ks


def fig_ranking(table, at, cut, out):
    t = table.iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(t) + 1.4), sharey=True)
    for ax, col, title in [(axes[0], f"precision@{at}", f"Precision@{at}"), (axes[1], f"recall@{at}", f"Recall@{at}")]:
        vals = t[col] * 100
        bars = ax.barh(t.model, vals, color=[FAM_COLOR[f] for f in t.family], height=0.65)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}%", (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
        sub = "% of recommended titles the user liked" if col.startswith("p") else "% of the user's liked titles found"
        ax.set_title(f"{title} ({sub})", loc="left", fontweight="bold", fontsize=9)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAM_COLOR[f]) for f in FAM_COLOR]
    fig.legend(handles, [ROLE[f] for f in FAM_COLOR], loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Test period (from {cut}): Precision@K and Recall@K, same evaluation rule for every model",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(out, "ranking_comparison.png"))
    plt.close(fig)


def fig_segments(seg, table, at, cut, out):
    pick = table.drop_duplicates("family").model.tolist()      # best model of each family
    s = seg.loc[[m for m in pick if m in seg.index]]
    fam = dict(zip(table.model, table.family))
    x, w = np.arange(len(SEGMENTS)), 0.8 / max(len(s), 1)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (model, row) in enumerate(s.iterrows()):
        ax.bar(x + (i - (len(s) - 1) / 2) * w, row.values * 100, w - 0.03, color=FAM_COLOR[fam[model]], label=model)
    ax.set_xticks(x, [f"{g}\nin training" for g in SEGMENTS])
    ax.set_ylabel(f"Precision@{at} (%)")
    ax.set_title(f"Precision@{at} by how many reviews the user had before {cut} (best model of each kind)",
                 loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.savefig(os.path.join(out, "precision_by_segment.png"))
    plt.close(fig)


def fig_rating(rating, out):
    r = rating[rating.rows == "all test"].sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(r) + 1))
    bars = ax.barh(r.model, r.rmse, color=[S1 if "ALS" in m else GREY for m in r.model], height=0.6)
    for b, v in zip(bars, r.rmse):
        ax.annotate(f"{v:.3f}", (v, b.get_y() + b.get_height() / 2), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set_xlim(min(r.rmse) * 0.95, max(r.rmse) * 1.03)
    ax.set_xlabel("RMSE on all test ratings (stars, lower is better)")
    ax.set_title("Rating prediction", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(out, "rating_rmse.png"))
    plt.close(fig)


def main():
    args = parse_args()
    figs = os.path.join(args.out, "figures")
    os.makedirs(figs, exist_ok=True)
    at = args.at
    rank, notes, info = collect_ranking(args)
    cutoff = next((i["cutoff"] for i in info.values() if i.get("cutoff")), "the cutoff")
    val_start = info["hybrid"].get("validation_start") or info["als"].get("validation_start")
    table, seg = ranking_tables(rank, at, args.baseline)
    pk, ks = precision_recall_by_k(rank)
    P, R, N, H, C = (f"precision@{at}", f"recall@{at}", f"ndcg@{at}", f"hit@{at}", f"coverage_items@{at}")
    table.drop(columns="family").to_csv(os.path.join(args.out, "ranking_comparison.csv"), index=False)
    seg.to_csv(os.path.join(args.out, "ranking_by_segment.csv"))
    pk.to_csv(os.path.join(args.out, "precision_recall_at_k.csv"), index=False)
    fig_ranking(table, at, cutoff, figs)
    fig_segments(seg, table, at, cutoff, figs)

    base_label = {"global_popular": "all-time popularity", "global_popular_recent": "last-year popularity",
                  "global_top_rated": "global top-rated"}.get(args.baseline, args.baseline)
    md = [f"# Recommender comparison (test period from {cutoff}, K={at})\n\n"]
    md.append("## 1. Cluster quality (K-Means++): Silhouette and WSSSE\n\n")
    sweep = read_csv(args.kmeans, "k_sweep.csv")
    if sweep is not None:
        sweep.to_csv(os.path.join(args.out, "cluster_quality.csv"), index=False)
        best = info["kmeans"].get("best_k_by_silhouette")
        used = info["hybrid"].get("k")
        s = sweep.assign(note=[("best Silhouette" if best == k else "") + (", used by the hybrid" if used == k else "")
                               for k in sweep.k]).copy()
        s["note"] = s.note.str.strip(", ")
        cols = [c for c in ["k", "silhouette", "wssse", "iterations", "min_cluster_size", "max_cluster_size", "note"]
                if c in s.columns]
        md.append(md_table(s, cols, {"k": lambda v: str(int(v)), "silhouette": lambda v: f"{v:.3f}",
                                     "wssse": lambda v: f"{v:,.0f}",
                                     **{c: (lambda v: f"{int(v):,}") for c in ["iterations", "min_cluster_size",
                                                                             "max_cluster_size"]}}))
        md.append("\nHigher Silhouette is better; WSSSE always falls as k grows, so look for where it levels off.\n")
    else:
        md.append("_k_sweep.csv not found in the K-Means results folder._\n")

    md.append(f"\n## 2. Recommendation quality: Precision@{at} and Recall@{at}\n\n")
    md.append(md_table(table.rename(columns={"vs_baseline": f"Precision vs {base_label}"}),
                       ["model", "users", P, R, N, H, C, f"Precision vs {base_label}"],
                       {"users": lambda v: f"{int(v):,}", P: pct, R: pct, H: pct, N: lambda v: f"{v:.5f}",
                        C: lambda v: "" if pd.isna(v) else f"{int(v):,}",
                        f"Precision vs {base_label}": lambda v: "n/a (different users)" if pd.isna(v) else f"{v:+.0%}"}))
    users = table.groupby("source").users.first()
    if users.nunique() > 1:
        md.append("\n**Note:** the scripts were run on different numbers of evaluation users ("
                  + ", ".join(f"{s}: {int(u):,}" for s, u in users.items())
                  + "). Rows from different scripts are different random samples, so compare them with care; "
                  "the 'vs baseline' column is left blank where the users differ. Rows from the hybrid run all "
                  "use the same users.\n")
    md.append("\n" + "\n".join(f"- {n}" for n in notes) + "\n")
    md.append("\nRoles: " + "; ".join(f"{ROLE[f]} = {c}" for f, c in
                                      [("baseline", "grey"), ("kmeans", "orange"), ("als", "blue"), ("hybrid", "green")])
              + ".\n")
    md.append("\n### Precision@K and Recall@K for every K\n\n")
    cols = ["model", "users"] + [f"{m}@{k}" for k in ks for m in "PR"]
    md.append(md_table(pk, cols, {"users": lambda v: f"{int(v):,}", **{c: pct for c in cols[2:]}}))
    md.append(f"\n### Precision@{at} by user activity before {cutoff}\n\n")
    md.append(md_table(seg.reset_index(), ["model"] + SEGMENTS, {g: pct for g in SEGMENTS}))

    hy_sweep = read_csv(args.hybrid, "hybrid_sweep.csv")
    if hy_sweep is not None:
        s = hy_sweep.sort_values("ndcg@10", ascending=False).copy()
        s["chosen"] = np.where(s.method == info["hybrid"].get("serving_method"), "served by the app", "")
        md.append(f"\n## Extension: hybrid choices, picked on a validation period (from {val_start})\n\n")
        md.append(md_table(s, ["method", "ndcg@10", "precision@10", "hit@10", "chosen"],
                           {"ndcg@10": lambda v: f"{v:.5f}", "precision@10": pct, "hit@10": pct}))
    als_sweep = read_csv(args.als, "als_sweep.csv")
    if als_sweep is not None:
        md.append(f"\n## ALS: validation sweep over rank and regParam (from {val_start})\n\n")
        md.append(md_table(als_sweep.sort_values("ndcg@10", ascending=False),
                           ["rank", "regParam", "ndcg@10", "precision@10", "hit@10", "seconds"],
                           {"rank": lambda v: str(int(v)), "ndcg@10": lambda v: f"{v:.5f}",
                            "precision@10": pct, "hit@10": pct}))

    rating = collect_rating(args)
    md.append("\n## 3. Rating prediction (RMSE / MAE; lower is better)\n")
    if rating is not None:
        rating[["model", "predictor", "rows", "rmse", "mae", "source"]].to_csv(
            os.path.join(args.out, "rating_comparison.csv"), index=False)
        fig_rating(rating, figs)
        for rows in ["all test", "known user+item"]:
            r = rating[rating.rows == rows].sort_values("rmse")
            if len(r):
                md.append(f"\n### {rows} ratings\n\n")
                md.append(md_table(r, ["model", "rmse", "mae"],
                                   {"rmse": lambda v: f"{v:.4f}", "mae": lambda v: f"{v:.4f}"}))
    else:
        md.append("\n_rating_metrics.csv not found._\n")

    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write("".join(md))
    print("".join(md))
    print(f"\nwrote {args.out}/comparison.md, CSVs and figures/")


if __name__ == "__main__":
    main()
