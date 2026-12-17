"""
Customer Segmentation - K-Means + PCA pipeline.

Run:  python train.py
      python train.py --data data/Mall_Customers.csv --k 5     (force a specific k)

What it does (end to end):
  1. Loads and cleans the customer data
  2. Picks clustering features automatically (numeric columns, excluding IDs)
  3. Scales features, tests k = 2..10 (elbow + silhouette) and picks k
  4. Fits K-Means, names each segment in business terms
  5. Runs PCA for a 2D view of the segments
  6. Saves model, segmented data, plots and an auto-generated business report
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
OUTPUT_DIR = Path("outputs")
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#72B7B2", "#EECA3B", "#9D755D", "#BAB0AC", "#FF9DA6"]


# ----------------------------------------------------------------------------
# 1. LOAD + CLEAN
# ----------------------------------------------------------------------------
def load_and_clean(path: str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at '{path}'. Put the customer CSV in data/ (see README).")
    df = pd.read_csv(path)
    n0 = len(df)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    print(f"Rows loaded: {n0} | after cleaning: {len(df)}")

    id_col = next((c for c in df.columns if c.lower().replace("_", "").replace(" ", "") in {"customerid", "id", "custid"}), None)
    gender_col = next((c for c in df.columns if c.lower() in {"gender", "genre", "sex"}), None)

    # clustering features = numeric columns that are not the ID
    features = [c for c in df.select_dtypes(include="number").columns if c != id_col]
    if len(features) < 2:
        raise ValueError("Need at least 2 numeric columns to cluster. Check your dataset.")
    print(f"ID column: {id_col} | Gender column: {gender_col} | Clustering on: {features}")
    return df, features, id_col, gender_col


def find_col(features, *keywords):
    for c in features:
        if any(k in c.lower() for k in keywords):
            return c
    return None


# ----------------------------------------------------------------------------
# 2. CHOOSE K
# ----------------------------------------------------------------------------
def evaluate_k(X_scaled, k_min=2, k_max=10) -> pd.DataFrame:
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X_scaled)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X_scaled, km.labels_)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 3. NAME + DESCRIBE SEGMENTS
# ----------------------------------------------------------------------------
def level(z: float) -> str:
    return "high" if z > 0.4 else "low" if z < -0.4 else "mid"


SEGMENT_NAMES = {
    ("high", "high"): ("Premium Spenders", "Top-priority group. Reward loyalty, offer early access to new products and VIP perks."),
    ("high", "low"): ("Cautious High-Earners", "Big untapped potential. Use targeted promotions, quality/trust messaging and personalised offers to raise spending."),
    ("low", "high"): ("Enthusiastic Spenders", "Spend beyond their income. Push bundles, instalment plans and loyalty points; watch for churn if prices rise."),
    ("low", "low"): ("Budget-Conscious", "Price sensitive. Use discounts and value packs, but avoid heavy marketing spend."),
    ("mid", "mid"): ("Average Customers", "The stable core. Keep engaged with regular, low-cost campaigns and upsell gradually."),
    ("high", "mid"): ("Comfortable High-Earners", "Room to grow. Introduce premium ranges and cross-sell."),
    ("mid", "high"): ("Active Mid-Income Spenders", "Engaged and valuable. Reward frequency with loyalty tiers."),
    ("mid", "low"): ("Reserved Mid-Income", "Under-engaged. Re-activate with personalised reminders and limited-time offers."),
    ("low", "mid"): ("Modest Regulars", "Steady but price aware. Offer value bundles and seasonal deals."),
}


def name_segments(profile: pd.DataFrame, df: pd.DataFrame, features, inc_col, spend_col, age_col):
    """Return {cluster_id: (name, recommendation)} using z-scores of cluster means vs. overall."""
    names, used = {}, set()
    for cid, row in profile.iterrows():
        z = {f: (row[f] - df[f].mean()) / (df[f].std() or 1) for f in features}
        if inc_col and spend_col:
            key = (level(z[inc_col]), level(z[spend_col]))
            name, rec = SEGMENT_NAMES.get(key, (f"{key[0].title()} income / {key[1]} spend", "Tailor campaigns to this group's profile."))
        else:
            top = max(features, key=lambda f: abs(z[f]))
            name = f"{level(z[top]).title()} {top}"
            rec = "Review this segment's profile and design a targeted campaign."
        if age_col:
            a = level(z[age_col])
            if a != "mid":
                name += " (younger)" if a == "low" else " (older)"
        if name in used:
            name += f" #{cid + 1}"
        used.add(name)
        names[cid] = (name, rec)
    return names


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main(data_path: str, k_forced):
    for d in (MODELS_DIR, REPORTS_DIR, OUTPUT_DIR):
        d.mkdir(exist_ok=True)

    df, features, id_col, gender_col = load_and_clean(data_path)
    inc_col = find_col(features, "income")
    spend_col = find_col(features, "spend")
    age_col = find_col(features, "age")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])

    # ---- choose k ---------------------------------------------------------
    k_table = evaluate_k(X)
    k_table.to_csv(REPORTS_DIR / "k_selection.csv", index=False)
    best_k = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])
    k = k_forced or best_k
    print(f"\nSilhouette-best k = {best_k} | using k = {k}")
    print(k_table.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(k_table["k"], k_table["inertia"], "o-", color="#4C78A8")
    ax[0].axvline(k, ls="--", color="grey")
    ax[0].set(title="Elbow method", xlabel="k (clusters)", ylabel="Inertia (WCSS)")
    ax[1].plot(k_table["k"], k_table["silhouette"], "o-", color="#E45756")
    ax[1].axvline(k, ls="--", color="grey")
    ax[1].set(title="Silhouette score", xlabel="k (clusters)", ylabel="Silhouette")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "elbow_silhouette.png", dpi=150)
    plt.close()

    # ---- fit --------------------------------------------------------------
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    df["cluster"] = km.labels_
    final_sil = silhouette_score(X, km.labels_)

    profile = df.groupby("cluster")[features].mean()
    profile.insert(0, "customers", df["cluster"].value_counts().sort_index())
    profile.insert(1, "share_%", (profile["customers"] / len(df) * 100).round(1))
    if gender_col:
        top_gender = df.groupby("cluster")[gender_col].agg(lambda s: f"{s.value_counts(normalize=True).iloc[0]:.0%} {s.value_counts().index[0]}")
        profile["gender_mix"] = top_gender

    names = name_segments(profile, df, features, inc_col, spend_col, age_col)
    df["segment"] = df["cluster"].map(lambda c: names[c][0])
    profile.insert(0, "segment", [names[c][0] for c in profile.index])
    profile["recommendation"] = [names[c][1] for c in profile.index]

    # ---- PCA --------------------------------------------------------------
    pca = PCA(n_components=2, random_state=SEED)
    pcs = pca.fit_transform(X)
    df["PC1"], df["PC2"] = pcs[:, 0], pcs[:, 1]
    centers_pca = pca.transform(km.cluster_centers_)
    evr = pca.explained_variance_ratio_
    print(f"\nPCA explained variance: PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%} (total {evr.sum():.1%})")

    # ---- plots ------------------------------------------------------------
    plt.figure(figsize=(8, 6))
    for c in range(k):
        m = df["cluster"] == c
        plt.scatter(df.loc[m, "PC1"], df.loc[m, "PC2"], s=35, alpha=0.8, color=PALETTE[c % 10], label=names[c][0])
    plt.scatter(centers_pca[:, 0], centers_pca[:, 1], marker="X", s=220, c="black", label="Centroids")
    plt.title(f"Customer segments in PCA space (explains {evr.sum():.0%} of variance)")
    plt.xlabel(f"PC1 ({evr[0]:.0%})")
    plt.ylabel(f"PC2 ({evr[1]:.0%})")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "segments_pca.png", dpi=150)
    plt.close()

    if inc_col and spend_col:
        plt.figure(figsize=(8, 6))
        for c in range(k):
            m = df["cluster"] == c
            plt.scatter(df.loc[m, inc_col], df.loc[m, spend_col], s=35, alpha=0.8, color=PALETTE[c % 10], label=names[c][0])
        plt.xlabel(inc_col)
        plt.ylabel(spend_col)
        plt.title(f"{inc_col} vs {spend_col} by segment")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "income_vs_spending.png", dpi=150)
        plt.close()

    sizes = profile.set_index("segment")["customers"]
    plt.figure(figsize=(8, 4.5))
    plt.barh(sizes.index, sizes.values, color=[PALETTE[i % 10] for i in range(len(sizes))])
    plt.title("Segment sizes")
    plt.xlabel("Customers")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "segment_sizes.png", dpi=150)
    plt.close()

    # ---- save -------------------------------------------------------------
    df.to_csv(OUTPUT_DIR / "customers_segmented.csv", index=False)
    profile.to_csv(OUTPUT_DIR / "segment_profiles.csv")
    bundle = {
        "scaler": scaler,
        "kmeans": km,
        "pca": pca,
        "features": features,
        "names": {int(c): names[c][0] for c in names},
        "recommendations": {int(c): names[c][1] for c in names},
        "feature_stats": df[features].describe().loc[["min", "50%", "max"]].to_dict(),
        "silhouette": float(final_sil),
        "k": int(k),
        "explained_variance": evr.tolist(),
    }
    joblib.dump(bundle, MODELS_DIR / "segmentation_model.joblib")

    write_report(df, profile, features, k, final_sil, evr, k_table, best_k, inc_col, spend_col)
    print("\nSaved: models/segmentation_model.joblib, outputs/*.csv, reports/*")
    print("\n=== SEGMENT PROFILES ===")
    print(profile.drop(columns=["recommendation"]).round(1).to_string())


def write_report(df, profile, features, k, sil, evr, k_table, best_k, inc_col, spend_col):
    lines = [
        "# Business Report - Customer Segmentation",
        "",
        "## 1. Objective",
        "Group customers into distinct segments so marketing, pricing and retention efforts can be targeted instead of one-size-fits-all.",
        "",
        "## 2. Data & method",
        f"- Customers analysed: **{len(df)}**",
        f"- Features used for clustering: **{', '.join(features)}** (standardised with z-scores so no feature dominates)",
        f"- Number of clusters chosen with the elbow method and silhouette score: silhouette peaked at k = **{best_k}**; final model uses **k = {k}** (silhouette = **{sil:.2f}**)",
        f"- PCA reduces the features to 2 dimensions for visualisation; the two components explain **{evr.sum():.0%}** of the variance.",
        "",
        "## 3. Segments",
        "",
    ]
    for cid, r in profile.iterrows():
        feats = "; ".join(f"{f}: {r[f]:.1f}" for f in features)
        lines += [
            f"### {r['segment']}  ({int(r['customers'])} customers, {r['share_%']}%)",
            f"- Profile (average): {feats}",
            f"- **Recommended action:** {r['recommendation']}",
            "",
        ]
    if inc_col and spend_col:
        top = profile.sort_values(spend_col, ascending=False).iloc[0]
        lines += [
            "## 4. Key insights",
            f"- The highest-spending segment is **{top['segment']}** ({top['share_%']}% of customers, average {spend_col} {top[spend_col]:.1f}).",
            f"- Income alone does not predict spending: several segments share similar {inc_col} but differ sharply in {spend_col}, which is why behaviour-based segments beat income brackets.",
            "- Prioritise retention for the top spending segment, and growth campaigns for the high-income / low-spend segment.",
            "",
        ]
    lines += [
        "## 5. Limitations & next steps",
        "- K-Means assumes roughly spherical clusters and is sensitive to scaling and outliers.",
        "- Segments are a snapshot; re-run periodically as customer behaviour changes.",
        "- Next steps: add purchase-frequency and recency features (RFM), test other algorithms (hierarchical, DBSCAN), and A/B test the recommended campaigns.",
        "",
        "Plots: `reports/elbow_silhouette.png`, `reports/segments_pca.png`, `reports/income_vs_spending.png`, `reports/segment_sizes.png`.",
    ]
    (REPORTS_DIR / "business_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/customers_synthetic.csv")
    parser.add_argument("--k", type=int, default=None, help="force the number of clusters")
    args = parser.parse_args()
    main(args.data, args.k)
