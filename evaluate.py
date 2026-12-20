"""
Chronological train-test evaluation of all four recommendation methods.

Evaluates:
1. Popularity Baseline
2. Collaborative Filtering (Item-Based Cosine Similarity)
3. Content-Based Filtering (TF-IDF + Cosine Similarity)
4. Hybrid Recommender (60% Collaborative + 40% Content-Based)

Metrics:
- Precision@5 = (number of relevant recommended products in top 5) / 5
- Recall@5 = (number of relevant recommended products in top 5) / (total relevant held-out products)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recommender import (
    build_interaction_matrix,
    build_tfidf_matrix,
    compute_item_similarity,
    load_data,
    recommend_collaborative,
    recommend_content_based,
    recommend_hybrid,
    recommend_popular,
)


def split_train_test_chronological(interactions_df, train_ratio=0.8):
    """Split each customer's interactions chronologically into 80% train and 20% test."""
    train_parts = []
    test_parts = []

    for user_id, group in interactions_df.groupby("user_id"):
        # Sort by time; put view (weight 1) before purchase (weight 3) if timestamps match
        user_sorted = group.sort_values(by=["timestamp", "interaction_weight"])
        n_rows = len(user_sorted)

        if n_rows < 2:
            train_parts.append(user_sorted)
            continue

        split_idx = int(n_rows * train_ratio)
        split_idx = max(1, min(split_idx, n_rows - 1))

        train_parts.append(user_sorted.iloc[:split_idx])
        test_parts.append(user_sorted.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame(columns=interactions_df.columns)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=interactions_df.columns)
    return train_df, test_df


def precision_at_k(recommended_ids, relevant_ids, k=5):
    """Compute Precision@K: fraction of the top-K slots that are relevant."""
    if k <= 0:
        return 0.0
    top_k = list(recommended_ids)[:k]
    hits = len(set(top_k) & set(relevant_ids))
    return hits / float(k)


def recall_at_k(recommended_ids, relevant_ids, k=5):
    """Compute Recall@K: fraction of relevant held-out products found in top-K."""
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return 0.0
    top_k = list(recommended_ids)[:k]
    hits = len(set(top_k) & relevant_set)
    return hits / float(len(relevant_set))


def evaluate_models(products_df, interactions_df, k=5, train_ratio=0.8):
    """Run leak-free chronological evaluation for all four models."""
    train_df, test_df = split_train_test_chronological(interactions_df, train_ratio=train_ratio)

    # Fit all models using training interactions only to prevent data leakage
    all_product_ids = products_df["product_id"].tolist()
    train_matrix = build_interaction_matrix(train_df, all_product_ids=all_product_ids)
    item_sim_df = compute_item_similarity(train_matrix)
    _, tfidf_matrix = build_tfidf_matrix(products_df)

    all_users = sorted(interactions_df["user_id"].unique().tolist())
    eligible_users = {}
    excluded_no_unseen_purchase = 0
    excluded_no_train = 0

    for user_id in all_users:
        train_seen = set(train_df[train_df["user_id"] == user_id]["product_id"])
        if not train_seen:
            excluded_no_train += 1
            continue

        user_test = test_df[test_df["user_id"] == user_id]
        test_purchases = set(
            user_test[user_test["interaction_type"] == "purchase"]["product_id"]
        )
        # Relevant items are held-out purchases that were never seen in training
        relevant = test_purchases - train_seen

        if not relevant:
            excluded_no_unseen_purchase += 1
            continue

        eligible_users[user_id] = (train_seen, relevant)

    model_names = [
        "Popularity Baseline",
        "Collaborative Filtering",
        "Content-Based Filtering",
        "Hybrid (60% CF + 40% CB)",
    ]
    precisions = {name: [] for name in model_names}
    recalls = {name: [] for name in model_names}

    for user_id, (train_seen, relevant) in eligible_users.items():
        pop_recs = recommend_popular(
            products_df, train_df, top_n=k, exclude_product_ids=train_seen
        )["product_id"].tolist()

        cf_recs = recommend_collaborative(
            user_id, products_df, train_matrix, item_sim_df, top_n=k, exclude_seen=True
        )["product_id"].tolist()

        cb_recs = recommend_content_based(
            user_id, products_df, train_df, tfidf_matrix, top_n=k, exclude_seen=True
        )["product_id"].tolist()

        hybrid_recs = recommend_hybrid(
            user_id,
            products_df,
            train_df,
            train_matrix,
            item_sim_df,
            tfidf_matrix,
            top_n=k,
            cf_weight=0.6,
            cb_weight=0.4,
            exclude_seen=True,
        )["product_id"].tolist()

        recs_by_model = {
            "Popularity Baseline": pop_recs,
            "Collaborative Filtering": cf_recs,
            "Content-Based Filtering": cb_recs,
            "Hybrid (60% CF + 40% CB)": hybrid_recs,
        }

        for name, rec_ids in recs_by_model.items():
            precisions[name].append(precision_at_k(rec_ids, relevant, k=k))
            recalls[name].append(recall_at_k(rec_ids, relevant, k=k))

    total_customers = len(all_users)
    num_eligible = len(eligible_users)
    num_excluded = total_customers - num_eligible
    avg_relevant = (
        float(np.mean([len(rel) for _, rel in eligible_users.values()]))
        if num_eligible > 0
        else 0.0
    )

    rows = []
    for name in model_names:
        rows.append(
            {
                "model": name,
                "precision_at_5": round(float(np.mean(precisions[name])), 4) if num_eligible else 0.0,
                "recall_at_5": round(float(np.mean(recalls[name])), 4) if num_eligible else 0.0,
                "eligible_customers": num_eligible,
                "excluded_customers": num_excluded,
                "total_customers": total_customers,
                "avg_relevant_items": round(avg_relevant, 2),
            }
        )

    results_df = pd.DataFrame(rows)
    summary_info = {
        "total_customers": total_customers,
        "eligible_customers": num_eligible,
        "excluded_customers": num_excluded,
        "excluded_no_train": excluded_no_train,
        "excluded_no_unseen_purchase": excluded_no_unseen_purchase,
        "train_interactions": len(train_df),
        "test_interactions": len(test_df),
        "avg_relevant_items": round(avg_relevant, 2),
    }
    return results_df, summary_info


def save_comparison_chart(results_df, output_path):
    """Save a clean grouped bar chart comparing Precision@5 and Recall@5."""
    models = results_df["model"].tolist()
    short_labels = [
        "Popularity\nBaseline",
        "Collaborative\nFiltering",
        "Content-Based\nFiltering",
        "Hybrid\n(60% CF / 40% CB)",
    ]
    p_scores = results_df["precision_at_5"].tolist()
    r_scores = results_df["recall_at_5"].tolist()

    x = np.arange(len(models))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars1 = ax.bar(x - width / 2, p_scores, width, label="Precision@5", color="#2B4C7E", edgecolor="black", linewidth=0.6)
    bars2 = ax.bar(x + width / 2, r_scores, width, label="Recall@5", color="#7A9CC6", edgecolor="black", linewidth=0.6)

    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Recommendation Model Comparison (Precision@5 and Recall@5)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10)
    max_val = max(p_scores + r_scores + [0.1])
    ax.set_ylim(0, max_val * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#888888")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=10)

    for bar in bars1:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max_val * 0.02,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    for bar in bars2:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max_val * 0.02,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)

    products_df, interactions_df = load_data(base_dir / "data")
    results_df, info = evaluate_models(products_df, interactions_df, k=5, train_ratio=0.8)

    csv_path = results_dir / "evaluation_results.csv"
    chart_path = results_dir / "comparison_chart.png"

    results_df.to_csv(csv_path, index=False)
    save_comparison_chart(results_df, chart_path)

    print("Evaluation completed successfully (80/20 chronological split, K=5).")
    print(f"Total customers: {info['total_customers']}")
    print(f"Eligible customers evaluated: {info['eligible_customers']}")
    print(
        f"Excluded customers: {info['excluded_customers']} "
        f"(no training history: {info['excluded_no_train']}, "
        f"no unseen purchases in test split: {info['excluded_no_unseen_purchase']})"
    )
    print(f"Train interactions: {info['train_interactions']}, Test interactions: {info['test_interactions']}")
    print(f"Average relevant held-out purchases per evaluated customer: {info['avg_relevant_items']}")
    print()
    print(results_df[["model", "precision_at_5", "recall_at_5"]].to_string(index=False))
    print()
    print(f"Saved results to: {csv_path}")
    print(f"Saved chart to: {chart_path}")


if __name__ == "__main__":
    main()
