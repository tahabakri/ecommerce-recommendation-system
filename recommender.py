"""
Core recommendation functions for the E-Commerce Recommendation System.

Implements:
1. Weighted user-product interaction matrix (view = 1, purchase = 3)
2. Item-based collaborative filtering using cosine similarity
3. Content-based filtering using TF-IDF and cosine similarity
4. Hybrid recommender (60% collaborative + 40% content-based)
5. Cold-start recommendations using popularity, preferred categories, and live interactions
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


RESULT_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "brand",
    "price_gel",
    "description",
    "score",
    "reason",
]


def load_data(data_dir=None):
    """Load products.csv and interactions.csv from the data folder."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / "data"
    else:
        data_dir = Path(data_dir)

    products_df = pd.read_csv(data_dir / "products.csv")
    interactions_df = pd.read_csv(data_dir / "interactions.csv")
    interactions_df["timestamp"] = pd.to_datetime(interactions_df["timestamp"])
    return products_df, interactions_df


def build_interaction_matrix(interactions_df, all_product_ids=None):
    """Create a user-product matrix by summing weighted views (1) and purchases (3)."""
    if interactions_df.empty:
        cols = list(all_product_ids) if all_product_ids is not None else []
        return pd.DataFrame(columns=cols, dtype=float)

    matrix = interactions_df.pivot_table(
        index="user_id",
        columns="product_id",
        values="interaction_weight",
        aggfunc="sum",
        fill_value=0,
    )

    if all_product_ids is not None:
        matrix = matrix.reindex(columns=all_product_ids, fill_value=0)

    return matrix.astype(float)


def compute_item_similarity(user_item_matrix):
    """Compute item-to-item cosine similarity from the user-product matrix."""
    if user_item_matrix.empty or user_item_matrix.shape[1] == 0:
        return pd.DataFrame()

    # Transpose so each row is a product and each column is a customer
    item_matrix = user_item_matrix.T.values
    sim_values = cosine_similarity(item_matrix)

    # Set self-similarity to 0 so a product does not score itself
    np.fill_diagonal(sim_values, 0.0)

    product_ids = user_item_matrix.columns
    return pd.DataFrame(sim_values, index=product_ids, columns=product_ids)


def get_collaborative_scores(
    user_id, user_item_matrix, item_similarity_df, exclude_seen=True
):
    """Calculate item-based collaborative filtering scores for a customer."""
    if user_item_matrix.empty or user_id not in user_item_matrix.index:
        return pd.Series(dtype=float)

    user_weights = user_item_matrix.loc[user_id]
    seen_products = user_weights[user_weights > 0].index.tolist()
    if not seen_products:
        return pd.Series(dtype=float)

    # Score each candidate product as the weighted sum of similarities to seen products
    scores = item_similarity_df.dot(user_weights)

    if exclude_seen:
        scores = scores.drop(index=seen_products, errors="ignore")

    return scores.sort_values(ascending=False)


def _format_recommendations(products_df, scores_series, reasons_map, top_n=5):
    """Attach product details and reasons to top-scoring product IDs."""
    if scores_series.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    positive_scores = scores_series[scores_series > 0].head(top_n)
    if positive_scores.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    product_lookup = products_df.set_index("product_id")
    rows = []
    for pid, score in positive_scores.items():
        if pid not in product_lookup.index:
            continue
        item = product_lookup.loc[pid]
        rows.append(
            {
                "product_id": pid,
                "product_name": item["product_name"],
                "category": item["category"],
                "brand": item["brand"],
                "price_gel": item["price_gel"],
                "description": item["description"],
                "score": round(float(score), 4),
                "reason": reasons_map.get(pid, "Recommended based on your activity."),
            }
        )

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def _collaborative_reasons(
    candidate_ids, user_weights, item_similarity_df, products_df
):
    """Build simple text explanations showing which past item drove each CF match."""
    name_map = dict(zip(products_df["product_id"], products_df["product_name"]))
    seen_weights = user_weights[user_weights > 0]
    reasons = {}

    for pid in candidate_ids:
        contributions = item_similarity_df.loc[pid, seen_weights.index] * seen_weights
        best_seen = contributions.idxmax()
        best_name = name_map.get(best_seen, best_seen)
        reasons[pid] = (
            f"Customers with similar browsing and purchase habits to '{best_name}' "
            f"also showed interest in this product."
        )
    return reasons


def recommend_collaborative(
    user_id, products_df, user_item_matrix, item_similarity_df, top_n=5, exclude_seen=True
):
    """Return top-N item-based collaborative filtering recommendations."""
    scores = get_collaborative_scores(
        user_id, user_item_matrix, item_similarity_df, exclude_seen=exclude_seen
    )
    top_ids = scores[scores > 0].head(top_n).index.tolist()
    if not top_ids:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    user_weights = user_item_matrix.loc[user_id]
    reasons = _collaborative_reasons(top_ids, user_weights, item_similarity_df, products_df)
    return _format_recommendations(products_df, scores, reasons, top_n=top_n)


def build_tfidf_matrix(products_df):
    """Convert product name, category, brand, and description into TF-IDF vectors."""
    combined_text = (
        products_df["product_name"].fillna("")
        + " "
        + products_df["category"].fillna("")
        + " "
        + products_df["brand"].fillna("")
        + " "
        + products_df["description"].fillna("")
    )
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(combined_text)
    return vectorizer, tfidf_matrix


def _get_content_scores_from_weights(
    user_weights, products_df, tfidf_matrix, exclude_seen=True
):
    """Calculate content similarity between a weighted user profile and all products."""
    if user_weights.empty:
        return pd.Series(dtype=float)

    pid_to_idx = {pid: i for i, pid in enumerate(products_df["product_id"])}
    valid_pids = [pid for pid in user_weights.index if pid in pid_to_idx and user_weights[pid] > 0]
    if not valid_pids:
        return pd.Series(dtype=float)

    indices = [pid_to_idx[pid] for pid in valid_pids]
    weights = np.array([user_weights[pid] for pid in valid_pids], dtype=float)

    # Weighted average of TF-IDF vectors (purchases have weight 3, views have weight 1)
    profile = tfidf_matrix[indices].T.dot(weights)
    profile = np.asarray(profile, dtype=float).ravel().reshape(1, -1)
    profile = profile / weights.sum()

    similarities = cosine_similarity(profile, tfidf_matrix).flatten()
    scores = pd.Series(similarities, index=products_df["product_id"])

    if exclude_seen:
        scores = scores.drop(index=valid_pids, errors="ignore")

    return scores.sort_values(ascending=False)


def get_content_scores(
    user_id, products_df, interactions_df, tfidf_matrix, exclude_seen=True
):
    """Calculate content-based recommendation scores independently of CF."""
    if interactions_df.empty:
        return pd.Series(dtype=float)

    user_data = interactions_df[interactions_df["user_id"] == user_id]
    if user_data.empty:
        return pd.Series(dtype=float)

    user_weights = user_data.groupby("product_id")["interaction_weight"].sum()
    return _get_content_scores_from_weights(
        user_weights, products_df, tfidf_matrix, exclude_seen=exclude_seen
    )


def _content_reasons(candidate_ids, seen_pids, products_df, tfidf_matrix):
    """Build simple text explanations showing the closest matching product description."""
    pid_to_idx = {pid: i for i, pid in enumerate(products_df["product_id"])}
    name_map = dict(zip(products_df["product_id"], products_df["product_name"]))
    valid_seen = [pid for pid in seen_pids if pid in pid_to_idx]
    seen_indices = [pid_to_idx[pid] for pid in valid_seen]

    reasons = {}
    for pid in candidate_ids:
        if pid not in pid_to_idx or not seen_indices:
            reasons[pid] = "Matches product features and descriptions from your history."
            continue
        cand_vec = tfidf_matrix[pid_to_idx[pid]]
        sims = cosine_similarity(cand_vec, tfidf_matrix[seen_indices]).flatten()
        best_seen = valid_seen[int(np.argmax(sims))]
        best_name = name_map.get(best_seen, best_seen)
        reasons[pid] = (
            f"Matches the product category, brand, and description keywords of '{best_name}'."
        )
    return reasons


def recommend_content_based(
    user_id, products_df, interactions_df, tfidf_matrix, top_n=5, exclude_seen=True
):
    """Return top-N content-based recommendations from product descriptions."""
    scores = get_content_scores(
        user_id, products_df, interactions_df, tfidf_matrix, exclude_seen=exclude_seen
    )
    top_ids = scores[scores > 0].head(top_n).index.tolist()
    if not top_ids:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    user_data = interactions_df[interactions_df["user_id"] == user_id]
    seen_pids = user_data["product_id"].unique().tolist()
    reasons = _content_reasons(top_ids, seen_pids, products_df, tfidf_matrix)
    return _format_recommendations(products_df, scores, reasons, top_n=top_n)


def normalize_scores(scores):
    """Normalize a Series of scores to the [0, 1] range using min-max scaling."""
    if scores.empty:
        return scores.copy()

    min_val = float(scores.min())
    max_val = float(scores.max())

    if max_val == min_val:
        if max_val > 0:
            return pd.Series(1.0, index=scores.index)
        return pd.Series(0.0, index=scores.index)

    return (scores - min_val) / (max_val - min_val)


def get_hybrid_scores(
    user_id,
    products_df,
    interactions_df,
    user_item_matrix,
    item_similarity_df,
    tfidf_matrix,
    cf_weight=0.6,
    cb_weight=0.4,
    exclude_seen=True,
):
    """Combine normalized collaborative (60%) and content-based (40%) scores."""
    cf_scores = get_collaborative_scores(
        user_id, user_item_matrix, item_similarity_df, exclude_seen=exclude_seen
    )
    cb_scores = get_content_scores(
        user_id, products_df, interactions_df, tfidf_matrix, exclude_seen=exclude_seen
    )

    cf_valid = (not cf_scores.empty) and (float(cf_scores.max()) > 0)
    cb_valid = (not cb_scores.empty) and (float(cb_scores.max()) > 0)

    if not cf_valid and not cb_valid:
        empty = pd.Series(dtype=float)
        return empty, empty, empty

    # Fallback cleanly when only one method has useful signal
    if cf_valid and not cb_valid:
        cf_norm = normalize_scores(cf_scores)
        cb_norm = pd.Series(0.0, index=cf_norm.index)
        return cf_norm.sort_values(ascending=False), cf_norm, cb_norm

    if cb_valid and not cf_valid:
        cb_norm = normalize_scores(cb_scores)
        cf_norm = pd.Series(0.0, index=cb_norm.index)
        return cb_norm.sort_values(ascending=False), cf_norm, cb_norm

    # Align both score series on the same candidate products before normalizing
    common_index = cf_scores.index.union(cb_scores.index)
    cf_aligned = cf_scores.reindex(common_index, fill_value=0.0)
    cb_aligned = cb_scores.reindex(common_index, fill_value=0.0)

    cf_norm = normalize_scores(cf_aligned)
    cb_norm = normalize_scores(cb_aligned)

    # Weighted hybrid combination: default 0.6 * collaborative + 0.4 * content
    hybrid = cf_weight * cf_norm + cb_weight * cb_norm
    return hybrid.sort_values(ascending=False), cf_norm, cb_norm


def recommend_hybrid(
    user_id,
    products_df,
    interactions_df,
    user_item_matrix,
    item_similarity_df,
    tfidf_matrix,
    top_n=5,
    cf_weight=0.6,
    cb_weight=0.4,
    exclude_seen=True,
):
    """Return top-N hybrid recommendations combining collaborative and content scores."""
    hybrid_scores, cf_norm, cb_norm = get_hybrid_scores(
        user_id,
        products_df,
        interactions_df,
        user_item_matrix,
        item_similarity_df,
        tfidf_matrix,
        cf_weight=cf_weight,
        cb_weight=cb_weight,
        exclude_seen=exclude_seen,
    )
    top_ids = hybrid_scores[hybrid_scores > 0].head(top_n).index.tolist()
    if not top_ids:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    reasons = {}
    for pid in top_ids:
        cf_val = float(cf_norm.get(pid, 0.0))
        cb_val = float(cb_norm.get(pid, 0.0))
        reasons[pid] = (
            f"Combines collaborative score ({cf_val:.2f}) and content similarity ({cb_val:.2f}) "
            f"using {int(cf_weight * 100)}% / {int(cb_weight * 100)}% weights."
        )
    return _format_recommendations(products_df, hybrid_scores, reasons, top_n=top_n)


def recommend_popular(
    products_df, interactions_df, top_n=5, categories=None, exclude_product_ids=None
):
    """Recommend popular products calculated from weighted views and purchases."""
    if interactions_df.empty:
        pop_scores = pd.Series(0.0, index=products_df["product_id"])
    else:
        pop_scores = interactions_df.groupby("product_id")["interaction_weight"].sum()
        pop_scores = pop_scores.reindex(products_df["product_id"], fill_value=0.0)

    candidates = products_df.copy()
    candidates["score"] = candidates["product_id"].map(pop_scores).astype(float)

    if exclude_product_ids:
        candidates = candidates[~candidates["product_id"].isin(exclude_product_ids)]

    if categories:
        filtered = candidates[candidates["category"].isin(categories)]
        filtered = filtered.sort_values(by=["score", "product_id"], ascending=[False, True])
        if len(filtered) >= top_n:
            selected = filtered.head(top_n).copy()
        else:
            # Fill any remaining slots with overall popular items if selected categories have < top_n items
            remaining = candidates[~candidates["product_id"].isin(filtered["product_id"])]
            remaining = remaining.sort_values(by=["score", "product_id"], ascending=[False, True])
            selected = pd.concat([filtered, remaining]).head(top_n).copy()
    else:
        selected = candidates.sort_values(
            by=["score", "product_id"], ascending=[False, True]
        ).head(top_n).copy()

    if selected.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    reasons = []
    for _, row in selected.iterrows():
        if categories and row["category"] in categories:
            reasons.append(
                f"Popular in your selected category '{row['category']}' "
                f"(weighted popularity score: {int(row['score'])})."
            )
        else:
            reasons.append(
                f"Popular across the store based on customer views and purchases "
                f"(weighted score: {int(row['score'])})."
            )

    selected["reason"] = reasons
    return selected[RESULT_COLUMNS].reset_index(drop=True)


def recommend_for_new_customer(
    products_df,
    base_interactions_df,
    new_user_interactions_df=None,
    selected_categories=None,
    item_similarity_df=None,
    tfidf_matrix=None,
    top_n=5,
):
    """
    Handle the cold-start problem for a brand-new customer:
    - No interactions yet: return popular products (filtered by preferred categories if chosen).
    - After interactions: combine item-based CF + content-based similarity + category preference.
    """
    has_interactions = (
        new_user_interactions_df is not None and not new_user_interactions_df.empty
    )

    if not has_interactions:
        return recommend_popular(
            products_df,
            base_interactions_df,
            top_n=top_n,
            categories=selected_categories,
        )

    user_weights = new_user_interactions_df.groupby("product_id")["interaction_weight"].sum()
    seen_ids = user_weights[user_weights > 0].index.tolist()

    # Content-based scores from the new customer's live interactions
    cb_scores = pd.Series(dtype=float)
    if tfidf_matrix is not None:
        cb_scores = _get_content_scores_from_weights(
            user_weights, products_df, tfidf_matrix, exclude_seen=True
        )

    # Item-based collaborative scores using the precomputed item similarity matrix
    cf_scores = pd.Series(dtype=float)
    if item_similarity_df is not None and not item_similarity_df.empty:
        aligned_weights = user_weights.reindex(item_similarity_df.columns, fill_value=0.0)
        cf_scores = item_similarity_df.dot(aligned_weights)
        cf_scores = cf_scores.drop(index=seen_ids, errors="ignore")

    cf_valid = (not cf_scores.empty) and (float(cf_scores.max()) > 0)
    cb_valid = (not cb_scores.empty) and (float(cb_scores.max()) > 0)

    if not cf_valid and not cb_valid:
        return recommend_popular(
            products_df,
            base_interactions_df,
            top_n=top_n,
            categories=selected_categories,
            exclude_product_ids=seen_ids,
        )

    candidate_ids = [pid for pid in products_df["product_id"] if pid not in seen_ids]
    cf_norm = (
        normalize_scores(cf_scores.reindex(candidate_ids, fill_value=0.0))
        if cf_valid
        else pd.Series(0.0, index=candidate_ids)
    )
    cb_norm = (
        normalize_scores(cb_scores.reindex(candidate_ids, fill_value=0.0))
        if cb_valid
        else pd.Series(0.0, index=candidate_ids)
    )

    if cf_valid and cb_valid:
        combined = 0.6 * cf_norm + 0.4 * cb_norm
    elif cf_valid:
        combined = cf_norm
    else:
        combined = cb_norm

    # Give a modest boost to products in the customer's chosen categories
    category_map = dict(zip(products_df["product_id"], products_df["category"]))
    if selected_categories:
        boost = pd.Series(
            [0.15 if category_map.get(pid) in selected_categories else 0.0 for pid in combined.index],
            index=combined.index,
        )
        combined = combined + boost

    combined = combined.sort_values(ascending=False)
    top_ids = combined[combined > 0].head(top_n).index.tolist()

    reasons = {}
    for pid in top_ids:
        cat = category_map.get(pid, "")
        if selected_categories and cat in selected_categories:
            reasons[pid] = (
                f"Updated from your recent interactions and your selected '{cat}' interest."
            )
        else:
            reasons[pid] = (
                "Updated based on products you just viewed or purchased "
                "(combining item similarity and product descriptions)."
            )

    return _format_recommendations(products_df, combined, reasons, top_n=top_n)


def get_customer_history(user_id, products_df, interactions_df):
    """Return summary data for a customer's views, purchases, and top categories."""
    user_data = interactions_df[interactions_df["user_id"] == user_id].copy()
    if user_data.empty:
        return {
            "total_interactions": 0,
            "total_views": 0,
            "total_purchases": 0,
            "top_categories": [],
            "viewed_df": pd.DataFrame(),
            "purchased_df": pd.DataFrame(),
        }

    merged = user_data.merge(products_df, on="product_id", how="left")
    merged = merged.sort_values(by="timestamp", ascending=False)

    viewed_df = merged[merged["interaction_type"] == "view"].copy()
    purchased_df = merged[merged["interaction_type"] == "purchase"].copy()

    cat_weights = (
        merged.groupby("category")["interaction_weight"]
        .sum()
        .sort_values(ascending=False)
    )
    top_categories = cat_weights.head(3).index.tolist()

    return {
        "total_interactions": len(merged),
        "total_views": len(viewed_df),
        "total_purchases": len(purchased_df),
        "top_categories": top_categories,
        "viewed_df": viewed_df,
        "purchased_df": purchased_df,
    }
