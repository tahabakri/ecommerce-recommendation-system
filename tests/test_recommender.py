"""
Automated tests for the E-Commerce Recommendation System.
"""

from pathlib import Path
import sys
import pandas as pd
import pytest

# Allow importing project modules when running pytest from any directory
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from evaluate import (
    evaluate_models,
    precision_at_k,
    recall_at_k,
    split_train_test_chronological,
)
from recommender import (
    build_interaction_matrix,
    build_tfidf_matrix,
    compute_item_similarity,
    get_customer_history,
    get_hybrid_scores,
    load_data,
    normalize_scores,
    recommend_collaborative,
    recommend_content_based,
    recommend_for_new_customer,
    recommend_hybrid,
    recommend_popular,
)


@pytest.fixture(scope="module")
def dataset():
    products_df, interactions_df = load_data(PROJECT_DIR / "data")
    all_pids = products_df["product_id"].tolist()
    matrix = build_interaction_matrix(interactions_df, all_product_ids=all_pids)
    sim_df = compute_item_similarity(matrix)
    _, tfidf_matrix = build_tfidf_matrix(products_df)
    return products_df, interactions_df, matrix, sim_df, tfidf_matrix


def test_dataset_structure_and_weights(dataset):
    products_df, interactions_df, _, _, _ = dataset
    assert len(products_df) == 100
    assert interactions_df["user_id"].nunique() == 200
    assert len(interactions_df) >= 3000

    # Verify interaction weights match specification: view = 1, purchase = 3
    views = interactions_df[interactions_df["interaction_type"] == "view"]
    purchases = interactions_df[interactions_df["interaction_type"] == "purchase"]
    assert (views["interaction_weight"] == 1).all()
    assert (purchases["interaction_weight"] == 3).all()


def test_collaborative_filtering_basics(dataset):
    products_df, interactions_df, matrix, sim_df, _ = dataset
    user_id = "U001"
    seen = set(interactions_df[interactions_df["user_id"] == user_id]["product_id"])

    recs = recommend_collaborative(user_id, products_df, matrix, sim_df, top_n=5)
    assert len(recs) == 5
    rec_ids = recs["product_id"].tolist()
    assert len(rec_ids) == len(set(rec_ids))  # No duplicates
    assert set(rec_ids).isdisjoint(seen)  # Seen products excluded

    # Different customers should receive different recommendations
    other_recs = recommend_collaborative("U010", products_df, matrix, sim_df, top_n=5)
    assert rec_ids != other_recs["product_id"].tolist()


def test_content_based_filtering_independent(dataset):
    products_df, interactions_df, _, _, tfidf_matrix = dataset
    user_id = "U002"
    seen = set(interactions_df[interactions_df["user_id"] == user_id]["product_id"])

    # Content-based works without passing any collaborative filtering matrix
    recs = recommend_content_based(user_id, products_df, interactions_df, tfidf_matrix, top_n=5)
    assert len(recs) == 5
    rec_ids = recs["product_id"].tolist()
    assert len(rec_ids) == len(set(rec_ids))
    assert set(rec_ids).isdisjoint(seen)


def test_content_based_gives_purchases_higher_weight(dataset):
    products_df, _, _, _, tfidf_matrix = dataset
    # User viewed a business laptop (P001) and purchased a gaming graphics card (P067)
    sample_interactions = pd.DataFrame(
        [
            {
                "user_id": "TEST_U",
                "product_id": "P001",
                "interaction_type": "view",
                "timestamp": pd.Timestamp("2026-10-01 10:00:00"),
                "interaction_weight": 1,
            },
            {
                "user_id": "TEST_U",
                "product_id": "P067",
                "interaction_type": "purchase",
                "timestamp": pd.Timestamp("2026-10-01 10:15:00"),
                "interaction_weight": 3,
            },
        ]
    )
    recs = recommend_content_based("TEST_U", products_df, sample_interactions, tfidf_matrix, top_n=5)
    # Because P067 (Graphics Card) has weight 3 vs P001 (Laptop) weight 1, top recommendation should be a Graphics Card
    assert recs.iloc[0]["category"] == "Graphics Cards"


def test_hybrid_filtering_and_fallback(dataset):
    products_df, interactions_df, matrix, sim_df, tfidf_matrix = dataset
    user_id = "U003"
    seen = set(interactions_df[interactions_df["user_id"] == user_id]["product_id"])

    recs = recommend_hybrid(
        user_id, products_df, interactions_df, matrix, sim_df, tfidf_matrix, top_n=5
    )
    assert len(recs) == 5
    rec_ids = recs["product_id"].tolist()
    assert len(rec_ids) == len(set(rec_ids))
    assert set(rec_ids).isdisjoint(seen)

    # Verify fallback works when CF matrix is empty (only CB available)
    empty_matrix = pd.DataFrame(columns=products_df["product_id"].tolist(), dtype=float)
    empty_sim = pd.DataFrame(0.0, index=products_df["product_id"], columns=products_df["product_id"])
    fallback_scores, _, _ = get_hybrid_scores(
        user_id, products_df, interactions_df, empty_matrix, empty_sim, tfidf_matrix
    )
    assert not fallback_scores.empty
    assert fallback_scores.max() > 0


def test_cold_start_and_live_updates(dataset):
    products_df, interactions_df, _, sim_df, tfidf_matrix = dataset

    # Stage 1: No history, no categories -> popular items from data
    pop_recs = recommend_for_new_customer(
        products_df, interactions_df, item_similarity_df=sim_df, tfidf_matrix=tfidf_matrix, top_n=5
    )
    assert len(pop_recs) == 5
    assert pop_recs["score"].iloc[0] >= pop_recs["score"].iloc[-1]

    # Stage 2: Preferred category selected -> recommendations match selected category
    cat_recs = recommend_for_new_customer(
        products_df,
        interactions_df,
        selected_categories=["Gaming Laptops"],
        item_similarity_df=sim_df,
        tfidf_matrix=tfidf_matrix,
        top_n=5,
    )
    assert len(cat_recs) == 5
    assert (cat_recs["category"] == "Gaming Laptops").all()

    # Stage 3: New customer purchases a product -> excluded and recommendations update
    first_pid = cat_recs["product_id"].iloc[0]
    new_interactions = pd.DataFrame(
        [
            {
                "user_id": "NEW_CUSTOMER",
                "product_id": first_pid,
                "interaction_type": "purchase",
                "timestamp": pd.Timestamp("2026-12-01 12:00:00"),
                "interaction_weight": 3,
            }
        ]
    )
    updated_recs = recommend_for_new_customer(
        products_df,
        interactions_df,
        new_user_interactions_df=new_interactions,
        selected_categories=["Gaming Laptops"],
        item_similarity_df=sim_df,
        tfidf_matrix=tfidf_matrix,
        top_n=5,
    )
    assert len(updated_recs) == 5
    assert first_pid not in updated_recs["product_id"].tolist()


def test_empty_customer_history_is_safe(dataset):
    products_df, interactions_df, matrix, sim_df, tfidf_matrix = dataset
    ghost_user = "U999_DOES_NOT_EXIST"

    assert recommend_collaborative(ghost_user, products_df, matrix, sim_df).empty
    assert recommend_content_based(ghost_user, products_df, interactions_df, tfidf_matrix).empty
    assert recommend_hybrid(ghost_user, products_df, interactions_df, matrix, sim_df, tfidf_matrix).empty

    history = get_customer_history(ghost_user, products_df, interactions_df)
    assert history["total_interactions"] == 0
    assert history["top_categories"] == []


def test_normalize_scores_edge_cases():
    s_empty = normalize_scores(pd.Series(dtype=float))
    assert s_empty.empty

    s_const = normalize_scores(pd.Series([2.0, 2.0], index=["P001", "P002"]))
    assert (s_const == 1.0).all()

    s_zero = normalize_scores(pd.Series([0.0, 0.0], index=["P001", "P002"]))
    assert (s_zero == 0.0).all()


def test_evaluation_metrics_and_no_leakage(dataset):
    products_df, interactions_df, _, _, _ = dataset

    # Verify exact metric formulas
    assert precision_at_k(["P001", "P002", "P003", "P004", "P005"], ["P002", "P005", "P010"], k=5) == pytest.approx(0.4)
    assert recall_at_k(["P001", "P002", "P003", "P004", "P005"], ["P002", "P005", "P010"], k=5) == pytest.approx(2.0 / 3.0)
    assert recall_at_k(["P001", "P002"], [], k=5) == 0.0

    # Verify chronological order: for each user, max(train timestamp) <= min(test timestamp)
    train_df, test_df = split_train_test_chronological(interactions_df, train_ratio=0.8)
    train_max = train_df.groupby("user_id")["timestamp"].max()
    test_min = test_df.groupby("user_id")["timestamp"].min()
    common_users = train_max.index.intersection(test_min.index)
    assert (train_max.loc[common_users] <= test_min.loc[common_users]).all()

    # Verify full evaluation runs and produces valid scores in [0, 1]
    results_df, info = evaluate_models(products_df, interactions_df, k=5, train_ratio=0.8)
    assert len(results_df) == 4
    assert info["eligible_customers"] > 50
    assert ((results_df["precision_at_5"] >= 0.0) & (results_df["precision_at_5"] <= 1.0)).all()
    assert ((results_df["recall_at_5"] >= 0.0) & (results_df["recall_at_5"] <= 1.0)).all()
