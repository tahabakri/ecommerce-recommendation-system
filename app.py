"""
Streamlit web application for the E-Commerce Recommendation System.

Note: All products, prices (in GEL), and customer interactions are simulated
for demonstration purposes and do not represent real customer records or
verified market prices.
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

from evaluate import evaluate_models
from recommender import (
    build_interaction_matrix,
    build_tfidf_matrix,
    compute_item_similarity,
    get_customer_history,
    load_data,
    recommend_collaborative,
    recommend_content_based,
    recommend_for_new_customer,
    recommend_hybrid,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def init_session_state(customer_ids):
    """Initialize Streamlit session state for live demo interactions."""
    if "selected_customer" not in st.session_state:
        st.session_state["selected_customer"] = customer_ids[0]
    if "demo_interactions" not in st.session_state:
        st.session_state["demo_interactions"] = []
    if "new_user_interactions" not in st.session_state:
        st.session_state["new_user_interactions"] = []
    if "last_action_msg" not in st.session_state:
        st.session_state["last_action_msg"] = ""


def get_combined_interactions(base_interactions_df):
    """Combine original dataset with live session demo interactions in memory."""
    demo_rows = st.session_state["demo_interactions"]
    if not demo_rows:
        return base_interactions_df

    demo_df = pd.DataFrame(demo_rows)
    demo_df["timestamp"] = pd.to_datetime(demo_df["timestamp"])
    return pd.concat([base_interactions_df, demo_df], ignore_index=True)


def record_demo_interaction(user_id, product_id, product_name, interaction_type, is_new_user=False):
    """Save a simulated view (weight=1) or purchase (weight=3) in session state."""
    weight = 3 if interaction_type == "purchase" else 1
    row = {
        "user_id": user_id,
        "product_id": product_id,
        "interaction_type": interaction_type,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "interaction_weight": weight,
    }
    target_key = "new_user_interactions" if is_new_user else "demo_interactions"
    st.session_state[target_key].append(row)

    action_word = "Purchased" if interaction_type == "purchase" else "Viewed"
    st.session_state["last_action_msg"] = (
        f"{action_word} '{product_name}' (weight = {weight}). Recommendations have been updated."
    )


def render_product_card(row, button_prefix, user_id, is_new_user=False, show_reason=True):
    """Display a clean text-based product card with working View and Purchase buttons."""
    with st.container(border=True):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            st.markdown(f"**{row['product_name']}** (`{row['product_id']}`)")
            st.caption(f"Category: {row['category']} | Brand: {row['brand']}")
        with top_right:
            st.markdown(f"**{int(row['price_gel']):,} GEL**")

        st.write(row["description"])

        if show_reason and "reason" in row and pd.notna(row["reason"]):
            st.caption(f"Why recommended: {row['reason']}")

        btn_col1, btn_col2, _ = st.columns([1.3, 1.6, 3.1])
        with btn_col1:
            if st.button("View Product", key=f"{button_prefix}_view_{row['product_id']}"):
                record_demo_interaction(
                    user_id, row["product_id"], row["product_name"], "view", is_new_user=is_new_user
                )
                st.rerun()
        with btn_col2:
            if st.button("Simulate Purchase", key=f"{button_prefix}_buy_{row['product_id']}"):
                record_demo_interaction(
                    user_id, row["product_id"], row["product_name"], "purchase", is_new_user=is_new_user
                )
                st.rerun()


def render_recommendations_page(products_df, interactions_df, user_item_matrix, item_sim_df, tfidf_matrix, customer_ids):
    """Section 1: Personalized recommendations for an existing customer."""
    st.header("Product Recommendations")
    st.write(
        "Select an existing customer and a recommendation method to view their top 5 "
        "suggested products. Previously interacted products are excluded automatically."
    )

    col1, col2 = st.columns(2)
    with col1:
        selected_user = st.selectbox(
            "Select Customer",
            customer_ids,
            index=customer_ids.index(st.session_state["selected_customer"]),
        )
        st.session_state["selected_customer"] = selected_user

    with col2:
        method = st.selectbox(
            "Recommendation Method",
            [
                "Hybrid (60% Collaborative + 40% Content)",
                "Collaborative Filtering (Item-Based)",
                "Content-Based Filtering (TF-IDF)",
            ],
        )

    history = get_customer_history(selected_user, products_df, interactions_df)
    interests_text = ", ".join(history["top_categories"]) if history["top_categories"] else "None yet"
    st.info(
        f"Customer {selected_user}: {history['total_interactions']} interactions "
        f"({history['total_views']} views, {history['total_purchases']} purchases) | "
        f"Main interests: {interests_text}"
    )

    if st.session_state["last_action_msg"]:
        st.success(st.session_state["last_action_msg"])
        st.session_state["last_action_msg"] = ""

    if method == "Collaborative Filtering (Item-Based)":
        recs_df = recommend_collaborative(
            selected_user, products_df, user_item_matrix, item_sim_df, top_n=5, exclude_seen=True
        )
    elif method == "Content-Based Filtering (TF-IDF)":
        recs_df = recommend_content_based(
            selected_user, products_df, interactions_df, tfidf_matrix, top_n=5, exclude_seen=True
        )
    else:
        recs_df = recommend_hybrid(
            selected_user,
            products_df,
            interactions_df,
            user_item_matrix,
            item_sim_df,
            tfidf_matrix,
            top_n=5,
            cf_weight=0.6,
            cb_weight=0.4,
            exclude_seen=True,
        )

    st.subheader(f"Top 5 Recommendations ({method})")
    if recs_df.empty:
        st.warning("No recommendations could be generated for this customer yet.")
    else:
        for _, row in recs_df.iterrows():
            render_product_card(
                row,
                button_prefix=f"rec_{selected_user}_{method[:4]}",
                user_id=selected_user,
                is_new_user=False,
                show_reason=True,
            )


def render_history_page(products_df, interactions_df, customer_ids):
    """Section 2: View a customer's past views, purchases, and main interests."""
    st.header("Customer History")
    selected_user = st.selectbox(
        "Select Customer",
        customer_ids,
        index=customer_ids.index(st.session_state["selected_customer"]),
        key="history_customer_select",
    )
    st.session_state["selected_customer"] = selected_user

    history = get_customer_history(selected_user, products_df, interactions_df)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Interactions", history["total_interactions"])
    c2.metric("Viewed Products", history["total_views"])
    c3.metric("Purchased Products", history["total_purchases"])

    if history["top_categories"]:
        st.write("**Top Customer Interests:** " + ", ".join(history["top_categories"]))
    else:
        st.write("**Top Customer Interests:** No history recorded yet.")

    st.subheader("Purchased Products (Weight = 3)")
    if history["purchased_df"].empty:
        st.write("No purchases recorded for this customer.")
    else:
        purchased_view = history["purchased_df"][
            ["timestamp", "product_id", "product_name", "category", "brand", "price_gel"]
        ].rename(
            columns={
                "timestamp": "Timestamp",
                "product_id": "Product ID",
                "product_name": "Product Name",
                "category": "Category",
                "brand": "Brand",
                "price_gel": "Price (GEL)",
            }
        )
        st.dataframe(purchased_view, hide_index=True)

    st.subheader("Previously Viewed Products (Weight = 1)")
    if history["viewed_df"].empty:
        st.write("No product views recorded for this customer.")
    else:
        viewed_view = history["viewed_df"][
            ["timestamp", "product_id", "product_name", "category", "brand", "price_gel"]
        ].rename(
            columns={
                "timestamp": "Timestamp",
                "product_id": "Product ID",
                "product_name": "Product Name",
                "category": "Category",
                "brand": "Brand",
                "price_gel": "Price (GEL)",
            }
        )
        st.dataframe(viewed_view, hide_index=True)


def render_catalogue_page(products_df):
    """Section 3: Search and browse the simulated electronics product catalogue."""
    st.header("Product Catalogue")
    st.write(
        "Browse the simulated electronics store catalogue. Clicking View Product or "
        f"Simulate Purchase logs a live demo interaction for customer {st.session_state['selected_customer']}."
    )

    if st.session_state["last_action_msg"]:
        st.success(st.session_state["last_action_msg"])
        st.session_state["last_action_msg"] = ""

    col1, col2 = st.columns([2, 1])
    with col1:
        search_query = st.text_input(
            "Search products",
            placeholder="Search by product name, brand, or keyword (e.g., RTX, MacBook, SSD)...",
        )
    with col2:
        categories = ["All Categories"] + sorted(products_df["category"].unique().tolist())
        selected_category = st.selectbox("Filter by Category", categories)

    filtered = products_df.copy()
    if selected_category != "All Categories":
        filtered = filtered[filtered["category"] == selected_category]

    if search_query.strip():
        query = search_query.strip().lower()
        mask = (
            filtered["product_name"].str.lower().str.contains(query, regex=False)
            | filtered["brand"].str.lower().str.contains(query, regex=False)
            | filtered["category"].str.lower().str.contains(query, regex=False)
            | filtered["description"].str.lower().str.contains(query, regex=False)
        )
        filtered = filtered[mask]

    st.write(f"Showing **{len(filtered)}** of **{len(products_df)}** products.")

    if filtered.empty:
        st.info("No products match your search criteria.")
    else:
        for _, row in filtered.iterrows():
            render_product_card(
                row,
                button_prefix="cat",
                user_id=st.session_state["selected_customer"],
                is_new_user=False,
                show_reason=False,
            )


def render_new_customer_page(products_df, base_interactions_df, item_sim_df, tfidf_matrix):
    """Section 4: Demonstrate the cold-start solution for a brand-new customer."""
    st.header("New Customer (Cold Start Solution)")
    st.write(
        "A new customer has no browsing or purchase history, so standard collaborative "
        "and content-based models cannot personalize recommendations immediately. "
        "This page starts with popular products calculated from store data, refines them "
        "using preferred categories, and switches to personalized recommendations once "
        "the customer views or purchases any product."
    )

    all_categories = sorted(products_df["category"].unique().tolist())
    selected_categories = st.multiselect(
        "Select Preferred Product Categories (optional)",
        all_categories,
        key="new_customer_categories",
    )

    new_rows = st.session_state["new_user_interactions"]
    new_user_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame()

    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        if new_user_df.empty:
            if selected_categories:
                st.info(
                    "Cold-start stage 2: Showing the most popular products in your selected "
                    "categories based on historical store data."
                )
            else:
                st.info(
                    "Cold-start stage 1: No history or categories selected yet. Showing "
                    "overall popular products calculated from weighted views and purchases."
                )
        else:
            st.info(
                f"Cold-start stage 3: Recorded {len(new_user_df)} interaction(s) for this "
                "new customer. Recommendations are now updated from your activity."
            )
    with top_col2:
        if st.button("Reset New Customer"):
            st.session_state["new_user_interactions"] = []
            st.session_state["last_action_msg"] = "New customer session has been reset."
            st.rerun()

    if st.session_state["last_action_msg"]:
        st.success(st.session_state["last_action_msg"])
        st.session_state["last_action_msg"] = ""

    recs_df = recommend_for_new_customer(
        products_df=products_df,
        base_interactions_df=base_interactions_df,
        new_user_interactions_df=new_user_df,
        selected_categories=selected_categories,
        item_similarity_df=item_sim_df,
        tfidf_matrix=tfidf_matrix,
        top_n=5,
    )

    st.subheader("Recommended Products for New Customer")
    for _, row in recs_df.iterrows():
        render_product_card(
            row,
            button_prefix="new_cust",
            user_id="NEW_CUSTOMER",
            is_new_user=True,
            show_reason=True,
        )

    if not new_user_df.empty:
        st.subheader("New Customer Session Activity")
        merged_new = new_user_df.merge(products_df, on="product_id", how="left")
        st.dataframe(
            merged_new[
                ["timestamp", "interaction_type", "interaction_weight", "product_name", "category", "price_gel"]
            ].rename(
                columns={
                    "timestamp": "Timestamp",
                    "interaction_type": "Action",
                    "interaction_weight": "Weight",
                    "product_name": "Product Name",
                    "category": "Category",
                    "price_gel": "Price (GEL)",
                }
            ),
            hide_index=True,
        )


def render_evaluation_page(products_df, base_interactions_df):
    """Section 5: Display real Precision@5 and Recall@5 model evaluation results."""
    st.header("Model Evaluation")
    st.write(
        "All four models were evaluated on the original simulated dataset using a "
        "chronological 80% train / 20% test split per customer. Future test interactions "
        "are kept strictly separate from the training matrix, popularity scores, and user "
        "profiles to prevent data leakage. Relevant test products are held-out purchases "
        "that the customer had not seen during training."
    )

    csv_path = RESULTS_DIR / "evaluation_results.csv"
    chart_path = RESULTS_DIR / "comparison_chart.png"

    if csv_path.exists():
        results_df = pd.read_csv(csv_path)
    else:
        results_df, _ = evaluate_models(products_df, base_interactions_df, k=5, train_ratio=0.8)

    eligible = int(results_df["eligible_customers"].iloc[0])
    excluded = int(results_df["excluded_customers"].iloc[0])
    total = int(results_df["total_customers"].iloc[0])
    avg_rel = float(results_df["avg_relevant_items"].iloc[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", total)
    c2.metric("Evaluated Customers", eligible)
    c3.metric("Excluded Customers", excluded)
    c4.metric("Avg Held-Out Purchases", f"{avg_rel:.2f}")

    st.caption(
        "Customers were excluded only if they had no unseen purchased products in their "
        "final 20% chronological test split (for example, if they only viewed products "
        "or bought an item they had already viewed during training)."
    )

    st.subheader("Evaluation Results Table (K = 5)")
    display_df = results_df[["model", "precision_at_5", "recall_at_5"]].rename(
        columns={
            "model": "Model",
            "precision_at_5": "Precision@5",
            "recall_at_5": "Recall@5",
        }
    )
    st.table(display_df)

    st.subheader("Model Comparison Chart")
    if chart_path.exists():
        st.image(str(chart_path), caption="Average Precision@5 and Recall@5 across evaluated customers")
    else:
        st.bar_chart(display_df.set_index("Model"))

    st.subheader("Metric Explanations")
    st.write(
        "- **Precision@5**: The number of relevant held-out purchases found in the top 5 "
        "recommendations divided by 5. It measures how many of the 5 suggested products were useful."
    )
    st.write(
        "- **Recall@5**: The number of relevant held-out purchases found in the top 5 "
        "recommendations divided by the total number of relevant held-out purchases for that "
        "customer. It measures how much of the customer's future buying interest the system captured."
    )


def main():
    st.set_page_config(
        page_title="E-Commerce Recommendation System",
        layout="wide",
    )

    products_df, base_interactions_df = load_data(DATA_DIR)
    customer_ids = sorted(base_interactions_df["user_id"].unique().tolist())
    init_session_state(customer_ids)

    # Combine base data with live demo clicks without modifying CSV files on disk
    active_interactions_df = get_combined_interactions(base_interactions_df)

    all_product_ids = products_df["product_id"].tolist()
    user_item_matrix = build_interaction_matrix(
        active_interactions_df, all_product_ids=all_product_ids
    )
    item_sim_df = compute_item_similarity(user_item_matrix)
    _, tfidf_matrix = build_tfidf_matrix(products_df)

    # Keep a separate similarity matrix built strictly from original data for New Customer
    base_matrix = build_interaction_matrix(base_interactions_df, all_product_ids=all_product_ids)
    base_item_sim_df = compute_item_similarity(base_matrix)

    st.title("E-Commerce Recommendation System")
    st.caption(
        "Interactive electronics store recommendation demo. "
        "All products, prices in GEL, and customer interactions are simulated for demonstration purposes."
    )

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose a section",
        [
            "Product Recommendations",
            "Customer History",
            "Product Catalogue",
            "New Customer",
            "Model Evaluation",
        ],
    )

    st.sidebar.divider()
    st.sidebar.write(f"**Products:** {len(products_df)}")
    st.sidebar.write(f"**Customers:** {len(customer_ids)}")
    st.sidebar.write(f"**Base Interactions:** {len(base_interactions_df)}")

    demo_count = len(st.session_state["demo_interactions"])
    if demo_count > 0:
        st.sidebar.write(f"**Live Demo Interactions:** {demo_count}")
        if st.sidebar.button("Reset Demo Interactions"):
            st.session_state["demo_interactions"] = []
            st.session_state["last_action_msg"] = "Demo interactions cleared. Restored original dataset."
            st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(
        "Note: Live demo interactions are stored in session memory only so the "
        "evaluation dataset on disk remains unchanged."
    )

    if page == "Product Recommendations":
        render_recommendations_page(
            products_df,
            active_interactions_df,
            user_item_matrix,
            item_sim_df,
            tfidf_matrix,
            customer_ids,
        )
    elif page == "Customer History":
        render_history_page(products_df, active_interactions_df, customer_ids)
    elif page == "Product Catalogue":
        render_catalogue_page(products_df)
    elif page == "New Customer":
        render_new_customer_page(
            products_df, base_interactions_df, base_item_sim_df, tfidf_matrix
        )
    elif page == "Model Evaluation":
        render_evaluation_page(products_df, base_interactions_df)


if __name__ == "__main__":
    main()
