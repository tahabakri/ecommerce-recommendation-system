# E-Commerce Recommendation System

A Python-based product recommendation system using collaborative filtering, content-based filtering, and hybrid recommendations, built with an interactive Streamlit web interface and leak-free chronological evaluation.

> **Simulated Data Notice:** All products, prices (in GEL), and customer interactions in this repository are simulated for demonstration and testing purposes. They do not represent real store data, real customer records, or verified market prices.

## Project Overview

Online electronics stores often carry hundreds of products across laptops, components, peripherals, smartphones, and accessories. This project demonstrates how recommendation algorithms help shoppers discover relevant items by combining customer browsing and purchase history with product descriptions. Everything runs locally without external databases, paid APIs, or cloud services.

## Main Features

- **User Behavior Modeling:** Tracks customer views (weight = `1`) and purchases (weight = `3`) in a weighted user-product interaction matrix.
- **Three Recommendation Strategies:** Switch between Item-Based Collaborative Filtering, Content-Based Filtering (TF-IDF), and a Hybrid recommender (`60% CF + 40% CB`) for any existing customer.
- **Cold Start Solution:** Handles brand-new visitors with zero history using data-driven popular products, optional preferred category filtering, and live personalization once the visitor views or purchases an item.
- **Interactive Demo Controls:** Working **View Product** and **Simulate Purchase** actions update recommendations immediately in session memory without modifying the CSV evaluation dataset on disk.
- **Chronological Evaluation:** Measures all four models (including a Popularity Baseline) using **Precision@5** and **Recall@5** on an 80/20 chronological train-test split per customer.
- **Searchable Product Catalogue & History View:** Browse all 100 simulated electronics products by keyword or category, and inspect each customer's past views, purchases, and top interests.

## Recommendation Algorithms

1. **Item-Based Collaborative Filtering (`recommender.py`)**  
   Aggregates weighted views (`1`) and purchases (`3`) into a user-product matrix, computes item-to-item cosine similarity, scores unseen products against a customer's interaction history, and returns the top 5 recommendations.
2. **Content-Based Filtering (`recommender.py`)**  
   Combines each product's name, category, brand, and description into TF-IDF vectors, builds a weighted customer preference profile (purchases weighted 3× higher than views), and ranks unseen products by cosine similarity. Works independently of collaborative filtering.
3. **Hybrid Recommender (`recommender.py`)**  
   Normalizes both collaborative and content-based scores to `[0, 1]` using min-max scaling and combines them as:
   ```text
   Hybrid Score = 0.6 × Collaborative Score + 0.4 × Content Score
   ```
   Automatically falls back to the active method if one signal is unavailable.
4. **Cold Start Handler (`recommender.py`)**  
   Starts with weighted store popularity computed directly from historical interactions, refines results when categories are selected, and transitions to live hybrid personalization after the first interaction.

## Technologies Used

- **Python 3**
- **pandas** & **NumPy** — data processing and interaction matrices
- **scikit-learn** — `TfidfVectorizer` and `cosine_similarity`
- **Streamlit** — interactive local web application
- **Matplotlib** & **Pillow** — evaluation comparison chart
- **pytest** — automated unit tests

## Dataset Information

The dataset is generated reproducibly by `generate_data.py` using a fixed random seed (`RANDOM_SEED = 42`):

- **`data/products.csv`**: **100** simulated electronics products across **13** categories (`Laptops`, `Gaming Laptops`, `Smartphones`, `Monitors`, `Keyboards`, `Computer Mice`, `Headphones`, `Processors`, `Graphics Cards`, `SSDs`, `RAM`, `Computer Accessories`, `Tablets`).
- **`data/interactions.csv`**: **4,554** chronological interactions from **200** simulated customers (`U001`–`U200`), consisting of **3,574** views (`weight = 1`) and **980** purchases (`weight = 3`) across multiple shopper interest groups plus random exploration.

All products, prices, and interactions are synthetic.

## Evaluation Results

All four models were evaluated in `evaluate.py` using a leak-free **80% train / 20% test chronological split** per customer (`3,560` training interactions, `994` test interactions). Relevant test items are held-out purchases that the customer had not already seen during training.

- **Evaluated customers:** 119 of 200 (average **1.16** unseen held-out purchases per evaluated customer)
- **Excluded customers:** 81 (had no unseen purchases in their final 20% test split)

| Model | Precision@5 | Recall@5 |
| :--- | :---: | :---: |
| Popularity Baseline | 0.0303 | 0.1204 |
| **Collaborative Filtering** | **0.0605** | **0.2465** |
| Content-Based Filtering | 0.0269 | 0.1261 |
| Hybrid (60% CF + 40% CB) | 0.0471 | 0.1961 |

![Model Evaluation Comparison Chart](results/comparison_chart.png)

**Summary of results:** Item-based collaborative filtering performed best (more than doubling the popularity baseline on both metrics) because electronics shoppers frequently purchase complementary items across categories (such as accessories, tablets, or monitors alongside laptops and smartphones). The hybrid recommender outperformed both the popularity baseline and pure content-based filtering, while content-based filtering scored lower on precision because TF-IDF tends to favor textually similar items within the same category.

## Application Screenshots

### Hybrid Recommendations
![Hybrid Recommendations](screenshots/05_hybrid_recommendations.png)

### Customer History
![Customer History](screenshots/02_customer_history.png)

### New Customer (Cold Start Solution)
![New Customer Cold Start](screenshots/06_new_customer_cold_start.png)

### Model Evaluation View
![Model Evaluation](screenshots/07_model_evaluation.png)

Additional screenshots of the product catalogue, collaborative filtering view, and content-based filtering view are available in the `screenshots/` folder.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/tahabakri/ecommerce-recommendation-system.git
   cd ecommerce-recommendation-system
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

### Start the Streamlit App
```bash
streamlit run app.py
```
On Windows, you can also double-click `run.bat` to create `.venv` if needed, install requirements, and launch the application.

### Regenerate Dataset, Re-Run Evaluation, and Run Tests
```bash
python generate_data.py
python evaluate.py
pytest -v tests/test_recommender.py
```

## Project Structure

```text
ecommerce-recommendation-system/
├── .streamlit/
│   └── config.toml                # Light theme configuration
├── data/
│   ├── products.csv               # 100 simulated electronics products
│   └── interactions.csv           # 4,554 simulated views and purchases
├── results/
│   ├── evaluation_results.csv     # Measured Precision@5 and Recall@5 scores
│   └── comparison_chart.png       # Evaluation bar chart
├── screenshots/                   # Application screenshots
├── tests/
│   └── test_recommender.py        # Automated pytest suite
├── app.py                         # Streamlit web interface
├── evaluate.py                    # Chronological evaluation and plotting script
├── generate_data.py               # Reproducible synthetic dataset generator
├── recommender.py                 # Collaborative, content-based, hybrid, and cold-start logic
├── requirements.txt               # Python dependencies
├── run.bat                        # Windows quick-start launcher
├── LICENSE                        # MIT License
└── README.md                      # Project documentation
```

## Limitations

- **Simulated data:** Synthetic customer personas follow simpler rules than real shoppers and do not capture price sensitivity, stock availability, promotions, or seasonal demand.
- **Catalog scale:** The demo contains 100 products and 200 customers; larger real-world catalogs benefit from sparse matrix indexing and approximate nearest-neighbor retrieval.
- **Fixed hybrid weights:** The default `60% CF / 40% CB` weighting is illustrative rather than hyperparameter-tuned per user segment.

## License

This project is licensed under the [MIT License](LICENSE).
