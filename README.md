

### Part B — Predictive Modeling (ETA & Cancellation Risk)
PYTHONPATH=. python src/train_models.py

### Part C — Customer Segmentation, Anomaly Detection & Recommendations
PYTHONPATH=. python src/customer_intelligence.py

### Part D — Support Assistant, Retrieval Index & Guardrails
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python src/evaluate_support.py

### Part E — Serving API, Tests, Release Gates & Monitoring
PYTHONPATH=. pytest tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/monitoring.py
PYTHONPATH=. python mlops/drift.py
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

### Optional — Docker Build & Run
docker build -t zomato-order-intelligence .
docker run -p 8000:8000 zomato-order-intelligenc # Zomato Order Intelligence Platform

End-to-end machine learning, retrieval, and serving pipeline built on the synthetic order-intelligence dataset (`seed=2026` in `data/generate_data.py`, `seed=42` across modelling and evaluation scripts).

## Repository Layout
- `data/`: Generator script (`generate_data.py`), raw and processed CSV/JSON datasets, train/test splits, and out-of-scope evaluation questions.
- `src/`: Reusable modules (`cleaning.py`, `features.py`, and supporting helpers).
- `scripts/`: Runnable scripts for Parts A through E executed from the repository root with `PYTHONPATH=.`.
- `reports/`: Markdown reports for data audit, ETA modelling, cancellation risk, neural challenger, customer intelligence, support assistant, and serving/responsible AI.
- `experiments/`: Experiment tracking log (`experiment_log.csv`).
- `models/`: Saved pipelines, thresholds, and PyTorch weights.
- `prompts/`: Triage, RAG answering, and judge prompt templates.
- `app/`: FastAPI application (`main.py`).
- `guardrails/`: Input and output guardrails package.
- `mlops/`: Release gates, monitoring, and drift detection scripts.
- `tests/`: API verification checks (`api_checks.py`).
- `docs/`: Model cards, decision log, and verification log.

## Data Dictionary
| File | Columns and Meaning |
| --- | --- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces, and `"Bangalore"`; `items` number of items; `order_value_inr` basket value in INR (some rows formatted as text like `INR 1,240`); `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or text `NA`); `payment_mode`; `promo_used` (0/1); `delivery_time_min` ETA target; `cancelled` (0/1) cancellation target; `refund_issued` (0/1) recorded after order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three latent behavioural segments). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5) on a separate 3,000-user by 80-restaurant panel (`user_id` is separate from `customers.csv` `customer_id`). |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 retrieval evaluation questions (`question`, `expected_doc_id`). |
| `anomaly_truth.csv` | `order_id` of the 120 orders injected with abnormal baskets (25 to 39 items, INR 14,000 to 40,000) for Part C evaluation. |

## Reproduction Commands (Part A)
1. `python3 data/generate_data.py` -> prints dataset counts (`orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400...`).
2. `PYTHONPATH=. python3 scripts/partA_clean_and_audit.py` -> cleans orders (`CLEANED_ROW_COUNT: 11960`), creates splits/imputed files, verifies NumPy parity, and prints EDA and hypothesis test statistics.

## Environment & Setup
Run all commands from the repository root (`zomato-order-intelligence`) with `PYTHONPATH=.` so `src/`, `scripts/`, `app/`, and `mlops/` modules resolve cleanly. Install dependencies from `requirements.txt` before running training, evaluation, or API checks.
