# Part A: Data Foundation & Statistical Audit

## 1. Cleaning Log (`src/cleaning.py`)
`data/orders.csv` starts with **12,400** raw rows. After `clean_orders(df)` runs on `keep_default_na=False, na_values=[""]`, **11,960** rows remain and all assertion checks pass.

| Step | Rows | Missing Cells (`distance_km`, `prep_time_min`, `rider_load`, `weather`) |
| --- | --- | --- |
| 1. Drop exact duplicates | 12,000 | 1,245 |
| 2. Standardise strings, city & NA weather | 12,000 | 1,200 |
| 3. Parse order_value_inr & order_ts | 12,000 | 1,440 |
| 4. Remove impossible rows (items==0 or distance_km<0) | 11,960 | 1,437 |

## 2. Train/Test Split, Outlier Flagging & Imputation
Using `seed=42` stratified on `cancelled` (80/20 split), we save `data/train.csv` (**9,568** rows) and `data/test.csv` (**2,392** rows).

- **IQR Outlier Flag (`is_value_outlier` on `order_value_inr`):** Computed on the training set only (`Q1 = 609.0`, `Q3 = 1,665.0`, `IQR = 1,056.0`, lower fence = `-975.0`, upper fence = `3,249.0`). This flags **324** rows in `train` and **98** rows in `test` without removing or clipping any rows.
- **Imputation (`impute_train_test`):** Fit on the training set only and applied to both splits:
  - `distance_km` median: `3.66`
  - `prep_time_min` median: `18.2`
  - `rider_load` median: `2.0`
  - `weather` mode: `clear`

## 3. Left Joins & Pandas vs. NumPy Parity
Joining `data/train_imputed.csv` with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (`indicator="_merge_customer"`) matches every row cleanly (`both` on both joins, zero unmatched rows).

Comparing pandas groupby/pivot aggregations against vectorized NumPy masks/axis operations on the imputed training set matches to within `1e-6` (`max diff = 0.00e+00` for both share over 60 minutes and mean ETA matrix).

### Share of Orders with `delivery_time_min > 60` (%)
- Bengaluru: `51.8065%`
- Delhi: `57.748%`
- Hyderabad: `57.269%`
- Mumbai: `64.4321%`
- Pune: `48.3431%`

### Mean `delivery_time_min` by City and Weather (`clear`, `rain`, `heavy_rain`)
- Bengaluru: `35.8113`, `57.3056`, `65.2431`
- Delhi: `38.6869`, `56.6966`, `65.7988`
- Hyderabad: `38.2983`, `56.293`, `69.4774`
- Mumbai: `41.5461`, `56.6996`, `64.386`
- Pune: `34.4342`, `51.8962`, `57.7792`

## 4. Exploratory Data Analysis (Training Set)
- **Skewness (`delivery_time_min`):** Raw = `0.7685`, `log1p` = `-0.0773` (log1p makes the distribution much more symmetric).
- **Skewness (`order_value_inr`):** Raw = `8.7792`, `log1p` = `0.6498` (heavy right skew due to large orders, substantially reduced after `log1p`).
- **Top 3 numeric correlations with `delivery_time_min`:** `distance_km` (`0.6687`), `prep_time_min` (`0.3461`), and `rider_load` (`0.2292`).

### Data Quality Dimensions
| Dimension | Raw Defect & Count | Cleaning Step That Fixes It |
| --- | --- | --- |
| Accuracy | Impossible item counts (`items == 0`: 25 rows) and negative distances (`distance_km < 0`: 15 rows) | Step 4 removes rows with `items == 0` or `distance_km < 0` |
| Completeness | Missing cells across numeric fields (1,200 raw) plus string `"NA"` in `weather` (240 rows) | Step 2 converts `"NA"` to true missing; imputation in Task 4 fills remaining nulls |
| Consistency | Two timestamp formats (`dd/mm/YYYY HH:MM`: 2,400 rows), noisy/cased/spelled city names (829 noisy/variant rows), and `INR` text in `order_value_inr` (1,294 rows) | Steps 2 & 3 standardise strings/cities, parse both date formats, and cast `order_value_inr` to float |
| Timeliness | Out-of-window timestamps outside `2026-01-01 00:00` to `2026-04-30 23:59` (0 rows found) | Verified via assertion check after Step 4 (`0` out-of-window rows) |

## 5. Hypothesis Tests (Imputed Training Set, `alpha = 0.05`)

1. **Weather (`clear` vs. `rain`) & `delivery_time_min`**
   - `H0`: `clear` and `rain` orders have the same `delivery_time_min` distribution / mean.
   - `H1`: `clear` and `rain` orders differ in `delivery_time_min`.
   - Shapiro-Wilk (500 sample each): `clear` `W = 0.9628, p = 3.6995e-09`; `rain` `W = 0.9885, p = 0.0005`. Because normality is rejected, Mann-Whitney U is the primary test: `U = 1889859.0, p = 5.2023e-299` (Welch's t-test also shown for reference: `t = -45.7606, p = 0.0`; means: `clear = 37.988`, `rain = 55.542`).
   - **Decision:** Reject `H0` — rainy weather significantly increases delivery times, so ETA estimates and rider buffers need weather adjustments during rain.

2. **City & `delivery_time_min`**
   - `H0`: Mean/median `delivery_time_min` is equal across all five cities.
   - `H1`: At least one city differs in `delivery_time_min`.
   - Shapiro-Wilk tests reject normality (`p < 0.05`), so Kruskal-Wallis is appropriate alongside one-way ANOVA: `H = 263.8621, p = 4.1116e-56` (ANOVA `F = 67.7322, p = 3.6184e-57`; city means: Bengaluru `40.194`, Delhi `43.237`, Hyderabad `43.481`, Mumbai `45.485`, Pune `37.652`).
   - **Decision:** Reject `H0` — delivery times vary significantly across cities, supporting city-aware routing and SLA targets.

3. **Payment Mode & `cancelled`**
   - `H0`: `payment_mode` and `cancelled` are independent.
   - `H1`: `payment_mode` and `cancelled` are associated.
   - Chi-square test: `chi2 = 251.5521, dof = 3, p = 2.4014e-54` (observed cancelled=1: `card` 206, `cod` 268, `upi` 69, `wallet` 82; expected cancelled=1: `card` 126.27, `cod` 125.92, `upi` 315.4, `wallet` 57.41).
   - **Decision:** Reject `H0` — payment mode is strongly associated with cancellations (especially COD), though statistical association alone does not prove that payment method causes cancellations.

4. **95% Confidence Interval for Mean `delivery_time_min` & Error Definitions**
   - On `n = 9,568` training orders, sample mean = `42.0493` min, sample SD = `14.6445` min, and 95% CI = `[41.7559, 42.3427]` min.
   - A 95% confidence interval means that if we repeated the sampling and interval construction across many similar samples, roughly 95% of such intervals would contain the true population mean delivery time.
   - For Test 1 (`clear` vs. `rain`), a **Type I error** means concluding delivery time differs between `clear` and `rain` weather when there is actually no difference, while a **Type II error** means failing to detect a real difference between `clear` and `rain` delivery times.
