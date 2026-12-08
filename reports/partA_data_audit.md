# Part A — Data Foundation and Statistical Audit

## 1. Cleaning and Audit Log

| Step | Rows | Missing Cells (4 tracked cols) |
|---|---:|---:|
| Raw loaded | 12400 | 1245 |
| Cleaning step 1 (drop exact duplicates) | 12000 | 1200 |
| Cleaning step 2 (standardise strings & NA) | 12000 | 1440 |
| Cleaning step 3 (parse types & timestamps) | 12000 | 1440 |
| Cleaning step 4 (remove impossible values) | 11960 | 1437 |
| Outlier flagging (is_value_outlier on train+test) | 11960 | 1437 |
| Train-fitted imputation (train_imputed + test_imputed) | 11960 | 0 |

- Cleaned row count after step 4: **11960**

- Outlier fences on train (`order_value_inr`): Q1=406.00, Q3=1067.00, IQR=661.00, lower=-585.50, upper=2058.50. Flagged outliers: train=121, test=33.

- Imputation values fitted on train only: `distance_km` median=2.8000, `prep_time_min` median=18.2000, `rider_load` median=2.0000, `weather` mode=clear.

## 2. Joins, Groupby and NumPy Verification

| City | Weather | Mean ETA (min) | Order Count | Cancel Rate |
|---|---|---:|---:|---:|
| Bengaluru | clear | 47.74 | 1351 | 0.0511 |
| Bengaluru | heavy_rain | 61.07 | 147 | 0.1361 |
| Bengaluru | rain | 54.01 | 431 | 0.0371 |
| Delhi | clear | 47.86 | 1307 | 0.0375 |
| Delhi | heavy_rain | 60.76 | 147 | 0.1497 |
| Delhi | rain | 53.14 | 401 | 0.0249 |
| Hyderabad | clear | 47.81 | 1242 | 0.0548 |
| Hyderabad | heavy_rain | 62.97 | 127 | 0.0945 |
| Hyderabad | rain | 52.83 | 358 | 0.0475 |
| Mumbai | clear | 48.05 | 1514 | 0.0528 |
| Mumbai | heavy_rain | 60.49 | 183 | 0.1202 |
| Mumbai | rain | 53.77 | 429 | 0.0350 |
| Pune | clear | 47.83 | 1354 | 0.0510 |
| Pune | heavy_rain | 63.78 | 157 | 0.1146 |
| Pune | rain | 53.80 | 420 | 0.0452 |

- NumPy vs pandas max absolute difference: per-city >60 min share = `0.00e+00`, 5x3 mean ETA matrix = `0.00e+00`.

## 3. Exploratory Data Analysis (Training Set)

- `delivery_time_min` skewness: raw = `0.6191`, log1p = `-0.1565`.

- `order_value_inr` skewness: raw = `10.5073`, log1p = `0.6677`.

- Top 3 features correlated with `delivery_time_min`:

  - `distance_km`: r = `0.7156`
  - `prep_time_min`: r = `0.4256`
  - `rider_load`: r = `0.2057`

| Dimension | Concrete Defect | Affected Rows | Cleaning Fix |
|---|---|---:|---|
| Accuracy | Impossible `items == 0` (25) and negative `distance_km == -1.0` (15) | 40 | Removed rows with `items <= 0` or `distance_km < 0` in cleaning step 4 |
| Completeness | Missing numeric cells and string `'NA'` in `weather` | 1437 (cleaned) | Converted `'NA'` to missing in step 2 and imputed train medians/mode in `impute_train_test` |
| Consistency | Mixed date formats, city casing/spaces/`Bangalore`, `'INR '` text strings | 5400+ | Standardised strings/city and parsed both explicit date formats and float values in steps 2–3 |
| Uniqueness / Consistency | 400 exact duplicate rows in raw orders | 400 | Dropped exact duplicate rows keeping first occurrence in step 1 |

## 4. Hypothesis Tests (alpha = 0.05)

### Test i: Clear vs Rain Delivery Time (Mann-Whitney U test)

- H0: Mean/distribution of `delivery_time_min` is equal for `clear` and `rain` weather.
- H1: Mean/distribution of `delivery_time_min` differs between `clear` and `rain` weather.
- Shapiro-Wilk (n=500 each): clear p=`2.0285e-06`, rain p=`9.7560e-10`; Mann-Whitney U test stat=`89367.5000`, p=`6.0580e-15`, alpha=`0.05`.
- Decision: Reject H0 — rain and clear weather have significantly different delivery times.

### Test ii: Delivery Time Across Five Cities (Kruskal-Wallis test)

- H0: Delivery time is identical across all five cities.
- H1: At least one city differs in delivery time.
- Kruskal-Wallis test stat=`2.1167`, p=`7.1430e-01`, alpha=`0.05`.
- Decision: Fail to reject H0 — no significant difference across cities.

### Test iii: Payment Mode vs Cancellation (Chi-Square Test)

- H0: `payment_mode` and `cancelled` are independent.
- H1: `payment_mode` and `cancelled` are associated.
- Observed counts: `{0: {'card': 1854, 'cod': 1621, 'upi': 4705, 'wallet': 882}, 1: {'card': 70, 'cod': 201, 'upi': 202, 'wallet': 33}}`
- Expected counts table: `{0: {'card': 1822.25, 'cod': 1725.6442307692307, 'upi': 4647.495192307692, 'wallet': 866.6105769230769}, 1: {'card': 101.75, 'cod': 96.35576923076923, 'upi': 259.5048076923077, 'wallet': 48.38942307692308}}` (shape `(4, 2)`)
- Chi-square result: chi2=`149.0737`, dof=`3`, p=`4.1743e-32`, alpha=`0.05`.
- Decision: Reject H0 — payment mode and cancellation are significantly associated. A statistical association between payment mode and cancellation does not prove that payment mode itself causes cancellations.

### Test iv: 95% Confidence Interval for Mean Delivery Time & Error Definitions

- H0: Population mean `delivery_time_min` equals baseline reference.
- H1: Population mean `delivery_time_min` differs from baseline reference.
- Sample n=`9568`, mean=`50.1762`, SD=`12.6310`, 95% CI = `[49.9231, 50.4293]`, alpha=`0.05`.
- Decision: Across repeated samples, 95% of similarly constructed intervals will capture the true population mean delivery time; a Type I error in Test i means concluding rain changes delivery time when it actually does not, while a Type II error means missing a real rain-induced delay.
