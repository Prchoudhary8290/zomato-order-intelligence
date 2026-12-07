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

- Outlier fences on train (`order_value_inr`): Q1=404.00, Q3=1066.00, IQR=662.00, lower=-589.00, upper=2059.00. Flagged outliers: train=124, test=30.

- Imputation values fitted on train only: `distance_km` median=3.5600, `prep_time_min` median=18.2000, `rider_load` median=2.0000, `weather` mode=clear.

## 2. Joins, Groupby and NumPy Verification

| City | Weather | Mean ETA (min) | Order Count | Cancel Rate |
|---|---|---:|---:|---:|
| Bengaluru | clear | 51.68 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.0630 |
| Mumbai | clear | 51.50 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

- NumPy vs pandas max absolute difference: per-city >60 min share = `0.00e+00`, 5x3 mean ETA matrix = `0.00e+00`.

## 3. Exploratory Data Analysis (Training Set)

- `delivery_time_min` skewness: raw = `0.7173`, log1p = `-0.0730`.

- `order_value_inr` skewness: raw = `10.5778`, log1p = `0.6741`.

- Top 3 features correlated with `delivery_time_min`:

  - `distance_km`: r = `0.7820`
  - `prep_time_min`: r = `0.3703`
  - `rider_load`: r = `0.1915`

| Dimension | Concrete Defect | Affected Rows | Cleaning Fix |
|---|---|---:|---|
| Accuracy | Impossible `items == 0` (25) and negative `distance_km == -1.0` (15) | 40 | Removed rows with `items <= 0` or `distance_km < 0` in cleaning step 4 |
| Completeness | Missing numeric cells and string `'NA'` in `weather` | 1437 (cleaned) | Converted `'NA'` to missing in step 2 and imputed train medians/mode in `impute_train_test` |
| Consistency | Mixed date formats, city casing/spaces/`Bangalore`, `'INR '` text strings | 5400+ | Standardised strings/city and parsed both explicit date formats and float values in steps 2–3 |
| Timeliness | 400 exact duplicate rows in raw orders | 400 | Dropped exact duplicate rows keeping first occurrence in step 1 |

## 4. Hypothesis Tests (alpha = 0.05)

### Test i: Clear vs Rain Delivery Time (Mann-Whitney U test)

- H0: Mean/distribution of `delivery_time_min` is equal for `clear` and `rain` weather.
- H1: Mean/distribution of `delivery_time_min` differs between `clear` and `rain` weather.
- Shapiro-Wilk (n=500 each): clear p=`2.1747e-09`, rain p=`9.2317e-06`; Mann-Whitney U test stat=`89128.5000`, p=`3.9960e-15`, alpha=`0.05`.
- Decision: Reject H0 — rain and clear weather have significantly different delivery times.

### Test ii: Delivery Time Across Five Cities (Kruskal-Wallis test)

- H0: Delivery time is identical across all five cities.
- H1: At least one city differs in delivery time.
- Kruskal-Wallis test stat=`2.9936`, p=`5.5890e-01`, alpha=`0.05`.
- Decision: Fail to reject H0 — no significant difference across cities.

### Test iii: Payment Mode vs Cancellation (Chi-Square Test)

- H0: `payment_mode` and `cancelled` are independent.
- H1: `payment_mode` and `cancelled` are associated.
- Observed counts: `{0: {'card': 1841, 'cod': 1574, 'upi': 4653, 'wallet': 874}, 1: {'card': 96, 'cod': 247, 'upi': 245, 'wallet': 38}}`
- Expected counts table: `{0: {'card': 1810.2690217391305, 'cod': 1701.8584866220735, 'upi': 4577.541387959866, 'wallet': 852.3311036789298}, 1: {'card': 126.73097826086956, 'cod': 119.14151337792642, 'upi': 320.4586120401338, 'wallet': 59.668896321070235}}` (shape `(4, 2)`)
- Chi-square result: chi2=`182.2249`, dof=`3`, p=`2.9172e-39`, alpha=`0.05`.
- Decision: Reject H0 — payment mode and cancellation are significantly associated. A statistical association between payment mode and cancellation does not prove that payment mode itself causes cancellations.

### Test iv: 95% Confidence Interval for Mean Delivery Time & Error Definitions

- H0: Population mean `delivery_time_min` equals baseline reference.
- H1: Population mean `delivery_time_min` differs from baseline reference.
- Sample n=`9568`, mean=`53.9166`, SD=`14.5575`, 95% CI = `[53.6249, 54.2083]`, alpha=`0.05`.
- Decision: Across repeated samples, 95% of similarly constructed intervals will capture the true population mean delivery time; a Type I error in Test i means concluding rain changes delivery time when it actually does not, while a Type II error means missing a real rain-induced delay.
