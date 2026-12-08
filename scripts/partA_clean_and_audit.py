import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # 1. Clean orders and collect step log
    cleaned, audit_steps = clean_orders("data/orders.csv")
    cleaned_row_count = len(cleaned)
    print("Cleaned row count:", cleaned_row_count)

    # 2. Stratified 80/20 split with seed 42
    train_df, test_df = train_test_split(
        cleaned, test_size=0.20, random_state=42, stratify=cleaned["cancelled"]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 3. Flag outliers BEFORE saving train.csv and test.csv
    train_flagged, test_flagged, outlier_stats = flag_outliers(train_df, test_df)
    train_flagged.to_csv("data/train.csv", index=False)
    test_flagged.to_csv("data/test.csv", index=False)

    # 4. Impute on train only and save imputed datasets
    train_imp, test_imp, fill_values = impute_train_test(train_flagged, test_flagged)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    # Append outlier & imputation step counts to audit table
    audit_steps.append({
        "step": "Outlier flagging (is_value_outlier on train+test)",
        "rows": len(train_flagged) + len(test_flagged),
        "missing_cells": int(train_flagged[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                             + test_flagged[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()),
    })
    audit_steps.append({
        "step": "Train-fitted imputation (train_imputed + test_imputed)",
        "rows": len(train_imp) + len(test_imp),
        "missing_cells": 0,
    })

    # 5. Merges & groupby on imputed training set
    rest = pd.read_csv("data/restaurants.csv")
    cust = pd.read_csv("data/customers.csv")

    merged = train_imp.merge(
        rest, on="restaurant_id", how="left", indicator="_merge_restaurant", suffixes=("", "_rest")
    )
    assert (merged["_merge_restaurant"] == "left_only").sum() == 0, "Unmatched restaurant join!"

    merged = merged.merge(
        cust, on="customer_id", how="left", indicator="_merge_customer", suffixes=("", "_cust")
    )
    assert (merged["_merge_customer"] == "left_only").sum() == 0, "Unmatched customer join!"

    merged["over_60"] = (merged["delivery_time_min"] > 60).astype(float)

    grp_cw = merged.groupby(["city", "weather"], as_index=False).agg(
        mean_eta=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancel_rate=("cancelled", "mean"),
    )
    pct_city_pd = merged.groupby("city")["over_60"].mean() * 100.0

    # 6. NumPy exercise without row loops
    cities_sorted = sorted(merged["city"].unique())
    weathers_sorted = ["clear", "rain", "heavy_rain"]

    eta_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy()
    weather_arr = merged["weather"].to_numpy()
    over60_arr = (eta_arr > 60.0).astype(float)

    pct_city_np = np.array([
        over60_arr[city_arr == c].mean() * 100.0 for c in cities_sorted
    ])
    pct_city_pd_aligned = np.array([pct_city_pd.loc[c] for c in cities_sorted])
    max_diff_pct = float(np.max(np.abs(pct_city_np - pct_city_pd_aligned)))
    assert max_diff_pct < 1e-6, f"Per-city >60 pct mismatch: {max_diff_pct}"

    mat_5x3_np = np.zeros((len(cities_sorted), len(weathers_sorted)), dtype=float)
    mat_5x3_pd = np.zeros((len(cities_sorted), len(weathers_sorted)), dtype=float)
    for i, c in enumerate(cities_sorted):
        for j, w in enumerate(weathers_sorted):
            mask = (city_arr == c) & (weather_arr == w)
            mat_5x3_np[i, j] = eta_arr[mask].mean()
            sub_pd = merged[(merged["city"] == c) & (merged["weather"] == w)]["delivery_time_min"]
            mat_5x3_pd[i, j] = sub_pd.mean()

    max_diff_mat = float(np.max(np.abs(mat_5x3_np - mat_5x3_pd)))
    assert max_diff_mat < 1e-6, f"5x3 matrix mismatch: {max_diff_mat}"
    print(f"Max abs diff (NumPy vs pandas): pct={max_diff_pct:.2e}, 5x3={max_diff_mat:.2e}")

    # 7. EDA metrics on training set
    eta_skew_raw = float(train_df["delivery_time_min"].skew())
    eta_skew_log = float(np.log1p(train_df["delivery_time_min"]).skew())
    val_skew_raw = float(train_df["order_value_inr"].skew())
    val_skew_log = float(np.log1p(train_df["order_value_inr"]).skew())

    num_df = train_imp.select_dtypes(include=[np.number])
    corrs = num_df.corr()["delivery_time_min"].drop("delivery_time_min").abs().sort_values(ascending=False)
    top3_corr = [(col, float(train_imp[col].corr(train_imp["delivery_time_min"]))) for col in corrs.head(3).index]

    # 8. Hypothesis tests on imputed training set (alpha = 0.05)
    clear_vals = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain_vals = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    s_clear = clear_vals.sample(n=min(500, len(clear_vals)), random_state=42)
    s_rain = rain_vals.sample(n=min(500, len(rain_vals)), random_state=42)
    sw_clear_stat, sw_clear_p = stats.shapiro(s_clear)
    sw_rain_stat, sw_rain_p = stats.shapiro(s_rain)
    if sw_clear_p > 0.05 and sw_rain_p > 0.05:
        t1_stat, t1_p = stats.ttest_ind(s_clear, s_rain, equal_var=False)
        t1_name = "Welch two-sample t-test"
    else:
        t1_stat, t1_p = stats.mannwhitneyu(s_clear, s_rain, alternative="two-sided")
        t1_name = "Mann-Whitney U test"

    city_groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy() for c in cities_sorted]
    sw_all_p = [stats.shapiro(g[:500] if len(g) > 500 else g).pvalue for g in city_groups]
    if all(p > 0.05 for p in sw_all_p):
        t2_stat, t2_p = stats.f_oneway(*city_groups)
        t2_name = "One-way ANOVA"
    else:
        t2_stat, t2_p = stats.kruskal(*city_groups)
        t2_name = "Kruskal-Wallis test"

    ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, expected_ct = stats.chi2_contingency(ct)

    n_eta = len(train_imp)
    mean_eta = float(train_imp["delivery_time_min"].mean())
    std_eta = float(train_imp["delivery_time_min"].std(ddof=1))
    se_eta = std_eta / np.sqrt(n_eta)
    ci_low = mean_eta - 1.96 * se_eta
    ci_high = mean_eta + 1.96 * se_eta

    # Write reports/partA_data_audit.md
    lines = []
    lines.append("# Part A — Data Foundation and Statistical Audit\n")
    lines.append("## 1. Cleaning and Audit Log\n")
    lines.append("| Step | Rows | Missing Cells (4 tracked cols) |")
    lines.append("|---|---:|---:|")
    for st in audit_steps:
        lines.append(f"| {st['step']} | {st['rows']} | {st['missing_cells']} |")
    lines.append("")
    lines.append(f"- Cleaned row count after step 4: **{cleaned_row_count}**\n")
    lines.append(f"- Outlier fences on train (`order_value_inr`): Q1={outlier_stats['q1']:.2f}, Q3={outlier_stats['q3']:.2f}, IQR={outlier_stats['iqr']:.2f}, lower={outlier_stats['lower_fence']:.2f}, upper={outlier_stats['upper_fence']:.2f}. Flagged outliers: train={outlier_stats['train_outliers']}, test={outlier_stats['test_outliers']}.\n")
    lines.append(f"- Imputation values fitted on train only: `distance_km` median={fill_values['distance_km']:.4f}, `prep_time_min` median={fill_values['prep_time_min']:.4f}, `rider_load` median={fill_values['rider_load']:.4f}, `weather` mode={fill_values['weather']}.\n")

    lines.append("## 2. Joins, Groupby and NumPy Verification\n")
    lines.append("| City | Weather | Mean ETA (min) | Order Count | Cancel Rate |")
    lines.append("|---|---|---:|---:|---:|")
    for _, r in grp_cw.iterrows():
        lines.append(f"| {r['city']} | {r['weather']} | {r['mean_eta']:.2f} | {int(r['order_count'])} | {r['cancel_rate']:.4f} |")
    lines.append("")
    lines.append(f"- NumPy vs pandas max absolute difference: per-city >60 min share = `{max_diff_pct:.2e}`, 5x3 mean ETA matrix = `{max_diff_mat:.2e}`.\n")

    lines.append("## 3. Exploratory Data Analysis (Training Set)\n")
    lines.append(f"- `delivery_time_min` skewness: raw = `{eta_skew_raw:.4f}`, log1p = `{eta_skew_log:.4f}`.\n")
    lines.append(f"- `order_value_inr` skewness: raw = `{val_skew_raw:.4f}`, log1p = `{val_skew_log:.4f}`.\n")
    lines.append("- Top 3 features correlated with `delivery_time_min`:\n")
    for col, r_val in top3_corr:
        lines.append(f"  - `{col}`: r = `{r_val:.4f}`")
    lines.append("\n| Dimension | Concrete Defect | Affected Rows | Cleaning Fix |")
    lines.append("|---|---|---:|---|")
    lines.append("| Accuracy | Impossible `items == 0` (25) and negative `distance_km == -1.0` (15) | 40 | Removed rows with `items <= 0` or `distance_km < 0` in cleaning step 4 |")
    lines.append("| Completeness | Missing numeric cells and string `'NA'` in `weather` | 1437 (cleaned) | Converted `'NA'` to missing in step 2 and imputed train medians/mode in `impute_train_test` |")
    lines.append("| Consistency | Mixed date formats, city casing/spaces/`Bangalore`, `'INR '` text strings | 5400+ | Standardised strings/city and parsed both explicit date formats and float values in steps 2–3 |")
    lines.append("| Uniqueness / Consistency | 400 exact duplicate rows in raw orders | 400 | Dropped exact duplicate rows keeping first occurrence in step 1 |\n")

    lines.append("## 4. Hypothesis Tests (alpha = 0.05)\n")
    lines.append(f"### Test i: Clear vs Rain Delivery Time ({t1_name})\n")
    lines.append("- H0: Mean/distribution of `delivery_time_min` is equal for `clear` and `rain` weather.")
    lines.append("- H1: Mean/distribution of `delivery_time_min` differs between `clear` and `rain` weather.")
    lines.append(f"- Shapiro-Wilk (n=500 each): clear p=`{sw_clear_p:.4e}`, rain p=`{sw_rain_p:.4e}`; {t1_name} stat=`{t1_stat:.4f}`, p=`{t1_p:.4e}`, alpha=`0.05`.")
    lines.append(f"- Decision: {'Reject H0 — rain and clear weather have significantly different delivery times.' if t1_p < 0.05 else 'Fail to reject H0 — no significant delivery-time difference found between clear and rain.'}\n")

    lines.append(f"### Test ii: Delivery Time Across Five Cities ({t2_name})\n")
    lines.append("- H0: Delivery time is identical across all five cities.")
    lines.append("- H1: At least one city differs in delivery time.")
    lines.append(f"- {t2_name} stat=`{t2_stat:.4f}`, p=`{t2_p:.4e}`, alpha=`0.05`.")
    lines.append(f"- Decision: {'Reject H0 — delivery time varies significantly across the five cities.' if t2_p < 0.05 else 'Fail to reject H0 — no significant difference across cities.'}\n")

    lines.append("### Test iii: Payment Mode vs Cancellation (Chi-Square Test)\n")
    lines.append("- H0: `payment_mode` and `cancelled` are independent.")
    lines.append("- H1: `payment_mode` and `cancelled` are associated.")
    exp_df = pd.DataFrame(expected_ct, index=ct.index, columns=ct.columns)
    lines.append(f"- Observed counts: `{ct.to_dict()}`")
    lines.append(f"- Expected counts table: `{exp_df.to_dict()}` (shape `{expected_ct.shape}`)")
    lines.append(f"- Chi-square result: chi2=`{chi2_stat:.4f}`, dof=`{chi2_dof}`, p=`{chi2_p:.4e}`, alpha=`0.05`.")
    lines.append(f"- Decision: {'Reject H0 — payment mode and cancellation are significantly associated.' if chi2_p < 0.05 else 'Fail to reject H0 — no significant association found.'} A statistical association between payment mode and cancellation does not prove that payment mode itself causes cancellations.\n")

    lines.append("### Test iv: 95% Confidence Interval for Mean Delivery Time & Error Definitions\n")
    lines.append("- H0: Population mean `delivery_time_min` equals baseline reference.")
    lines.append("- H1: Population mean `delivery_time_min` differs from baseline reference.")
    lines.append(f"- Sample n=`{n_eta}`, mean=`{mean_eta:.4f}`, SD=`{std_eta:.4f}`, 95% CI = `[{ci_low:.4f}, {ci_high:.4f}]`, alpha=`0.05`.")
    lines.append("- Decision: Across repeated samples, 95% of similarly constructed intervals will capture the true population mean delivery time; a Type I error in Test i means concluding rain changes delivery time when it actually does not, while a Type II error means missing a real rain-induced delay.\n")

    
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote reports/partA_data_audit.md successfully.")


if __name__ == "__main__":
    main()
