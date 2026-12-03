import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test

EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def run_part_a():
    raw_df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean_df, step_logs = clean_orders(raw_df)

    assert int(clean_df.duplicated().sum()) == 0
    assert set(clean_df["city"].unique()) == EXPECTED_CITIES
    assert (clean_df["items"] >= 1).all()
    non_null_dist = clean_df["distance_km"].dropna()
    assert (non_null_dist > 0).all()
    min_ts = pd.Timestamp("2026-01-01 00:00:00")
    max_ts = pd.Timestamp("2026-04-30 23:59:59")
    assert ((clean_df["order_ts"] >= min_ts) & (clean_df["order_ts"] <= max_ts)).all()
    assert pd.api.types.is_numeric_dtype(clean_df["order_value_inr"])

    print(f"CLEANED_ROW_COUNT: {len(clean_df)}")
    for s in step_logs:
        print(f"STEP_LOG | {s['step']} | rows={s['rows']} | missing={s['missing_cells']}")

    train_df, test_df = train_test_split(
        clean_df,
        test_size=0.20,
        random_state=42,
        stratify=clean_df["cancelled"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    train_flagged, test_flagged, outlier_info = flag_outliers(train_df, test_df)
    train_imp, test_imp, imp_info = impute_train_test(train_flagged, test_flagged)

    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    print("OUTLIER_INFO:", outlier_info)
    print("IMPUTATION_INFO:", imp_info)

    rest_df = pd.read_csv("data/restaurants.csv")
    cust_df = pd.read_csv("data/customers.csv").rename(columns={"city": "city_cust"})

    merged = train_imp.merge(
        rest_df,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    ).merge(
        cust_df,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    assert (merged["_merge_restaurant"] == "both").all()
    assert (merged["_merge_customer"] == "both").all()

    merged["over_60"] = (merged["delivery_time_min"] > 60).astype(float)
    pct_over_60_pd = merged.groupby("city", as_index=False)["over_60"].mean().assign(pct_over_60=lambda x: x["over_60"] * 100)
    matrix_pd = merged.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean")

    eta_arr = train_imp["delivery_time_min"].to_numpy(dtype=float)
    city_arr = train_imp["city"].to_numpy(dtype=str)
    weather_arr = train_imp["weather"].to_numpy(dtype=str)

    cities_sorted = sorted(EXPECTED_CITIES)
    weathers_order = ["clear", "rain", "heavy_rain"]

    pct_over_60_np = {}
    for c in cities_sorted:
        mask = city_arr == c
        pct_over_60_np[c] = float(np.mean(eta_arr[mask] > 60.0) * 100.0)

    matrix_np = np.zeros((len(cities_sorted), len(weathers_order)), dtype=float)
    for i, c in enumerate(cities_sorted):
        for j, w in enumerate(weathers_order):
            matrix_np[i, j] = float(np.mean(eta_arr[(city_arr == c) & (weather_arr == w)]))

    pct_pd_map = dict(zip(pct_over_60_pd["city"], pct_over_60_pd["pct_over_60"]))
    max_diff_pct = max(abs(pct_pd_map[c] - pct_over_60_np[c]) for c in cities_sorted)
    matrix_pd_aligned = matrix_pd.loc[cities_sorted, weathers_order].to_numpy(dtype=float)
    max_diff_mat = float(np.max(np.abs(matrix_pd_aligned - matrix_np)))

    assert max_diff_pct < 1e-6 and max_diff_mat < 1e-6
    print(f"NUMPY_PARITY_MAX_DIFF: pct={max_diff_pct:.2e}, matrix={max_diff_mat:.2e}")
    print("PCT_OVER_60_BY_CITY:", {k: round(v, 4) for k, v in pct_over_60_np.items()})
    print("MEAN_ETA_MATRIX:", np.round(matrix_np, 4).tolist())

    eta_raw_skew = float(stats.skew(train_df["delivery_time_min"], bias=False))
    eta_log_skew = float(stats.skew(np.log1p(train_df["delivery_time_min"]), bias=False))
    val_raw_skew = float(stats.skew(train_df["order_value_inr"], bias=False))
    val_log_skew = float(stats.skew(np.log1p(train_df["order_value_inr"]), bias=False))

    corr_df = train_imp.select_dtypes(include=[np.number]).corr(numeric_only=True)["delivery_time_min"].drop("delivery_time_min")
    top3_corr = corr_df.reindex(corr_df.abs().sort_values(ascending=False).index).head(3)

    dup_count = int(raw_df.duplicated().sum())
    zero_items_count = int((pd.to_numeric(raw_df["items"], errors="coerce") == 0).sum())
    neg_dist_count = int((pd.to_numeric(raw_df["distance_km"], errors="coerce") < 0).sum())
    na_weather_str_count = int((raw_df["weather"].astype(str).str.strip() == "NA").sum())
    missing_cells_raw = int(raw_df[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())
    dmy_count = int(raw_df["order_ts"].astype(str).str.contains("/", regex=False).sum())
    city_noisy_count = int((raw_df["city"].astype(str).str.strip() != raw_df["city"].astype(str)).sum() + raw_df["city"].astype(str).str.contains("Bangalore", case=False, regex=False).sum())
    val_str_count = int(raw_df["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())
    out_of_window_count = int(((clean_df["order_ts"] < min_ts) | (clean_df["order_ts"] > max_ts)).sum())

    print("EDA_SKEW:", {
        "eta_raw": round(eta_raw_skew, 4),
        "eta_log1p": round(eta_log_skew, 4),
        "val_raw": round(val_raw_skew, 4),
        "val_log1p": round(val_log_skew, 4),
    })
    print("TOP3_CORR_WITH_ETA:", {k: round(float(v), 4) for k, v in top3_corr.items()})
    print("QUALITY_COUNTS:", {
        "dup_rows": dup_count,
        "zero_items": zero_items_count,
        "neg_dist": neg_dist_count,
        "na_weather_str": na_weather_str_count,
        "missing_cells_raw": missing_cells_raw,
        "dmy_dates": dmy_count,
        "city_noisy": city_noisy_count,
        "val_str_inr": val_str_count,
        "out_of_window": out_of_window_count,
    })

    rng = np.random.default_rng(42)
    clear_vals = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_vals = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    s_clear = rng.choice(clear_vals, size=500, replace=False)
    s_rain = rng.choice(rain_vals, size=500, replace=False)

    sw_clear_stat, sw_clear_p = stats.shapiro(s_clear)
    sw_rain_stat, sw_rain_p = stats.shapiro(s_rain)
    mw_stat, mw_p = stats.mannwhitneyu(clear_vals, rain_vals, alternative="two-sided")
    t_stat, t_p = stats.ttest_ind(clear_vals, rain_vals, equal_var=False)

    city_groups = [grp["delivery_time_min"].to_numpy() for _, grp in train_imp.groupby("city")]
    anova_stat, anova_p = stats.f_oneway(*city_groups)
    kw_stat, kw_p = stats.kruskal(*city_groups)

    ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, dof, expected_df = stats.chi2_contingency(ct)

    n_eta = len(eta_arr)
    mean_eta = float(np.mean(eta_arr))
    sd_eta = float(np.std(eta_arr, ddof=1))
    se_eta = sd_eta / np.sqrt(n_eta)
    ci_low = mean_eta - 1.96 * se_eta
    ci_high = mean_eta + 1.96 * se_eta

    print("TEST_1_WEATHER_ETA:", {
        "shapiro_clear": (round(float(sw_clear_stat), 4), float(sw_clear_p)),
        "shapiro_rain": (round(float(sw_rain_stat), 4), float(sw_rain_p)),
        "mannwhitney_u": float(mw_stat),
        "mannwhitney_p": float(mw_p),
        "welch_t": round(float(t_stat), 4),
        "welch_p": float(t_p),
        "clear_mean": round(float(np.mean(clear_vals)), 3),
        "rain_mean": round(float(np.mean(rain_vals)), 3),
    })
    print("TEST_2_CITY_ETA:", {
        "anova_f": round(float(anova_stat), 4),
        "anova_p": float(anova_p),
        "kruskal_h": round(float(kw_stat), 4),
        "kruskal_p": float(kw_p),
        "city_means": {k: round(float(v), 3) for k, v in train_imp.groupby("city")["delivery_time_min"].mean().items()},
    })
    print("TEST_3_PAYMENT_CANCEL:", {
        "chi2": round(float(chi2_stat), 4),
        "p_value": float(chi2_p),
        "dof": int(dof),
        "observed": ct.to_dict(),
        "expected": pd.DataFrame(expected_df, index=ct.index, columns=ct.columns).round(2).to_dict(),
    })
    print("TEST_4_ETA_CI:", {
        "n": n_eta,
        "mean": round(mean_eta, 4),
        "sd": round(sd_eta, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
    })


if __name__ == "__main__":
    run_part_a()
