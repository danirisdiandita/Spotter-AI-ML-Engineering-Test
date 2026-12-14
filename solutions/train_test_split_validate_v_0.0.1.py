"""Time-ordered 80/20 holdout for a gradient-boosted model on log(posted_rate).

Train = earliest 80% of loads (cut on a day boundary), evaluated with day-grouped
TimeSeriesSplit CV. Test = latest 20%, scored once after refitting on all of train.
Then a feature ablation: add feature groups one at a time and score each set the same way.

Usage: python solutions/train_test_split_validate_v_0.0.1.py [path/to/train-test.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "train-test.csv")
TEST_FRACTION = 0.20
N_SPLITS = 5
DROP_TRAIN_ANOMALIES = True
ANOMALY_BAND = (0.65, 1.6)

CATEGORICAL = ["pickup", "delivery", "equipment"]
NUMERIC = ["log_distance", "weight", "market_index", "quote_signal",
           "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
           "days_since_start", "day_of_week"]
FEATURES = CATEGORICAL + NUMERIC

FEATURE_STEPS = [
    ("distance only", ["log_distance"]),
    ("+ equipment", ["equipment"]),
    ("+ quote_signal", ["quote_signal"]),
    ("+ market_index", ["market_index"]),
    ("+ weight, date, lat/lon", ["weight", "days_since_start", "day_of_week",
                                 "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]),
    ("+ pickup, delivery city", ["pickup", "delivery"]),
]
assert sorted(sum((cols for _, cols in FEATURE_STEPS), [])) == sorted(FEATURES), "ablation must end at FEATURES"

MODEL_PARAMS = dict(
    loss="squared_error", learning_rate=0.05, max_iter=3000, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, categorical_features="from_dtype",
    early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=0,
)


def load(path):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values(["date", "load_id"], kind="stable")
    df["weight"] = df.weight.abs()
    df["log_distance"] = np.log(df.distance)
    df["days_since_start"] = (df.date - df.date.min()).dt.days
    df["day_of_week"] = df.date.dt.dayofweek
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    df["y"] = np.log(df.posted_rate)
    return df.reset_index(drop=True)


def split_by_date(df, test_fraction):
    cutoff = df.date.iloc[int(len(df) * (1 - test_fraction))]
    return df[df.date < cutoff].reset_index(drop=True), df[df.date >= cutoff].reset_index(drop=True)


def anomaly_mask(frame, reference):
    """True where $/mi sits outside ANOMALY_BAND × the reference median for its distance bin and equipment."""
    edges = np.unique(np.quantile(reference.distance, np.linspace(0, 1, 41)))
    def bins(d):
        return np.clip(np.digitize(d, edges[1:-1]), 0, len(edges) - 2)
    rpm_ref = reference.posted_rate / reference.distance
    med = rpm_ref.groupby([bins(reference.distance), reference.equipment.astype(str)]).median()
    keys = list(zip(bins(frame.distance), frame.equipment.astype(str)))
    expected = np.array([med.get(k, np.nan) for k in keys])
    ratio = (frame.posted_rate / frame.distance).to_numpy() / expected
    return ~((ratio > ANOMALY_BAND[0]) & (ratio < ANOMALY_BAND[1]))


def metrics(y_log_true, y_log_pred):
    true, pred = np.exp(y_log_true), np.exp(y_log_pred)
    ss_res = np.sum((y_log_true - y_log_pred) ** 2)
    ss_tot = np.sum((y_log_true - y_log_true.mean()) ** 2)
    return {
        "MAPE_%": 100 * np.mean(np.abs(pred - true) / true),
        "MdAPE_%": 100 * np.median(np.abs(pred - true) / true),
        "MAE_$": np.mean(np.abs(pred - true)),
        "RMSE_$": np.sqrt(np.mean((pred - true) ** 2)),
        "R2_log": 1 - ss_res / ss_tot,
        "typical_err_%": 100 * (np.exp(np.sqrt(np.mean((y_log_true - y_log_pred) ** 2))) - 1),
    }


def fit(train, features=FEATURES):
    if DROP_TRAIN_ANOMALIES:
        train = train[~anomaly_mask(train, train)]
    return HistGradientBoostingRegressor(**MODEL_PARAMS).fit(train[features], train.y)


def time_series_cv(train, features=FEATURES, exclude_anomalies=False):
    days = np.sort(train.date.unique())
    rows = []
    for k, (tr_days, va_days) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(days), start=1):
        tr = train[train.date.isin(days[tr_days])]
        va = train[train.date.isin(days[va_days])]
        if exclude_anomalies:
            va = va[~anomaly_mask(va, tr)]
        model = fit(tr, features)
        m = metrics(va.y.to_numpy(), model.predict(va[features]))
        m.update(fold=k, train_end=pd.Timestamp(days[tr_days[-1]]).date(),
                 valid=f"{pd.Timestamp(days[va_days[0]]).date()}..{pd.Timestamp(days[va_days[-1]]).date()}",
                 n_train=len(tr), n_valid=len(va), iters=model.n_iter_)
        rows.append(m)
    return pd.DataFrame(rows).set_index("fold")


def main():
    df = load(SRC)
    train, test = split_by_date(df, TEST_FRACTION)
    print(f"train: {len(train):,} rows  {train.date.min().date()} .. {train.date.max().date()}")
    print(f"test : {len(test):,} rows  {test.date.min().date()} .. {test.date.max().date()}"
          f"  ({len(test) / len(df):.1%} of data)")
    assert train.date.max() < test.date.min(), "train and test overlap in time"

    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:,.4f}".format)
    cv = time_series_cv(train)
    print(f"\n== TimeSeriesSplit CV on train ({N_SPLITS} folds, split on day boundaries) ==")
    print(cv[["train_end", "valid", "n_train", "n_valid", "iters", "MAPE_%", "MdAPE_%", "MAE_$", "RMSE_$", "R2_log"]])
    print("mean:", {k: round(v, 4) for k, v in cv[["MAPE_%", "MdAPE_%", "MAE_$", "RMSE_$", "R2_log"]].mean().items()})

    model = fit(train)
    pred = model.predict(test[FEATURES])
    clean = ~anomaly_mask(test, train)
    report = pd.DataFrame({
        f"all test rows (n={len(test):,})": metrics(test.y.to_numpy(), pred),
        f"excluding anomaly bands (n={int(clean.sum()):,})": metrics(test.y.to_numpy()[clean], pred[clean]),
    })
    print(f"\n== Holdout test: latest {TEST_FRACTION:.0%} (model refit on all train, {model.n_iter_} iters) ==")
    print(report)

    by_month = pd.DataFrame({
        str(month): metrics(test.y.to_numpy()[idx], pred[idx])
        for month, idx in test[clean].groupby(test.date.dt.to_period("M")).indices.items()
        for idx in [np.flatnonzero(clean)[idx]]
    }).T
    print("\n== Holdout test by month, excluding anomaly bands ==")
    print(by_month)

    print("\n== Feature ablation, excluding anomaly bands (CV mean over folds | holdout test) ==")
    print(ablation(train, test))


def ablation(train, test):
    clean_test = test[~anomaly_mask(test, train)]
    features, rows = [], []
    for label, added in FEATURE_STEPS:
        features = features + added
        cv = time_series_cv(train, features, exclude_anomalies=True)
        model = fit(train, features)
        t = metrics(clean_test.y.to_numpy(), model.predict(clean_test[features]))
        rows.append({"features": label,
                     "cv_R2_log": cv.R2_log.mean(), "cv_typical_err_%": cv["typical_err_%"].mean(),
                     "cv_worst_fold_MdAPE_%": cv["MdAPE_%"].max(),
                     "test_R2_log": t["R2_log"], "test_typical_err_%": t["typical_err_%"],
                     "test_MdAPE_%": t["MdAPE_%"]})
    return pd.DataFrame(rows).set_index("features")


if __name__ == "__main__":
    main()
