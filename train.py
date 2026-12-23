import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

from model import EDGES, FEATURES, expand, expected_days, survival_curve

ROOT = Path(__file__).parent
SEED = 42


def censor_at(data, cutoff):
    """Show the data as it looked on the cutoff date, so training never sees the future."""
    data = data.copy()
    limit = (cutoff - data["created_date"]).dt.total_seconds() / 86400
    data["event"] = data["event"] & (data["days"] <= limit)
    data["days"] = np.minimum(data["days"], limit)
    return data


def sample(data, size):
    return data.sample(min(size, len(data)), random_state=SEED)


def brier(alive, data, horizon):
    known = data["event"] | (data["days"] >= horizon)
    truth = (data.loc[known, "days"] > horizon).to_numpy()
    predicted = alive[known.to_numpy(), EDGES.index(horizon)]
    return float(np.mean((predicted - truth) ** 2))


def km_baseline(train, test):
    curves = {}
    for name, group in train.groupby("complaint_type", observed=True):
        if len(group) >= 200:
            curves[name] = KaplanMeierFitter().fit(group["days"], group["event"])
    overall = KaplanMeierFitter().fit(train["days"], train["event"])
    table = {name: curve.survival_function_at_times(EDGES).to_numpy() for name, curve in curves.items()}
    fallback = overall.survival_function_at_times(EDGES).to_numpy()
    return np.array([table.get(name, fallback) for name in test["complaint_type"]])


def cox_baseline(train, test):
    columns = ["agency", "borough", "open_data_channel_type"]

    common = set(train["complaint_type"].value_counts().head(30).index)

    def design(data):
        frame = data[columns].astype(str)
        kind = data["complaint_type"].astype(str)
        frame["complaint_type"] = kind.where(kind.isin(common), "Other")
        frame = pd.get_dummies(frame)
        frame["repeats"] = np.log1p(data["repeats_30d"].to_numpy())
        frame["backlog"] = np.log1p(data["backlog"].to_numpy())
        return frame.astype(float)

    fit = sample(train, 40000)
    matrix = design(fit)
    matrix = matrix.loc[:, matrix.sum() > 50]
    model = CoxPHFitter(penalizer=0.1)
    model.fit(matrix.assign(days=fit["days"].to_numpy(), event=fit["event"].to_numpy()), "days", "event")
    return -model.predict_partial_hazard(design(test).reindex(columns=matrix.columns, fill_value=0)).to_numpy()


def finite(value):
    # a percentile is unknown when too many cases are still open
    return float(value) if np.isfinite(value) else None


def medians(data):
    result = {}
    for label, part in [("with_open_cases", data), ("closed_only", data[data["event"]])]:
        fit = KaplanMeierFitter().fit(part["days"], part["event"])
        result[label] = {f"p{int(q * 100)}_days": finite(fit.percentile(1 - q)) for q in (0.5, 0.9, 0.99)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--valid-start", default="2026-08-01")
    parser.add_argument("--test-start", default="2026-09-01")
    parser.add_argument("--test-end", default="2026-11-01")
    args = parser.parse_args()
    valid_start, test_start, test_end = map(pd.Timestamp, (args.valid_start, args.test_start, args.test_end))

    data = pd.read_parquet(ROOT / "data" / "complaints.parquet")
    # the first month only feeds the repeat and backlog history
    warmup = data["created_date"].min() + pd.Timedelta(days=30)
    created = data["created_date"]
    train = censor_at(sample(data[(created >= warmup) & (created < valid_start)], 300000), valid_start)
    valid = censor_at(sample(data[(created >= valid_start) & (created < test_start)], 60000), test_start)
    test = sample(data[(created >= test_start) & (created < test_end)], 40000)
    print("train", len(train), "valid", len(valid), "test", len(test))

    train_long, valid_long = expand(train), expand(valid)
    columns = FEATURES + ["step"]
    booster = lgb.train(
        {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63,
         "min_data_in_leaf": 200, "cat_smooth": 20, "seed": SEED, "verbosity": -1},
        lgb.Dataset(train_long[columns], train_long["closed"]),
        num_boost_round=1500,
        valid_sets=[lgb.Dataset(valid_long[columns], valid_long["closed"])],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )

    alive = survival_curve(booster, test)
    km = km_baseline(train, test)

    def cindex(score):
        return float(concordance_index(test["days"], score, test["event"]))

    metrics = {
        "test_rows": len(test),
        "test_open_share": float(1 - test["event"].mean()),
        "concordance": {"kaplan_meier": cindex(expected_days(km)),
                        "cox": cindex(cox_baseline(train, test)),
                        "lightgbm": cindex(expected_days(alive))},
        "brier": {f"{h}d": {"kaplan_meier": brier(km, test, h), "lightgbm": brier(alive, test, h)}
                  for h in (1, 7, 30)},
        "effect_of_dropping_open_cases": medians(data),
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    defaults = data.groupby("agency", observed=True)["backlog"].median().to_dict()
    choices = data[["agency", "complaint_type", "descriptor", "location_type"]].drop_duplicates()
    joblib.dump({"booster": booster, "choices": choices, "backlog": defaults,
                 "levels": {c: data[c].cat.categories for c in data.select_dtypes("category")}},
                ROOT / "models" / "model.joblib", compress=3)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
