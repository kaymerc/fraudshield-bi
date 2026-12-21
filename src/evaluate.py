"""Recompute the FraudShield BI results from the raw data and check the published figures.

Usage: python src/evaluate.py [--data data] [--out outputs/verification]
Exits with an error if a published figure does not reproduce.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

NUMERIC = ["amt", "transaction_hour", "customer_age", "city_pop", "customer_merchant_distance"]
CATEGORICAL = ["category", "gender"]
RAW = ["trans_date_trans_time", "category", "amt", "gender", "lat", "long", "city_pop",
       "dob", "merch_lat", "merch_long", "is_fraud"]
# scenario: (cost per false positive, multiplier on missed fraud dollars)
SCENARIOS = {"Low": (5, 1.0), "Moderate": (15, 1.5), "High": (30, 2.0)}
ORIGINAL_GRID = [i / 10 for i in range(1, 10)]
FINE_GRID = [i / 200 for i in range(1, 200)]


def load(path):
    df = pd.read_csv(path, usecols=RAW, parse_dates=["trans_date_trans_time", "dob"])
    when = df["trans_date_trans_time"]
    df["transaction_hour"] = when.dt.hour
    df["customer_age"] = when.dt.year - df["dob"].dt.year
    lat1, lon1, lat2, lon2 = (np.radians(df[c]) for c in ("lat", "long", "merch_lat", "merch_long"))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    df["customer_merchant_distance"] = 3958.8 * 2 * np.arcsin(np.sqrt(h))
    return df


def features(df, columns=None, mean=0.0, std=1.0):
    x = pd.concat([(df[NUMERIC] - mean) / std, pd.get_dummies(df[CATEGORICAL]).astype(float)], axis=1)
    return x if columns is None else x.reindex(columns=columns, fill_value=0.0)


def score(prob, y, amount, threshold):
    flagged = prob >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    return {"threshold": threshold, "false_positives": fp, "false_negatives": fn, "true_positives": tp,
            "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn),
            "missed_fraud_amount": round(float(amount[~flagged & (y == 1)].sum()), 2)}


def cheapest(rows, scenario):
    fp_cost, multiplier = SCENARIOS[scenario]
    costed = [{**r, "estimated_total_cost":
               round(r["false_positives"] * fp_cost + r["missed_fraud_amount"] * multiplier, 2)} for r in rows]
    return min(costed, key=lambda r: r["estimated_total_cost"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/verification")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, test = load(Path(args.data) / "fraudTrain.csv"), load(Path(args.data) / "fraudTest.csv")
    both = {"train": train, "test": test}
    pop = [{"split": k, "transactions": len(d), "fraud": int(d.is_fraud.sum())} for k, d in both.items()]
    pop.append({"split": "total", "transactions": len(train) + len(test),
                "fraud": pop[0]["fraud"] + pop[1]["fraud"]})
    population = pd.DataFrame(pop)
    population["fraud_percent"] = (population.fraud / population.transactions * 100).round(4)
    population.to_csv(out / "population.csv", index=False)

    y_train, y, amount = train.is_fraud.values, test.is_fraud.values, test.amt.values
    mean, std = train[NUMERIC].mean(), train[NUMERIC].std(ddof=0)
    x_lr, x_gb = features(train, mean=mean, std=std), features(train)
    probabilities = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, solver="liblinear", random_state=42)
        .fit(x_lr.values, y_train).predict_proba(features(test, x_lr.columns, mean, std).values)[:, 1],
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=150, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)
        .fit(x_gb.values, y_train).predict_proba(features(test, x_gb.columns).values)[:, 1],
    }

    models, thresholds, costs = [], [], []
    for name, prob in probabilities.items():
        models.append({"model": name, **score(prob, y, amount, 0.5),
                       "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob)})
        for grid_name, grid in (("original 0.1 steps", ORIGINAL_GRID), ("finer 0.005 steps", FINE_GRID)):
            rows = [score(prob, y, amount, t) for t in grid]
            if grid is ORIGINAL_GRID:
                thresholds += [{"model": name, **r} for r in rows]
            costs += [{"model": name, "grid": grid_name, "scenario": s, **cheapest(rows, s)} for s in SCENARIOS]
    models = pd.DataFrame(models)
    costs = pd.DataFrame(costs)
    models.to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "thresholds.csv", index=False)
    costs.to_csv(out / "lowest_cost_thresholds.csv", index=False)

    m = models.set_index("model")
    lr, gb = m.loc["Logistic Regression"], m.loc["Gradient Boosting"]
    gb_cost = costs[(costs.model == "Gradient Boosting") & (costs.grid == "original 0.1 steps")]
    checks = {
        "1,852,394 total transactions": population.transactions.iloc[2] == 1852394,
        "0.5789% training fraud": population.fraud_percent.iloc[0] == 0.5789,
        "0.5210% overall fraud": population.fraud_percent.iloc[2] == 0.5210,
        "GB precision 91.14%": round(gb.precision, 4) == 0.9114,
        "GB recall 78.18%": round(gb.recall, 4) == 0.7818,
        "GB 163 false positives": gb.false_positives == 163,
        "LR 67,204 false positives": lr.false_positives == 67204,
        "GB lowest tested costs": sorted(gb_cost.estimated_total_cost.round()) == [56397, 93392, 136253],
    }
    print(population.to_string(index=False), "\n\n", models.round(4).to_string(index=False), "\n\n",
          costs.round(4).to_string(index=False), "\n", sep="")
    for label, ok in checks.items():
        print("PASS" if ok else "FAIL", label)
    if not all(checks.values()):
        raise SystemExit("A published figure did not reproduce.")


if __name__ == "__main__":
    main()
