"""Rebuilds model.json from patients.csv, and prints the checks quoted in report.md."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from features import build
from predict import predict
warnings.filterwarnings("ignore")

def fit(X, y):
    lo, hi, m, s = X.min(), X.max(), X.mean(), X.std()
    Z = IterativeImputer(max_iter=8, random_state=0).fit_transform((X - m) / s)
    lr = LogisticRegression(C=0.05, max_iter=2000).fit(Z, y)
    return {"columns": list(X.columns), "min": lo.tolist(), "max": hi.tolist(), "mean": m.tolist(), "sd": s.tolist(),
            "fill_mean": Z.mean(0).tolist(), "fill_cov": np.cov(Z.T).tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}

if __name__ == "__main__":
    d = pd.read_csv("patients.csv"); arr = pd.to_datetime(d.arrival_date)
    y = (~((pd.to_datetime(d.death_date) - arr).dt.days <= 182)).astype(int).to_numpy()
    X = build(d)
    for c in ["palliative_team", "feeding_tube"]:
        k = d[c] == "yes"; print(c, "by day 3 among yes:", round(X[c + "_by_d3"][k].mean(), 3))
    json.dump(fit(X, y), open("model.json", "w"))
    show = lambda n, y, p: print(f"{n:32s} n={len(y)} auc={roc_auc_score(y, p):.4f} acc={((p >= .5) == y).mean():.4f} brier={brier_score_loss(y, p):.4f}")
    P = np.zeros((3, len(y))); Pm = np.zeros(len(y)); rng = np.random.default_rng(0)
    Xm = X.mask(rng.random(X.shape) < .15)
    for i, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=7).split(X, y)):
        mod = fit(X.iloc[a], y[a]); P[i // 5, b] = predict(X.iloc[b], mod)
        if i < 5: Pm[b] = predict(Xm.iloc[b], mod)
    for r in range(3): show(f"cv repeat {r}", y, P[r])
    p = P[0]; show("cv, extra 15% cells emptied", y, Pm)
    for yr, k in d.groupby(arr.dt.year).groups.items():
        if yr < 2024: show(f"cv {yr}", y[k], p[k])
    for cut in ["2022-07-01", "2023-01-01", "2023-04-01"]:
        t = (arr < cut).to_numpy(); u = ~t; show("train before / test after " + cut, y[u], predict(X[u], fit(X[t], y[t])))
    q = pd.cut(p, np.linspace(0, 1, 11)); print(pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q").agg(said=("p", "mean"), true=("y", "mean"), n=("y", "size")).round(3))
    for c in ["main_problem", "sex", "lives"]:
        print(pd.DataFrame({"g": d[c], "p": p, "y": y, "ok": (p >= .5) == y}).groupby("g").mean().round(3))
    for t in [.1, .9]:
        k = p < t if t < .5 else p > t; print("beyond", t, k.sum(), y[k].mean())
    # importance: loss in held-out AUC when a group is left out; and the simple death/survival pattern
    base = lambda c: c.split("=")[0]
    groups = {"age": ["age"], "problem": ["main_problem"], "kidney": ["egfr_d3"], "pall": ["palliative_team_by_d3"], "tube": ["feeding_tube_by_d3"],
      "breath/oxygen": ["breaths_d1", "breaths_d3", "oxygen_d3"], "pulse/bp": ["pulse_d1", "pulse_d3", "upper_pressure_d3"], "lactate": ["lactate_d3"],
      "confusion": ["confused_d3"], "albumin/nutrition": ["albumin_d3", "nutrition_score", "weight_kg"], "infection": ["crp_d3", "fever_days_d1_d3"],
      "frailty": ["walks_unaided", "falls_last_year", "lives", "long_term_conditions", "home_medicines", "earlier_stay_days"], "sex": ["sex"], "arrival": ["arrival"]}
    from sklearn.model_selection import StratifiedKFold
    cv = list(StratifiedKFold(5, shuffle=True, random_state=7).split(X, y))
    mod = json.load(open("model.json")); Z = ((X - mod["mean"]) / mod["sd"]).fillna(0) * mod["coef"]
    for g, cs in groups.items():
        dc = [c for c in X if base(c) in cs]; pp = np.zeros(len(y))
        for a, b in cv: pp[b] = predict(X.drop(columns=dc).iloc[b], fit(X.drop(columns=dc).iloc[a], y[a]))
        print(f"{g:20s} auc without {roc_auc_score(y, pp):.4f}  typical push (log-odds) {Z[dc].sum(axis=1).std():.3f}")
