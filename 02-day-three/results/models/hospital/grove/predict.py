"""Chance that a patient is alive 182 days after arrival, using only what is known by the end of day 3.
Run:  python3 predict.py new_patients.csv out.csv      (needs model.json next to this file)"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
YES = {"yes": 1.0, "no": 0.0}


def by_day3(d, what):
    """1 if `what` first happened on day 1-3, 0 if not, empty if it cannot be told."""
    day = lambda c: pd.to_datetime(d[c].astype("string").str.strip(), errors="coerce", format="mixed")
    offset = (day(what + "_date") - day("arrival_date")).dt.days
    flag = d[what].astype("string").str.strip().str.lower().map(YES).astype(float)
    has_date = day(what + "_date").notna()
    out = np.where(offset.notna(), (offset <= 2).astype(float), np.where(has_date | (flag == 1), np.nan, 0.0))
    return out.astype(float)


def design(d, spec):
    """Turn the spreadsheet into the model's number columns; empty or unreadable cells become NaN."""
    need = spec["numeric"].keys() | spec["choice"].keys() | {"arrival_date", "palliative_team", "palliative_team_date", "feeding_tube", "feeding_tube_date"}
    d = d.reindex(columns=sorted(need))
    cols = []
    for c, s in spec["numeric"].items():
        v = pd.to_numeric(d[c], errors="coerce").astype(float).clip(s["min"], s["max"]).to_numpy()
        cols.append(np.log1p(v) if s["log"] else v)
    for c, levels in spec["choice"].items():
        t = d[c].astype("string").str.strip().str.lower()
        t = t.where(t.isin([l.lower() for l in levels]))
        for l in levels[1:]:
            cols.append(np.where(t.isna(), np.nan, (t == l.lower()).fillna(False).astype(float)))
    cols += [by_day3(d, "palliative_team"), by_day3(d, "feeding_tube")]
    return np.column_stack(cols).astype(float)


def fill(Z, m, S, w=None):
    """Fill empty cells with their expected value given the patient's own filled cells."""
    Z, N = Z.copy(), np.isnan(Z)
    var, extra = np.zeros(len(Z)), np.zeros_like(S)
    pats, inv = np.unique(N, axis=0, return_inverse=True)
    inv = inv.ravel()
    for i, miss in enumerate(pats):
        if not miss.any():
            continue
        r, o = np.where(inv == i)[0], ~miss
        B = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, miss)]).T if o.any() else np.zeros((miss.sum(), 0))
        Z[np.ix_(r, miss)] = m[miss] + (Z[np.ix_(r, o)] - m[o]) @ B.T
        R = S[np.ix_(miss, miss)] - B @ S[np.ix_(o, miss)]
        extra[np.ix_(miss, miss)] += len(r) * R
        if w is not None:
            var[r] = w[miss] @ R @ w[miss]
    return Z, extra, var


def predict(d, M):
    a = {k: np.array(M[k], float) for k in ("mean", "sd", "m", "S", "w")}
    Z = (design(d, M["spec"]) - a["mean"]) / a["sd"]
    F, _, var = fill(Z, a["m"], a["S"], a["w"])
    # uncertainty about empty cells pulls the answer towards the middle
    return 1 / (1 + np.exp(-(M["b"] + F @ a["w"]) / np.sqrt(1 + np.pi * var / 8)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Use: python3 predict.py new_patients.csv out.csv")
    with open(os.path.join(HERE, "model.json")) as f:
        model = json.load(f)
    pd.DataFrame({"p_alive_6m": predict(pd.read_csv(sys.argv[1], dtype=str, skip_blank_lines=False), model)}).to_csv(sys.argv[2], index=False)
