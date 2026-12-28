"""Rebuilds the model from patients.csv.  python3 train.py eval  -> honest test;  python3 train.py -> final model"""
import sys, json, time
from predict import *
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import roc_auc_score as A
SETS = [(dict(num_leaves=12, learning_rate=.03, min_child_samples=100, feature_fraction=.4, lambda_l2=20), 300),
        (dict(num_leaves=40, learning_rate=.02, min_child_samples=150, feature_fraction=.25, lambda_l2=50), 350)]

def rate_tables(k, y, m=30):
    pr = float(y.mean()); t = {}
    for col in RATE_COLS:
        s = pd.Series(y).groupby(k[col].values).agg(["sum", "count"])
        t[col] = ((s["sum"] + m * pr) / (s["count"] + m)).to_dict()
    return {"overall": pr, "table": t}

def mask(raw, seed, top=.3, fixed=None):
    r = np.random.default_rng(seed); raw = raw.copy()
    rate = np.full(len(raw), fixed) if fixed is not None else r.uniform(0, top, len(raw))
    for col in USED: raw.loc[r.random(len(raw)) < rate, col] = ""
    return raw

def fit(raw, y, g, aug=True, drop=()):
    ok = ~died(clean(raw)); raw = raw[ok].reset_index(drop=True); y = y[ok]; g = g[ok]
    raw = raw.assign(**{d: "" for d in drop})
    c = clean(raw); k = categories(c); full = rate_tables(k, y)
    copies = [c] + ([clean(mask(raw, 1))] if aug else [])
    X = [None] * len(copies)
    for i, j in GroupKFold(5).split(y, groups=g):       # rates for a row never use that patient's own outcome
        t = rate_tables(k.iloc[i], y[i])
        for n, cc in enumerate(copies):
            f = features(cc.iloc[j], t); X[n] = f if X[n] is None else pd.concat([X[n], f])
    X = pd.concat([x.sort_index() for x in X]); Y = np.tile(y, len(copies))
    w = np.r_[np.ones(len(y)), np.full(len(y) * (len(copies) - 1), .3)]
    ms = [lgb.train(dict(p, objective="binary", num_threads=1, verbose=-1, seed=s, bagging_fraction=.7, bagging_freq=1),
          lgb.Dataset(X.values, Y, weight=w, feature_name=[f"f{i}" for i in range(X.shape[1])]), n) for s, (p, n) in enumerate(SETS)]
    return full, ms

def score(raw, full, ms):
    c = clean(raw); x = features(c, full).values
    return np.where(died(c), 0, np.mean([m.predict(x) for m in ms], axis=0))

if __name__ == "__main__":
    raw = read_csv("patients.csv"); y = (raw.readmitted == "<30").astype(int).values; g = raw.patient_nbr.values
    if "eval" in sys.argv:
        dev, ho = next(GroupShuffleSplit(1, test_size=.15, random_state=7).split(y, groups=g))
        R = raw.iloc[ho].reset_index(drop=True)
        for aug in (False, True):
            t = time.time(); full, ms = fit(raw.iloc[dev].reset_index(drop=True), y[dev], g[dev], aug)
            p = score(R, full, ms); v = y[ho]; b = np.random.default_rng(0)
            print("aug", aug, "HOLDOUT n", len(v), "auc", round(A(v, p), 4), "acc", ((p > .5) == v).mean(), "always-no", 1 - v.mean(),
                  "mean p", p.mean(), "rate", v.mean(), "n>.5", (p > .5).sum(), round(time.time() - t))
            for q in (.05, .1, .2): print("  blanks", q, round(A(v, score(mask(R, 5, fixed=q), full, ms)), 4))
        d = died(clean(R)); print("alive only auc", A(v[~d], p[~d]))
        first = ~raw.iloc[ho].reset_index(drop=True).assign(e=R.encounter_id.astype(int)).sort_values("e").duplicated("patient_nbr").sort_index().values
        print("one stay per patient auc", A(v[first], p[first]), "rate", v[first].mean())
        bs = []
        for _ in range(500):
            i = b.integers(0, len(v), len(v)); bs.append(A(v[i], p[i]))
        print("auc 95%", np.percentile(bs, [2.5, 97.5]))
        o = np.argsort(-p)
        for f in (.05, .1, .2, .5):
            n = int(f * len(p)); print("top", f, "n", n, "cut", round(p[o[n]], 3), "rate", round(v[o[:n]].mean(), 3), "caught", round(v[o[:n]].sum() / v.sum(), 3))
        print(pd.DataFrame(dict(b=pd.cut(p, [-1, .05, .08, .11, .15, .2, .3, .5, 1]), p=p, v=v)).groupby("b", observed=False).agg(n=("v", "size"), said=("p", "mean"), real=("v", "mean")).round(3))
        for col in ["gender", "race", "age"]:
            print({k: (len(i), round(A(v[i], p[i]), 3), round(p[i].mean(), 3), round(v[i].mean(), 3)) for k, i in R.groupby(col).indices.items() if v[i].sum() > 30})
    else:
        full, ms = fit(raw, y, g)
        full["models"] = [f"model_{i}.txt" for i in range(len(ms))]
        for f, m in zip(full["models"], ms): m.save_model(f)
        json.dump(full, open("model_rates.json", "w"))
