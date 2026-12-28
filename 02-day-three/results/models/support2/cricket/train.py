"""Builds model.joblib from patients.csv; `python3 train.py test` runs the cross-validated test instead."""
import sys
from predict import *
import lightgbm as lgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def fit(df, y):
    f = features(df)
    curved = [c for c in NUM + ["adl"]]
    stats = {"freq": f["group"].value_counts(normalize=True).to_dict(),
             "clip": {c: tuple(f[c].quantile([.002, .998])) for c in NUM},
             "fill": {c: f.groupby("group")[c].median().round(1).to_dict()
                      for c in f.columns if c not in MAY_BE_EMPTY + ["group"]}}
    X = matrix(f, f["group"], stats)
    lr = make_pipeline(
        make_column_transformer((make_pipeline(SimpleImputer(strategy="median"),
                                               SplineTransformer(n_knots=4, knots="quantile")), curved),
                                remainder="passthrough"),
        StandardScaler(), LogisticRegression(C=0.02, max_iter=500)).fit(X, y)
    gbs = [lgb.LGBMClassifier(n_estimators=350, learning_rate=0.02, num_leaves=8, min_child_samples=40,
                              subsample=.7, subsample_freq=1, colsample_bytree=.4, reg_lambda=10,
                              random_state=s, n_jobs=1, verbose=-1).fit(X, y) for s in range(4)]
    return {"stats": stats, "models": [lr, lr] + gbs}  # weights: 1/3 regression, 2/3 trees


if __name__ == "__main__":
    d = pd.read_csv(os.path.join(HERE, "patients.csv"))
    y = ((d["death"] == 0) | (d["d.time"] > 182)).astype(int).to_numpy()
    if sys.argv[1:] != ["test"]:
        joblib.dump(fit(d, y), os.path.join(HERE, "model.joblib"), compress=3)
        sys.exit()
    from sklearn.metrics import roc_auc_score as auc
    from sklearn.model_selection import StratifiedKFold
    leaky = ["death", "hospdead", "slos", "d.time", "charges", "totcst", "totmcst", "avtisst", "sfdm2"]
    rng, runs = np.random.default_rng(0), []
    for seed in (11, 12):
        p, q, folds = np.zeros(len(y)), np.zeros(len(y)), []
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(d, y):
            m = fit(d.iloc[tr], y[tr])
            new = d.iloc[te].drop(columns=leaky)
            p[te] = score(new, m)
            q[te] = score(new.astype(object).mask(rng.random(new.shape) < .15), m)
            folds.append((auc(y[te], p[te]), ((p[te] > .5) == y[te]).mean()))
        runs.append(p)
        for n, v in (("normal", p), ("15% more cells emptied", q)):
            print(seed, n, "auc %.4f acc %.4f brier %.4f" % (auc(y, v), ((v > .5) == y).mean(), ((v - y)**2).mean()))
        print("  fold sd auc/acc", np.std(folds, axis=0).round(4))
    p = np.mean(runs, 0)
    t = pd.DataFrame({"p": runs[0], "y": y, "ok": (runs[0] > .5) == y, "g": d["dzgroup"]})
    print(t.groupby(pd.cut(t.p, np.arange(0, 1.01, .1))).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")).round(3))
    for n, k in (("dz", t.g), ("age", pd.cut(d.age, [0, 50, 65, 75, 120])), ("sex", d.sex), ("race", d.race)):
        print(t.groupby(k).apply(lambda s: pd.Series({"n": len(s), "auc": auc(s.y, s.p), "acc": s.ok.mean(), "alive": s.y.mean(), "pred": s.p.mean()})).round(3))
    # importance: AUC lost when a group of columns is shuffled in held-out patients
    cut = np.arange(len(y)) % 4 == 0
    m = fit(d[~cut], y[~cut]); T = d[cut].reset_index(drop=True); base = auc(y[cut], score(T, m))
    for n, cs in {"disease": ["dzgroup", "dzclass"], "ca": ["ca"], "age": ["age"], "aps": ["aps"], "coma": ["scoma"],
                  "dnr": ["dnr", "dnrday"], "adl": ["adlsc", "adls", "adlp"], "comorb": ["num.co"], "hday": ["hday"], "sex": ["sex"],
                  "vitals": ["meanbp", "hrt", "resp", "temp", "pafi"], "kidney": ["crea", "bun", "urine"], "bili": ["bili"], "alb": ["alb"],
                  "wbc,na,ph,glu": ["wblc", "sod", "ph", "glucose"], "diab/dement": ["diabetes", "dementia"]}.items():
        L = []
        for s in range(5):
            S = T.copy(); S[cs] = T[cs].sample(frac=1, random_state=s).to_numpy(); L.append(base - auc(y[cut], score(S, m)))
        print("%-14s %.4f" % (n, np.mean(L)))
