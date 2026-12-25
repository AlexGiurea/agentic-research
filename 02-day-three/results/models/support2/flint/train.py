"""Rebuilds model.txt and patient_page.html from patients.csv, and re-tests the method. Run: python3 train.py"""
import json, re
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from predict import features, FEATURES, GROUPS

SEEDS = 3
BLANKED = (.1, .2, .4)  # extra training copies with this share of cells emptied, so gaps are handled well


def blank(d, share, seed):
    return d.astype(object).mask(np.random.default_rng(seed).random(d.shape) < share)


def fit(d, y):
    X = pd.concat([features(d)] + [features(blank(d, s, 100 + i)) for i, s in enumerate(BLANKED)])
    n = 1 + len(BLANKED)
    return [lgb.LGBMClassifier(n_estimators=250, learning_rate=.03, num_leaves=8, min_child_samples=40 * n,
                               subsample=.7, subsample_freq=1, colsample_bytree=.4, reg_lambda=5 * n,
                               n_jobs=1, verbose=-1, random_state=s).fit(X, np.tile(y, n)).booster_ for s in range(SEEDS)]


def merge(models):
    """Average the seeds by joining their trees into one model with leaf values divided by the number of seeds."""
    trees = []
    for m in models:
        head, body = m.model_to_string().split("Tree=0\n", 1)
        body, tail = ("Tree=0\n" + body).split("end of trees", 1)
        trees += [t for t in re.split(r"(?=Tree=\d+\n)", body) if t]
    scale = lambda m: m.group(1) + " ".join(repr(float(v) / len(models)) for v in m.group(2).split())
    trees = [re.sub(r"(?m)^(leaf_value=)(.*)$", scale, re.sub(r"^Tree=\d+", f"Tree={i}", t)) for i, t in enumerate(trees)]
    return lgb.Booster(model_str=re.sub(r"(?m)^tree_sizes=.*\n", "", head) + "".join(trees) + "end of trees" + tail)


def compact(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    nan_left = node["default_left"] if node["missing_type"] == "NaN" else 0 <= node["threshold"]
    return [node["split_feature"], node["threshold"], int(nan_left), compact(node["left_child"]), compact(node["right_child"])]


if __name__ == "__main__":
    d = pd.read_csv("patients.csv")
    y = ((d["death"] == 0) | (d["d.time"] > 182)).astype(int).values
    P = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=3).split(d, y):
        X = features(d.iloc[te])
        P[te] = 1 / (1 + np.exp(-np.mean([m.predict(X, raw_score=True) for m in fit(d.iloc[tr], y[tr])], 0)))
    print("5-fold: AUC %.4f accuracy %.4f Brier %.4f; share alive %.4f" % (
        roc_auc_score(y, P), accuracy_score(y, P > .5), brier_score_loss(y, P), y.mean()))
    t = pd.DataFrame(dict(band=pd.cut(P, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]), p=P, y=y))
    print(t.groupby("band", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).round(3))
    print("said alive & right %.3f, said dead & right %.3f" % (y[P > .5].mean(), 1 - y[P <= .5].mean()))
    for g, ix in d.groupby("dzgroup").groups.items():
        print("%-18s n=%4d AUC %.3f accuracy %.3f" % (g, len(ix), roc_auc_score(y[ix], P[ix]), accuracy_score(y[ix], P[ix] > .5)))
    model = merge(fit(d, y))
    model.save_model("model.txt")
    trees = [compact(t["tree_structure"]) for t in model.dump_model()["tree_info"]]
    page = open("page_template.html").read()
    page = page.replace("/*MODEL*/", json.dumps(dict(features=FEATURES, trees=trees), separators=(",", ":")))
    open("patient_page.html", "w").write(page)
