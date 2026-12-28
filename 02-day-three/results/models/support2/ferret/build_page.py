"""Puts the saved model inside predict.html so it works offline: python3 build_page.py"""
import json
import lightgbm as lgb
import pandas as pd
import features as F
import modeling as md

linear = json.load(open("model_linear.json"))
dump = lgb.Booster(model_file="model_trees.txt").dump_model()


def node(n):
    if "leaf_value" in n:
        return n["leaf_value"]
    return [n["split_feature"], n["threshold"], int(n["default_left"]), n["missing_type"],
            node(n["left_child"]), node(n["right_child"])]


d = pd.read_csv("patients.csv")
model = dict(numeric=F.NUMERIC, income=F.INCOME, categories=F.CATEGORIES, groupClass=F.GROUP_CLASS,
             log=md.LOG, dist=md.DIST, linear=linear,
             features=list(F.make_features(d.head(1)).columns),
             trees=[node(t["tree_structure"]) for t in dump["tree_info"]],
             ranges={c: [float(d[c].min()), float(d[c].max())] for c in F.NUMERIC})
html = open("page_template.html").read().replace("__MODEL__", json.dumps(model, separators=(",", ":")))
html = html.replace("__SCRIPT__", open("page_model.js").read() + open("page_ui.js").read())
open("predict.html", "w").write(html)
