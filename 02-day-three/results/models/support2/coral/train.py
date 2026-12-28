# Trains the 6-month survival model on patients.csv and saves it to model.pkl.
# Run: python3 -I train.py
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd, numpy as np, joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import CAT, NUM, make_features
df = pd.read_csv(os.path.join(HERE, "patients.csv"))
# Alive at 182 days: not (died and died on or before day 182). No patient is censored before day 182.
y = 1 - ((df["death"] == 1) & (df["d.time"] <= 182)).astype(int)
X = make_features(df)

def build(C):
    pre = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
        ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                            OneHotEncoder(handle_unknown="ignore")), CAT)])
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=5000))

cv = StratifiedKFold(5, shuffle=True, random_state=42)
best = None
for C in [0.05, 0.2, 0.5, 2.0]:
    p = cross_val_predict(build(C), X, y, cv=cv, method="predict_proba")[:, 1]
    ll = log_loss(y, p)
    print(f"C={C}: AUC {roc_auc_score(y, p):.4f} acc@0.5 {accuracy_score(y, p >= 0.5):.4f} logloss {ll:.4f}")
    if best is None or ll < best[0]:
        best = (ll, C, p)
ll, C, p = best
print("chosen C", C)
print("CV AUC %.4f  CV accuracy at 50%% cut-off %.4f" % (roc_auc_score(y, p), accuracy_score(y, p >= 0.5)))
model = build(C).fit(X, y)
joblib.dump(model, os.path.join(HERE, "model.pkl"))
# Plain-language coefficient table for the report
names = list(model.named_steps["columntransformer"].get_feature_names_out())
coef = model.named_steps["logisticregression"].coef_[0]
tab = pd.DataFrame({"feature": names, "coef": coef}).sort_values("coef", key=np.abs, ascending=False)
print(tab.head(25).to_string(index=False))
tab.to_csv(os.path.join(HERE, "coefficients.csv"), index=False)
