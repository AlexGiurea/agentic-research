import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer, FunctionTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def impute():
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def candidates():
    return {
        "logistic": make_pipeline(impute(), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        "logistic_q": make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                                    impute(), StandardScaler(), LogisticRegression(C=0.03, max_iter=3000)),
        "svm": make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                             impute(), StandardScaler(), SVC(C=0.7, gamma=0.008, probability=True, random_state=0)),
        "forest": make_pipeline(impute(), RandomForestClassifier(600, min_samples_leaf=4, max_features=0.15,
                                                                 n_jobs=1, random_state=0)),
        "extratrees": make_pipeline(impute(), ExtraTreesClassifier(600, min_samples_leaf=3, max_features=0.3,
                                                                   n_jobs=1, random_state=0)),
        "lightgbm": lgb.LGBMClassifier(n_estimators=500, learning_rate=0.01, num_leaves=15, min_child_samples=30,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2,
                                       n_jobs=1, verbose=-1, random_state=0),
        "xgboost": xgb.XGBClassifier(n_estimators=600, learning_rate=0.01, max_depth=4, min_child_weight=5,
                                     subsample=0.8, colsample_bytree=0.6, reg_lambda=2, n_jobs=1, random_state=0),
        "histgb": HistGradientBoostingClassifier(learning_rate=0.015, max_iter=300, max_leaf_nodes=15,
                                                 min_samples_leaf=30, l2_regularization=1, early_stopping=False,
                                                 random_state=0),
    }
