"""Re-builds model.joblib from patients.csv and prints the accuracy checks."""
import warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from common import features
import model

df = pd.read_csv('patients.csv')
days = df['d.time'].values
y = (days > 182).astype(int)
X = features(df)

groups = {
    'Type of illness, including cancer': [c for c in X if c.startswith(('dzgroup=', 'ca='))],
    'Overall sickness score and coma score on day 3': ['aps', 'scoma'],
    'Age': ['age'],
    'Daily activities (dressing, bathing etc.)': ['adlp', 'adls'],
    'Do-not-resuscitate order by day 3': ['dnr_by_day3', 'dnr_before_study'],
    'Blood tests': ['wblc', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'pafi'],
    'Vital signs and urine': ['meanbp', 'hrt', 'resp', 'temp', 'urine'],
    'Days in hospital before joining the study': ['hday'],
    'Other long-term health problems': ['num.co', 'diabetes', 'dementia'],
    'Sex': [c for c in X if c.startswith('sex=')],
}
oof = np.zeros(len(y))
drop = {g: [] for g in groups}
rng = np.random.default_rng(0)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    m = model.fit(X.iloc[tr], days[tr])
    test = X.iloc[te]
    oof[te] = model.predict(m, test)
    base = roc_auc_score(y[te], oof[te])
    for g, cols in groups.items():
        for _ in range(3):
            shuffled = test.copy()
            shuffled[cols] = test[cols].values[rng.permutation(len(te))]
            drop[g].append(base - roc_auc_score(y[te], model.predict(m, shuffled)))

print('AUC', roc_auc_score(y, oof), 'accuracy', accuracy_score(y, oof >= .5),
      'brier', brier_score_loss(y, oof), 'share alive', y.mean())
print('\nHow much accuracy (AUC) is lost when a piece of information is scrambled')
for g in sorted(groups, key=lambda g: -np.mean(drop[g])):
    print(f'  {np.mean(drop[g]):.4f}  {g}')
print('\nPredicted band: patients, average prediction, share actually alive')
band = pd.cut(oof, [0, .2, .4, .6, .8, 1])
print(pd.DataFrame({'band': band, 'p': oof, 'y': y}).groupby('band', observed=True).agg(n=('y', 'size'), predicted=('p', 'mean'), actual=('y', 'mean')))
sure = (oof >= .8) | (oof <= .2)
print('clear cases share', sure.mean(), 'accuracy', ((oof[sure] >= .5) == y[sure]).mean())
s = pd.Series(y)
for name, g in [('illness', df.dzgroup), ('age', pd.cut(df.age, [0, 50, 65, 80, 120])), ('cancer', df.ca),
                ('dnr by day 3', X.dnr_by_day3), ('coma score', pd.cut(df.scoma, [-1, 0, 40, 100])),
                ('aps', pd.cut(df.aps, [0, 25, 50, 75, 200])), ('adls', df.adls)]:
    print('\n', name, s.groupby(g, observed=True).agg(['size', 'mean']).round(2).to_string())
print('\nby group: AUC, accuracy, predicted, actual')
for col in ['sex', 'race', 'dzgroup']:
    for v, idx in df.groupby(col).indices.items():
        print(f'  {v:20s} n={len(idx):5d} auc={roc_auc_score(y[idx], oof[idx]):.3f} acc={((oof[idx]>=.5)==y[idx]).mean():.3f} pred={oof[idx].mean():.2f} actual={y[idx].mean():.2f}')

joblib.dump(model.fit(X, days), 'model.joblib', compress=3)
