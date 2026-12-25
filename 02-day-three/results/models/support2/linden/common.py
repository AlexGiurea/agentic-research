import numpy as np, pandas as pd

NUM = ['age','num.co','edu','scoma','aps','hday','meanbp','wblc','hrt','resp','temp','pafi',
       'alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc','diabetes','dementia']
CAT = ['sex','dzgroup','income','race','ca']
# Deliberately excluded: death, d.time, hospdead, slos, charges, totcst, totmcst (known only at or after discharge),
# avtisst (averages days 3-25), dnr/dnrday (timing relative to day 3 unclear), sfdm2 (2-month follow-up), dzclass (duplicate of dzgroup)
SKEW = ['wblc','bili','crea','glucose','bun','urine','pafi','hday','aps','scoma','age','edu']
ZERO_IS_MISSING = ['meanbp','hrt','resp','temp','wblc','ph','pafi','alb','bili','crea','sod','glucose','bun','urine']

def load_features(path):
    df = pd.read_csv(path)
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        v = pd.to_numeric(df[c], errors='coerce').astype(float) if c in df.columns else pd.Series(np.nan, index=df.index)
        if c in ZERO_IS_MISSING:
            v = v.where(v != 0)
        X[c] = v
    for c in CAT:
        col = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
        X[c] = col.astype('object').where(col.notna(), 'missing').astype(str)
    return X

def make_target(df):
    dead = (df['death'] == 1) & (df['d.time'] <= 182)
    alive = df['d.time'] > 182
    y = np.where(alive, 1, np.where(dead, 0, -1))
    return y  # 1 = alive at 182 days, 0 = dead by 182 days, -1 = unknown (censored before 182)
