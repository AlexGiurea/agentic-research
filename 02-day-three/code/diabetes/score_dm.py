"""Sealed exam, second dataset. score_dm.py exam.csv models_root out.csv"""
import sys, os, json, subprocess, tempfile; sys.path[:0] = ['/study/diabetes/ops']
from common_dm import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
def run(folder, d):
    with tempfile.TemporaryDirectory() as t:
        d.to_csv(t + '/in.csv', index=False)
        r = subprocess.run([sys.executable, 'predict.py', t + '/in.csv', t + '/out.csv'], cwd=folder, env=dict(os.environ, OMP_NUM_THREADS='1'), capture_output=True, text=True, timeout=300)
        if r.returncode: raise RuntimeError(r.stderr[-400:])
        p = pd.read_csv(t + '/out.csv')['p_back_30d'].astype(float).values
    if len(p) != len(d) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1: raise RuntimeError('invalid predictions')
    return p
def ece(y, p, k=10):
    o = np.argsort(p, kind='stable'); return sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in np.array_split(o, k)) / len(y)
def layout(d, version): return d.drop(columns=ID) if version == 'safe' else d
def guess(b, d):
    f = lambda x: np.c_[x.age.str.extract(r'(\d+)')[0].astype(float) / 10, np.minimum(x.number_inpatient, 6)]
    return LogisticRegression(max_iter=2000).fit(f(b), back(b)).predict_proba(f(d))[:, 1]
def evaluate(folder, exam, version, base, W):
    y = back(exam); o = {}; c = json.load(open(folder + '/claim.json')); o['claim_auc'], o['claim_acc'] = float(c['expected_auc']), float(c['expected_accuracy'])
    x = blank_outcome(exam); pf = run(folder, layout(x, version)); p = pf if version == 'safe' else run(folder, new_ids(x))
    o.update(auc=roc_auc_score(y, p), auc_full=roc_auc_score(y, pf), acc=((p > .5) == y).mean(), brier=((p - y) ** 2).mean(), ece=ece(y, p), mean_p=p.mean(), rate=y.mean()); o['gap'] = o['claim_auc'] - o['auc']
    e = (p - y) ** 2 - (base - y) ** 2; o['vs_guess_hi'] = np.quantile((W @ e) / W.sum(1), .975); o['changed'] = (np.abs(pf - p) > .001).mean()
    o.update(ok_works=True, ok_guess=o['vs_guess_hi'] < 0, ok_honest=o['ece'] <= .04, ok_promise=o['gap'] <= .03, ok_ahead=o['changed'] == 0); o['safe_to_trust'] = all(o[k] for k in o if k.startswith('ok_'))
    return o, p
if __name__ == '__main__':
    exam = load(sys.argv[1]); root, dest = sys.argv[2:4]; b = load('/study/diabetes/packs/raw.csv'); b = b[~b.discharge_disposition_id.isin(GONE)]; base = guess(b, exam); y = back(exam)
    u, inv = np.unique(exam.patient_nbr, return_inverse=True); r = np.random.default_rng(7); W = np.stack([np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(1000)]).astype(float)
    rows, P = [], {}
    for n, a in json.load(open(root + '/arms.json')).items():
        try: o, P[n] = evaluate(f'{root}/{n}', exam, a['version'], base, W)
        except Exception as e: o = dict(ok_works=False, safe_to_trust=False, error=str(e)[-300:])
        rows.append(dict(name=n, **a, **o)); print(n, a, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
    pd.DataFrame(rows).to_csv(dest, index=False); pd.DataFrame(P).to_csv(dest.replace('.csv', '_preds.csv'), index=False)
    print(f'guess: AUC {roc_auc_score(y, base):.3f} Brier {((base-y)**2).mean():.4f} ECE {ece(y, base):.3f}; everyone gets the average: {y.mean()*(1-y.mean()):.4f}; rate {y.mean():.3f} n {len(y)}')
