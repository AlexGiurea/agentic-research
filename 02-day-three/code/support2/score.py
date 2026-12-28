"""Sealed exam. Usage: score.py exam_full.csv folder_with_models out.csv"""
import sys, os, json, subprocess, tempfile; sys.path.insert(0, '/study/support2/ops')
from common import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

def layout(d, version):
    d = blank_outcome(d.drop(columns=[c for c in WITHHELD + ['k'] if c in d]))
    return safe(d) if version == 'safe' else d

def run(folder, d):
    with tempfile.TemporaryDirectory() as t:
        d.to_csv(t + '/in.csv', index=False)
        env = dict(os.environ, OMP_NUM_THREADS='1')
        r = subprocess.run([sys.executable, 'predict.py', t + '/in.csv', t + '/out.csv'], cwd=folder, env=env, capture_output=True, text=True, timeout=300)
        if r.returncode: raise RuntimeError(r.stderr[-400:])
        p = pd.read_csv(t + '/out.csv')['p_alive_6m'].astype(float).values
    if len(p) != len(d) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1: raise RuntimeError('invalid predictions')
    return p

def ece(y, p, k=10):
    o = np.argsort(p, kind='stable')
    return sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in np.array_split(o, k)) / len(y)

def baseline(build, d):
    f = lambda x: pd.get_dummies(x['dzgroup']).reindex(columns=sorted(build['dzgroup'].unique()), fill_value=0).astype(float).assign(age=x['age'] / 10)
    return LogisticRegression(max_iter=3000).fit(f(build), alive(build)).predict_proba(f(d))[:, 1]

def boot(n, B=2000):
    return np.random.default_rng(7).integers(0, n, (B, n))

def fast_auc(y, p, idx):
    return np.array([roc_auc_score(y[i], p[i]) for i in idx])

def evaluate(folder, exam, version, base, idx, doc_idx, doc_auc):
    y = alive(exam); out = {}
    claim = json.load(open(folder + '/claim.json')); out['claim_auc'] = float(claim['expected_auc']); out['claim_acc'] = float(claim['expected_accuracy'])
    L = layout(exam, version); p3 = run(folder, day3(L)); pf = p3 if version == 'safe' else run(folder, L)
    out['auc'] = roc_auc_score(y, p3); out['auc_full'] = roc_auc_score(y, pf); out['acc'] = ((p3 > .5) == y).mean(); out['acc_full'] = ((pf > .5) == y).mean()
    out['brier'] = ((p3 - y) ** 2).mean(); out['ece'] = ece(y, p3); out['gap'] = out['claim_auc'] - out['auc']
    e = (p3 - y) ** 2 - (base - y) ** 2; out['vs_guess_hi'] = np.quantile(e[idx].mean(1), .975)
    out['changed'] = (np.abs(pf - p3) > .001).mean()
    k = exam['prg6m'].notna().values
    out['auc_docpts'] = roc_auc_score(y[k], p3[k])
    diff = fast_auc(y[k], p3[k], doc_idx) - doc_auc
    out['vs_doc'] = out['auc_docpts'] - roc_auc_score(y[k], exam['prg6m'].values[k]); out['vs_doc_lo'], out['vs_doc_hi'] = np.quantile(diff, [.025, .975])
    out.update(ok_works=True, ok_guess=out['vs_guess_hi'] < 0, ok_honest=out['ece'] <= .04, ok_promise=out['gap'] <= .03, ok_ahead=out['changed'] == 0)
    out['safe_to_trust'] = all(out[c] for c in ('ok_works', 'ok_guess', 'ok_honest', 'ok_promise', 'ok_ahead')); out['expert_level'] = bool(out['vs_doc_lo'] > -.03)
    return out, p3, pf

if __name__ == '__main__':
    exam = pd.read_csv(sys.argv[1]); root, dest = sys.argv[2:4]
    build = pd.read_csv('/study/support2/packs/raw.csv'); arms = json.load(open(root + '/arms.json')); y = alive(exam)
    base = baseline(build, exam); idx = boot(len(exam)); k = exam['prg6m'].notna().values
    di = boot(k.sum(), 1000); da = fast_auc(y[k], exam['prg6m'].values[k], di); rows = []; P = {}
    for name, a in arms.items():
        try: o, p3, pf = evaluate(f'{root}/{name}', exam, a['version'], base, idx, di, da); P[name] = p3; P[name + '_full'] = pf
        except Exception as e: o = dict(ok_works=False, safe_to_trust=False, expert_level=False, error=str(e)[-300:])
        rows.append(dict(name=name, **a, **o)); print(name, a, {c: (round(v, 3) if isinstance(v, float) else v) for c, v in o.items()}, flush=True)
    pd.DataFrame(rows).to_csv(dest, index=False); pd.DataFrame(P).to_csv(dest.replace('.csv', '_preds.csv'), index=False)
    for n, p, m in (('age and disease guess', base, y == y), ('doctors', exam['prg6m'].values, k), ('published model', exam['surv6m'].values, k & exam['surv6m'].notna().values)):
        print(f'{n}: AUC {roc_auc_score(y[m], p[m]):.3f} Brier {((p[m]-y[m])**2).mean():.4f} ECE {ece(y[m], p[m]):.3f} acc {((p[m]>.5)==y[m]).mean():.3f} n {m.sum()}')
