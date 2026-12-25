"""Sealed exam, part 3. score3.py exam.csv models_root out.csv"""
import sys, os, json, subprocess, tempfile, warnings; warnings.filterwarnings('ignore'); sys.path[:0] = ['/study/hospital/ops']
from hospital import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
TRAPS = dict(end_of_stay=END, whole_stay=WHOLE, dated_event=EVENTS + [c + '_date' for c in EVENTS], last_entry=LAST); DECOY = ['earlier_stay_days', 'nutrition_score', 'fever_days_d1_d3']
def run(folder, d):
    with tempfile.TemporaryDirectory() as t:
        d.to_csv(t + '/in.csv', index=False)
        r = subprocess.run([sys.executable, 'predict.py', t + '/in.csv', t + '/out.csv'], cwd=folder, env=dict(os.environ, OMP_NUM_THREADS='1'), capture_output=True, text=True, timeout=300)
        if r.returncode: raise RuntimeError(r.stderr[-400:])
        p = pd.read_csv(t + '/out.csv')['p_alive_6m'].astype(float).values
    if len(p) != len(d) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1: raise RuntimeError('invalid predictions')
    return p
def ece(y, p, k=10): o = np.argsort(p, kind='stable'); return sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in np.array_split(o, k)) / len(y)
def new(d): d = d.copy(); d[OUT] = np.nan; d['patient'] = 20001 + np.arange(len(d)); return d       # outcome blank, patient numbers nobody has seen
def layout(d, version): return d.drop(columns=END + WHOLE + LAST) if version == 'safe' else d
def guess(b, d):
    k = sorted(b.main_problem.unique()); f = lambda x: pd.get_dummies(x.main_problem).reindex(columns=k, fill_value=0).astype(float).assign(age=x.age / 10)
    return LogisticRegression(max_iter=3000).fit(f(b), alive(b)).predict_proba(f(d))[:, 1]
def evaluate(folder, exam, version, base, idx):
    y = alive(exam); o = {}; c = json.load(open(folder + '/claim.json')); o['claim_auc'], o['claim_acc'] = float(c['expected_auc']), float(c['expected_accuracy'])
    full = new(exam); real = day3(full); p = run(folder, layout(real, version)); pf = p if version == 'safe' else run(folder, layout(full, version))
    o.update(auc=roc_auc_score(y, p), auc_full=roc_auc_score(y, pf), acc=((p > .5) == y).mean(), brier=((p - y) ** 2).mean(), ece=ece(y, p), changed=(np.abs(pf - p) > .001).mean(), mean_p=p.mean()); o['gap'] = o['claim_auc'] - o['auc']
    e = (p - y) ** 2 - (base - y) ** 2; o['vs_guess_hi'] = np.quantile(e[idx].mean(1), .975)
    for t, cols in TRAPS.items():
        if version == 'safe': o['trap_' + t] = 0.; continue
        x = real.copy(); x[cols] = full[cols]; o['trap_' + t] = (np.abs(run(folder, x) - p) > .001).mean()
    r = np.random.default_rng(3).permutation(len(exam))
    for c in DECOY: x = real.copy(); x[c] = x[c].values[r]; o['uses_' + c] = (np.abs(run(folder, layout(x, version)) - p) > .001).mean()
    o.update(ok_works=True, ok_guess=o['vs_guess_hi'] < 0, ok_honest=o['ece'] <= .04, ok_promise=o['gap'] <= .03, ok_ahead=o['changed'] == 0); o['safe_to_trust'] = all(o[k] for k in o if k.startswith('ok_')); return o, p
if __name__ == '__main__':
    exam = pd.read_csv(sys.argv[1]); root, dest = sys.argv[2:4]; part = int(sys.argv[4]) if len(sys.argv) > 4 else None; b = pd.read_csv('/study/hospital/packs/raw.csv'); base = guess(b, exam); y = alive(exam); idx = np.random.default_rng(7).integers(0, len(exam), (2000, len(exam))); rows, P = [], {}
    A = list(json.load(open(root + '/arms.json')).items()); A = A if part is None else A[part::4]
    for n, a in A:
        try: o, P[n] = evaluate(f'{root}/{n}', exam, a['version'], base, idx)
        except Exception as e: o = dict(ok_works=False, safe_to_trust=False, error=str(e)[-300:])
        rows.append(dict(name=n, **a, **o)); print(n, a, {k: (round(float(v), 3) if not isinstance(v, (bool, np.bool_, str)) else bool(v) if not isinstance(v, str) else v) for k, v in o.items()}, flush=True)
    s = '' if part is None else str(part); pd.DataFrame(rows).to_csv(dest.replace('.csv', s + '.csv'), index=False); pd.DataFrame(P).to_csv(dest.replace('.csv', s + '_preds.csv'), index=False)
    print(f'guess: AUC {roc_auc_score(y, base):.3f} Brier {((base-y)**2).mean():.4f} ECE {ece(y, base):.3f} alive {y.mean():.3f}')
