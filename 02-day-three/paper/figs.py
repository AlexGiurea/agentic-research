"""Figures for the paper. Reads ../results/all_models.csv and ../results/calibration.csv (both hold model scores only, no patient rows)."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd
from matplotlib.lines import Line2D
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/fig/'
ink, mut, grid, blue, org, gray = '#191919', '#5c5c5c', '#e6e6e6', '#257de0', '#f47230', '#8a8a8a'
plt.rcParams.update({'font.family': 'Inter', 'font.size': 10, 'text.color': ink, 'axes.labelcolor': mut, 'xtick.color': mut, 'ytick.color': ink, 'axes.edgecolor': grid, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False})
d = pd.read_csv(H + '/../results/all_models.csv')
AI = [('opus', 'Opus 5.6'), ('sonnet', 'Sonnet 5.6'), ('haiku', 'Haiku 5.5')]
DS = [('support2', 'SUPPORT2', 'real, 1989 to 1994'), ('diabetes', 'Diabetes', 'real, 1999 to 2008'), ('hospital', 'Invented hospital', 'made for this study')]
kind = lambda r: 'ok' if r.safe_to_trust else ('look' if r.changed > 0 else 'near')
MK = dict(ok=dict(mfc=blue, mec=blue), look=dict(mfc=org, mec=org), near=dict(mfc='white', mec=blue))

def fig1():
    f, ax = plt.subplots(figsize=(7.4, 3.3)); f.subplots_adjust(left=.13, right=.99, top=.80, bottom=.14)
    for j, (s, n, sub) in enumerate(DS):
        ax.text(j + .25, -.92, n, ha='center', weight='bold', fontsize=10.5); ax.text(j + .25, -.66, sub, ha='center', color=mut, fontsize=9)
        for i, (a, _) in enumerate(AI):
            q = d[(d.dataset == s) & (d.ai == a) & (d.version == 'raw')]; ks = sorted((kind(r) for r in q.itertuples()), key=['ok', 'near', 'look'].index); x0 = j + .25 - .05 * (len(ks) - 1)
            for k, t in enumerate(ks): ax.plot(x0 + k * .1, i, 'o', ms=12.5, mew=1.7, **MK[t])
            ax.text(j + .25, i + .40, f'{ks.count("ok")} of {len(ks)}', ha='center', fontsize=9.5, weight='bold' if ks.count('ok') < 4 and len(ks) == 6 else 'normal')
    ax.set_xlim(-.15, 2.65); ax.set_ylim(2.6, -.5); ax.set_yticks(range(3), [b for _, b in AI]); ax.set_xticks([]); ax.tick_params(length=0, labelsize=10.5); ax.spines['bottom'].set_visible(False)
    f.legend(handles=[Line2D([], [], marker='o', ls='', ms=9, mew=1.6, label=l, **MK[k]) for k, l in (('ok', 'Passed all five checks'), ('look', 'Used information from the future'), ('near', 'Narrowly missed the percentage check'))], frameon=False, loc='lower center', ncol=3, fontsize=9, handletextpad=.3)
    f.savefig(O + 'fig1_raw_file.png', dpi=300); plt.close()

def fig2():
    f, ax = plt.subplots(figsize=(7.4, 3.9)); f.subplots_adjust(left=.27, right=.98, top=.93, bottom=.22); y = 0; T, L = [], []
    ax.axvspan(.03, .125, color='#fdeee6', lw=0, zorder=0); ax.axvline(0, color=mut, lw=1, zorder=1)
    for s, n, _ in DS:
        for a, b in AI:
            q = d[(d.dataset == s) & (d.version == 'raw') & (d.ai == a)].sort_values('gap'); m = len(q)
            for k, r in enumerate(q.itertuples()): ax.plot(r.gap, y + ((k / (m - 1)) - .5) * .56, 'o', ms=7.5, mec='white', mew=1, mfc=org if r.changed > 0 else blue, zorder=3)
            T.append(y); L.append(f'{n}, {b.split()[0]}'); y += 1
        y += .5
    ax.set_yticks(T, L); ax.set_ylim(y - .9, -.6); ax.set_xlim(-.03, .125); ax.set_xticks([-.02, 0, .02, .04, .06, .08, .10, .12], ['−0.02', 'kept exactly', '+0.02', '+0.04', '+0.06', '+0.08', '+0.10', '+0.12']); ax.grid(axis='x', color=grid); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=9.5)
    ax.text(.0315, -.75, 'over the limit', color=mut, fontsize=9, va='bottom'); ax.set_xlabel('AUC the AI promised, minus its real AUC on the sealed exam')
    f.legend(handles=[Line2D([], [], marker='o', ls='', ms=8, color=blue, label='Did not look ahead'), Line2D([], [], marker='o', ls='', ms=8, color=org, label='Used information from the future')], frameon=False, loc='lower center', ncol=2, fontsize=9)
    f.savefig(O + 'fig2_promise.png', dpi=300); plt.close()

def fig3():
    c = pd.read_csv(H + '/../results/calibration.csv'); f, ax = plt.subplots(figsize=(4.7, 4.5)); f.subplots_adjust(left=.15, right=.94, top=.97, bottom=.13); ax.plot([0, 100], [0, 100], color=mut, lw=1, ls=(0, (3, 3)))
    for g, col, l in (('doctors', gray, 'Doctors'), ('did not look ahead', blue, '49 models that did not look ahead'), ('looked ahead', org, '5 models that did')): q = c[c.group == g]; ax.plot(q.predicted, q.actual, '-o', color=col, lw=2, ms=7, mec='white', mew=1.1, label=l)
    K = range(0, 101, 20); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xticks(K, [f'{v}%' for v in K]); ax.set_yticks(K, [f'{v}%' for v in K]); ax.grid(color=grid); ax.set_axisbelow(True); ax.tick_params(length=0, labelcolor=mut); ax.legend(frameon=False, loc='upper left', fontsize=9)
    ax.set_xlabel('Predicted chance of being alive at six months'); ax.set_ylabel('Share who were alive'); f.savefig(O + 'fig3_percentages.png', dpi=300); plt.close()
if __name__ == '__main__': fig1(); fig2(); fig3()
