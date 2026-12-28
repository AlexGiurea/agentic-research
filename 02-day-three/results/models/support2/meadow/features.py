"""Turns the raw spreadsheet columns into model inputs. Shared by training and predict.py."""
import numpy as np
import pandas as pd

NUM = ['age','num.co','edu','scoma','aps','hday','diabetes','dementia','dnrday','meanbp','wblc','hrt',
       'resp','temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
CATS = {
 'sex': ['female','male'],
 'dzgroup': ['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'],
 'ca': ['no','yes','metastatic'],
 'dnr': ['no dnr','dnr before sadm','dnr after sadm'],
}
# "Normal" fill-in values for tests that were not done (used by the smooth model only)
NORMAL = {'alb':3.5,'pafi':333.3,'bili':1.01,'crea':1.01,'bun':6.51,'wblc':9.0,'urine':2502.0,'ph':7.4,'glucose':110.0}
RANGE = {'age':(18,105),'alb':(0.5,6.5),'ph':(6.7,7.8),'temp':(30,43),'edu':(0,25)}

TYPICAL = {'age':65.,'num.co':2.,'aps':34.,'hday':1.,'diabetes':0.,'dementia':0.,'sod':137.,'temp':36.7,'crea':1.2,'dnr':0.,'sex':1.}
# How common each disease group is inside its broad class; used only when dzgroup is blank
DZ_FREQ = np.array([1920,727,513,281,259,314,494,397], float)
DZ_CLASS = {'ARF/MOSF':[0,7],'COPD/CHF/Cirrhosis':[1,2,3],'Cancer':[4,6],'Coma':[5]}

def clean(raw):
    """Numeric/categorical clean-up. The outcome columns (death, d.time), race and income are never used."""
    d = pd.DataFrame(index=range(len(raw)))
    for c in NUM:
        v = pd.to_numeric(raw[c], errors='coerce').astype(float).values if c in raw else np.full(len(raw), np.nan)
        d[c] = np.where(np.isfinite(v), v, np.nan)
    for c, vals in CATS.items():
        s = raw[c].astype('string').str.strip().values if c in raw else [None]*len(raw)
        d[c] = pd.Categorical(s, categories=vals).codes.astype(float)
        d.loc[d[c] < 0, c] = np.nan
    d['scoma'] = d.scoma.fillna((d.dzgroup == 5)*44.)
    for c, (lo, hi) in RANGE.items():
        d[c] = d[c].clip(lo, hi)
    for c in ['meanbp','hrt','resp']:      # a reading of exactly 0 means "not recorded"
        d.loc[d[c] <= 0, c] = np.nan
    # Columns that are practically always filled in: use a typical value when blank
    for c, v in TYPICAL.items():
        d[c] = d[c].fillna(v)
    d['adlsc'] = d.adlsc.fillna(d.adls).fillna(d.adlp).fillna(1.2)
    by_dz = d.dzgroup.map({4: 2., 6: 2., 7: 1.}).fillna(0.)
    d['ca'] = d.ca.fillna(by_dz)
    # dnrday carries the day of leaving hospital when there is no DNR order, so only keep it with an order
    d.loc[~d['dnr'].isin([1, 2]), 'dnrday'] = np.nan
    return d

def tree_X(d):
    X = d[NUM].copy()
    for c in ['sex','ca','dnr']: X[c] = d[c]
    for i, v in enumerate(CATS['dzgroup']): X['dz_%d' % i] = (d.dzgroup == i).astype(float)
    X['adl_best'] = d.adls.fillna(d.adlp).fillna(d.adlsc)
    X['adlp_missing'] = d.adlp.isna().astype(float)
    X['bun_crea'] = d.bun / d.crea.clip(lower=.2)
    X['n_missing'] = d[NUM].isna().sum(axis=1).astype(float)
    return X

def smooth_X(d):
    """Hinge-expanded inputs for logistic / Cox-type models. Blank cells get a normal value plus a flag."""
    F = {}
    f = lambda c, m: d[c].fillna(m)
    age = f('age', 65); F['age'] = age/10; F['age65'] = (age-65).clip(0)/10; F['age80'] = (age-80).clip(0)/10
    aps = f('aps', 34); F['aps'] = aps/10; F['aps45'] = (aps-45).clip(0)/10; F['aps70'] = (aps-70).clip(0)/10
    sc = f('scoma', 0); F['scoma'] = sc/25; F['sc0'] = (sc > 0)*1.; F['sc44'] = (sc-44).clip(0)/25
    F['numco'] = f('num.co', 2); F['lhday'] = np.log(f('hday', 1).clip(1, 150)); F['hday1'] = (f('hday',1) <= 1)*1.
    F['diab'] = f('diabetes', 0); F['dem'] = f('dementia', 0)
    F['edu'] = f('edu', 12)/4; F['edu_na'] = d.edu.isna()*1.
    F['male'] = d.sex.fillna(.5)
    for i in range(8): F['dz%d' % i] = (d.dzgroup == i)*1.
    for i in (1, 2): F['ca%d' % i] = (d.ca == i)*1.
    for i in (1, 2): F['dnr%d' % i] = (d.dnr == i)*1.
    F['dnr_late'] = ((d.dnr == 2) & (d.dnrday >= 2))*1.
    for c, k, s in [('meanbp',[60,80,110],20),('hrt',[70,100,130],25),('resp',[14,24,34],8),
                    ('temp',[36.5,37.5,38.5],1),('sod',[133,138,145],5),('ph',[7.3,7.42,7.5],.08),
                    ('alb',[2.5,3.5],.8),('pafi',[150,250,350],100),('urine',[800,2000,3500],1200)]:
        x = f(c, NORMAL.get(c, {'meanbp':80,'hrt':95,'resp':20,'temp':37,'sod':138}.get(c)))
        F[c] = (x-k[0]).clip(-4*s, 8*s)/s
        for j in k[1:]: F['%s_%s' % (c, j)] = (x-j).clip(0, 8*s)/s
    for c, k in [('wblc',[6,12]),('bili',[1,3]),('crea',[1,2]),('bun',[20,45]),('glucose',[110,200])]:
        x = np.log(f(c, NORMAL[c]).clip(.1)); F['l_'+c] = x
        for j in k: F['l_%s_%s' % (c, j)] = (x-np.log(j)).clip(0)
    for c in ['wblc','bili','bun','glucose','alb','pafi','urine','ph','adls','adlp']: F[c+'_na'] = d[c].isna()*1.
    F['adlp'] = f('adlp', 0); F['adls'] = f('adls', 0); F['adlsc'] = f('adlsc', 1.5); F['adlsc3'] = (F['adlsc']-3).clip(0)
    # a few clinically sensible interactions
    can = d.dzgroup.isin([4, 6, 7])*1.; chr_ = d.dzgroup.isin([1, 2])*1.
    F['can_aps'] = can*(aps-35)/10; F['chr_aps'] = chr_*(aps-35)/10; F['can_adl'] = can*F['adlsc']; F['chr_adl'] = chr_*F['adlsc']
    F['can_met'] = can*F['ca2']; F['can_age'] = can*(age-62)/10; F['chr_age'] = chr_*(age-62)/10
    F['can_adlpna'] = can*F['adlp_na']; F['coma_sc'] = (d.dzgroup == 5)*sc/25
    F['age_aps'] = (age-62)*(aps-38)/200
    return pd.DataFrame(F).astype(float)
