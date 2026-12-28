import pandas as pd,numpy as np
d=pd.read_csv('patients.csv',parse_dates=['arrival_date','death_date','last_news_date','palliative_team_date','feeding_tube_date'])
print('dup patient',d.patient.duplicated().sum(),'dup rows',d.drop(columns='patient').duplicated().sum())
t=(d.death_date-d.arrival_date).dt.days; f=(d.last_news_date-d.arrival_date).dt.days
dead=d.death_date.notna()
print('death days',t.describe(),(t<0).sum(),(t<=2).sum(),(t<=3).sum())
print('alive followup',f[~dead].describe())
print('censored<182',((~dead)&(f<182)).sum(),'death!=last',(dead&(d.death_date!=d.last_news_date)).sum())
print('arrival range',d.arrival_date.min(),d.arrival_date.max(),'last news max',d.last_news_date.max())
for c,dc in [('palliative_team','palliative_team_date'),('feeding_tube','feeding_tube_date')]:
    lag=(d[dc]-d.arrival_date).dt.days
    print(c,pd.crosstab(d[c],d[dc].notna()),lag.describe(),lag.value_counts().sort_index().head(15),(lag>2).sum())
    y=(t<=182)
    for lo,hi in [(-999,2),(3,14),(15,60),(61,182),(183,9999)]:
        m=(lag>=lo)&(lag<=hi); print(lo,hi,m.sum(),y[m].mean())
y=np.where(t<=182,0,1)
d['alive']=y
d['yr']=d.arrival_date.dt.year.astype(str)+'Q'+d.arrival_date.dt.quarter.astype(str)
cens=(~dead)&(f<182); d['cens']=cens
num=d.select_dtypes('number').columns
print(d.groupby('yr')[list(num)].mean().T.to_string())
print(d.groupby('yr').apply(lambda g:g.isna().mean()).T.to_string())
print(d.groupby('yr').cens.sum(), d.groupby('yr').size())
for c in ['sex','arrival','main_problem','lives','walks_unaided','oxygen_d3','confused_d3','palliative_team','feeding_tube','nutrition_score','falls_last_year']:
    print(d.groupby(c,dropna=False).alive.agg(['mean','size']))
print(d.alive.mean())
for c in ['patient','weight_kg','crp_d3','lactate_d3','troponin_d1','home_medicines']:
    print(c,d.groupby(pd.qcut(d[c],10,duplicates='drop'),observed=True).alive.mean().round(3).values)
for c in ['lactate_d3','albumin_d3','crp_d3','nutrition_score','home_medicines','lives']:
    print('missing',c,d.alive[d[c].isna()].mean(),d.alive[d[c].notna()].mean())
