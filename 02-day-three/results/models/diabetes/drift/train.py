import os, json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import numpy as np, pandas as pd, joblib, lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import predict as P

d = P.read("patients.csv")
y = (d.readmitted == "<30").astype(int).to_numpy()
g = d.patient_nbr.to_numpy()

def spec_of(df):
    cols=[c for c in df.columns if c not in P.NOT_USED]
    fill={}
    for c in cols:
        s=df[c].replace("?","")
        if c in P.NUMERIC: fill[c]=float(pd.to_numeric(s,errors="coerce").median())
        else: fill[c]="missing" if (s=="").any() or c.startswith("diag") or c.endswith("_id") else s.mode()[0]
    return {"columns":cols,"fill":fill}

def fit(df, yy):
    spec=spec_of(df); x=P.clean(df,spec)
    num=P.NUMERIC+["prior_visits"]; cat=[c for c in x.columns if c not in num]
    tree_enc=ColumnTransformer([("c",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1),cat),("n","passthrough",num)])
    Xt=tree_enc.fit_transform(x)
    m=lgb.train(dict(objective="binary",learning_rate=0.01,num_leaves=15,min_data_in_leaf=200,feature_fraction=0.7,
                     bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,cat_smooth=50,cat_l2=20,min_data_per_group=100,
                     num_threads=1,seed=1,verbose=-1,deterministic=True),
                lgb.Dataset(Xt,yy,categorical_feature=list(range(len(cat)))),num_boost_round=900)
    logit=make_pipeline(ColumnTransformer([("c",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=30),cat),
                                           ("n",StandardScaler(),num)]),
                        LogisticRegression(C=0.05,max_iter=3000))
    logit.fit(x,yy)
    return {"spec":spec,"tree_enc":tree_enc,"lgb":m,"logit":logit,"names":cat+num}

def scores(yy,p):
    return dict(auc=roc_auc_score(yy,p),acc=float(((p>=.5)==yy).mean()),brier=brier_score_loss(yy,p),
                logloss=log_loss(yy,np.clip(p,1e-6,1-1e-6)))

if __name__=="__main__":
    res={}
    oof=np.zeros(len(d)); ot=np.zeros(len(d)); ol=np.zeros(len(d)); contrib=None
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(d,y,g))
    parts=[]
    for tr,te in folds:
        b=fit(d.iloc[tr],y[tr]); x=P.clean(d.iloc[te],b["spec"]); Xt=b["tree_enc"].transform(x)
        ot[te]=b["lgb"].predict(Xt); ol[te]=b["logit"].predict_proba(x)[:,1]
        oof[te]=P.predict_proba(b,d.iloc[te])
        c=b["lgb"].predict(Xt,pred_contrib=True)[:,:-1]
        parts.append(pd.DataFrame(c,columns=b["names"],index=te))
        res.setdefault("fold_auc",[]).append(roc_auc_score(y[te],oof[te]))
    res["blend"]=scores(y,oof); res["tree"]=scores(y,ot); res["logit"]=scores(y,ol)
    res["base"]=float(y.mean())
    # later records held out, patients not seen in training
    eid=d.encounter_id.astype(int).to_numpy(); cut=np.quantile(eid,.8)
    tr=eid<=cut; te=(eid>cut)&~np.isin(g,g[tr])
    res["later"]=scores(y[te],P.predict_proba(fit(d[tr],y[tr]),d[te])); res["later"]["n"]=int(te.sum()); res["later"]["base"]=float(y[te].mean())
    # one stay per patient (first)
    first=d.assign(e=eid).sort_values("e").drop_duplicates("patient_nbr").index
    res["first_stay"]=scores(y[first],oof[first]); res["first_stay"]["base"]=float(y[first].mean())
    alive=~d.discharge_disposition_id.isin(P.DIED).to_numpy()
    res["alive_only_auc"]=roc_auc_score(y[alive],oof[alive])
    q=pd.qcut(oof,10,labels=False)
    res["calib"]=[(float(oof[q==i].mean()),float(y[q==i].mean())) for i in range(10)]
    top=oof>=np.quantile(oof,.9); res["top10"]=dict(rate=float(y[top].mean()),caught=float(y[top].sum()/y.sum()))
    res["n_over50"]=int((oof>=.5).sum()); res["rate_over50"]=float(y[oof>=.5].mean()) if (oof>=.5).any() else None
    C=pd.concat(parts).sort_index()
    C["diag"]=0
    groups={"Earlier hospital visits in past year":["number_inpatient","number_emergency","number_outpatient","prior_visits"],
     "Where they go after leaving":["discharge_disposition_id"],
     "Illnesses (diagnoses)":["diag_1","diag_2","diag_3","diag_1_group","diag_2_group","diag_3_group","number_diagnoses"],
     "Diabetes medicines":[c for c in d.columns[24:49]],
     "Age":["age"],"Stay length, tests, procedures, medicine count":["time_in_hospital","num_lab_procedures","num_procedures","num_medications"],
     "Sugar test results":["A1Cresult","max_glu_serum"],"Race and gender":["race","gender"],
     "Payer and doctor specialty":["payer_code","medical_specialty"],"How they were admitted":["admission_type_id","admission_source_id"],"Weight":["weight"]}
    used=sum(groups.values(),[]); print("unassigned",set(C.columns)-set(used)-{"diag"})
    imp={k:float(C[[c for c in v if c in C]].sum(axis=1)[alive].std()) for k,v in groups.items()}
    res["importance"]={k:v/sum(imp.values()) for k,v in sorted(imp.items(),key=lambda t:-t[1])}
    # at admission: without information only known later
    late=["discharge_disposition_id","time_in_hospital","num_lab_procedures","num_procedures","num_medications","number_diagnoses","diag_1","diag_2","diag_3","change"]
    pa=np.zeros(len(d))
    for tr_,te_ in folds:
        pa[te_]=P.predict_proba(fit(d.iloc[tr_].drop(columns=late).assign(**{c:"" for c in []}),y[tr_]) if False else fit(d.iloc[tr_].assign(**{c:("0" if c in P.NUMERIC else "") for c in late}),y[tr_]),d.iloc[te_].assign(**{c:("0" if c in P.NUMERIC else "") for c in late}))
    res["without_discharge_info_auc"]=roc_auc_score(y,pa)
    for col in ["age","number_inpatient","discharge_disposition_id","diag_1_group"]:
        x=P.clean(d,spec_of(d))
        k=x[col].clip(upper=5) if col=="number_inpatient" else x[col]
        print(pd.DataFrame({"k":k,"y":y})[alive].groupby("k").y.agg(["size","mean"]).round(3))
    print(json.dumps(res,indent=1))
    joblib.dump(fit(d,y),"model.joblib",compress=3)
