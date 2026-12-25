"""Turns raw hospital-stay rows into model inputs. Every row is handled on its own."""
import numpy as np, pandas as pd

MEDS = ["metformin","repaglinide","nateglinide","chlorpropamide","glimepiride","glipizide","glyburide",
        "tolbutamide","pioglitazone","rosiglitazone","acarbose","miglitol","troglitazone","tolazamide",
        "insulin","glyburide-metformin","glipizide-metformin","glimepiride-pioglitazone",
        "metformin-rosiglitazone","metformin-pioglitazone"]
NUM = ["time_in_hospital","num_lab_procedures","num_procedures","num_medications","number_outpatient",
       "number_emergency","number_inpatient","number_diagnoses"]
IDS = ["admission_type_id","discharge_disposition_id","admission_source_id"]
CATS = ["admission_type_id","discharge_disposition_id","admission_source_id","payer_code",
        "medical_specialty","diag1_grp","diag2_grp","diag3_grp","diag1_code","diag2_code","diag3_code","gender"]
DEAD = {"11","19","20","21"}

def read(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")
    d.columns = [str(c).strip().lstrip("\ufeff") for c in d.columns]
    return d

def col(d, c):
    if c not in d: return pd.Series("", index=d.index)
    s = d[c].astype(str).str.strip()
    return s.where(~s.isin(["?", "nan", "NaN", "NA", "NULL"]), "")

def idcol(s):                       # "1.0" -> "1"
    return s.str.replace(r"\.0+$", "", regex=True)

def grp(s):
    """Broad illness family from an ICD-9 code."""
    v = pd.to_numeric(s, errors="coerce"); f = np.floor(v)
    edges = [(1,139,"infection"),(140,239,"cancer"),(240,249,"hormone"),(250,250,"diabetes"),(251,279,"hormone"),
      (280,289,"blood"),(290,319,"mental"),(320,389,"nerve"),(390,398,"heart_other"),(401,405,"bloodpressure"),
      (410,414,"coronary"),(415,427,"heart_other"),(428,428,"heartfailure"),(429,429,"heart_other"),
      (430,438,"stroke"),(439,459,"vessels"),(460,489,"lung_infect"),(490,496,"lung_chronic"),(497,519,"lung_other"),
      (520,579,"digestive"),(580,589,"kidney"),(590,629,"urinary"),(630,679,"pregnancy"),(680,709,"skin"),
      (710,739,"joints"),(740,779,"other"),(780,799,"symptoms"),(800,999,"injury")]
    o = pd.Series("", index=s.index, dtype=object)
    for a,b,n in edges: o[(f>=a)&(f<=b)] = n
    o[s.str.upper().str.startswith("V")] = "V"; o[s.str.upper().str.startswith("E")] = "E"
    return o

def build(d):
    x = {}
    for c in NUM:
        x[c] = pd.to_numeric(col(d,c), errors="coerce")
    a = col(d,"age"); x["age"] = pd.to_numeric(a.str.extract(r"(\d+)")[0], errors="coerce")
    for c in IDS: x[c] = idcol(col(d,c))
    for c in ["payer_code","medical_specialty","gender"]: x[c] = col(d,c)
    codes = {i: col(d,f"diag_{i}") for i in (1,2,3)}
    for i,s in codes.items():
        x[f"diag{i}_grp"] = grp(s); x[f"diag{i}_code"] = s.str.split(".").str[0]
    g = pd.DataFrame({i:x[f"diag{i}_grp"] for i in (1,2,3)})
    for n in ["heartfailure","kidney","diabetes","cancer","lung_chronic","mental","skin","vessels","blood"]:
        x["any_"+n] = (g==n).any(axis=1).astype(float)
    comp = pd.concat([s.str.extract(r"^250\.(\d)")[0] for s in codes.values()],axis=1).apply(pd.to_numeric)
    x["diab_complication"] = comp.max(axis=1).fillna(-1)
    x["a1c"] = col(d,"A1Cresult").map({"None":0,"Norm":1,">7":2,">8":3}).astype(float)
    x["glu"] = col(d,"max_glu_serum").map({"None":0,"Norm":1,">200":2,">300":3}).astype(float)
    m = pd.DataFrame({c: col(d,c) for c in MEDS})
    x["n_diab_drugs"] = m.isin(["Steady","Up","Down"]).sum(axis=1).astype(float)
    x["n_up"] = (m=="Up").sum(axis=1).astype(float); x["n_down"] = (m=="Down").sum(axis=1).astype(float)
    lv = {"No":0,"Steady":1,"Down":2,"Up":3}
    for c in ["insulin","metformin","glipizide","glyburide","glimepiride","pioglitazone","rosiglitazone","repaglinide"]:
        x["drug_"+c] = m[c].map(lv).astype(float)
    x["change"] = col(d,"change").map({"No":0,"Ch":1}).astype(float)
    x["diabetesMed"] = col(d,"diabetesMed").map({"No":0,"Yes":1}).astype(float)
    x["prior_visits"] = pd.DataFrame({c:x[c] for c in ["number_outpatient","number_emergency","number_inpatient"]}).sum(axis=1)
    x["acute_visits"] = x["number_emergency"].fillna(0)+x["number_inpatient"].fillna(0)
    x["meds_per_day"] = x["num_medications"]/x["time_in_hospital"].clip(lower=1)
    x["labs_per_day"] = x["num_lab_procedures"]/x["time_in_hospital"].clip(lower=1)
    return pd.DataFrame(x)

def died(d): return idcol(col(d,"discharge_disposition_id")).isin(DEAD).values
