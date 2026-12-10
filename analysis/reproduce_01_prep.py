import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat

KN = Path("data")
OUT = Path("data"); OUT.mkdir(parents=True, exist_ok=True)
SEED = 42; np.random.seed(SEED)

FILES = {2020:"hn20_all",2021:"hn21_all",2022:"hn22_all",2023:"hn23_all",2024:"hn24_all"}
OUTCOME_SRC = ["HE_HbA1c","HE_glu","DE1_dg","HE_DM_HbA1c","DE1_32","DE1_31"]
PRED = ["age","HE_BMI","HE_wc","HE_wt","HE_ht","N_EN","N_CHO","N_SUGAR","N_CHOL",
        "sm_presnt","dr_month","pa_aerobic","L_BR_FQ","edu","ho_incm","D_1_1"]
STRAT = ["sex"]
# survey-weight candidates (KNHANES): examination/nutrition weights vary by wave
WT_CANDIDATES = ["wt_tot","wt_itvex","wt_ntr","wt_itv","wt_ex"]

# discover which weight columns each file actually has
frames=[]; wt_used=None
for yr,fn in FILES.items():
    # read full header to find available columns
    _, meta = pyreadstat.read_sas7bdat(str(KN/f"{fn}.sas7bdat"), metadataonly=True)
    cols = set(meta.column_names)
    wtcol = next((w for w in WT_CANDIDATES if w in cols), None)
    use = [c for c in OUTCOME_SRC+PRED+STRAT if c in cols]
    if wtcol: use = use + [wtcol]
    df,_ = pyreadstat.read_sas7bdat(str(KN/f"{fn}.sas7bdat"), usecols=use)
    if wtcol and wtcol!="wt_tot":
        df = df.rename(columns={wtcol:"wt_tot"})
    df["year"]=yr
    df["wt_src"]= wtcol if wtcol else "none"
    frames.append(df)
    print(f"{fn}: n={len(df)}, weight col={wtcol}")
raw = pd.concat(frames, ignore_index=True)
print(f"Stacked {len(raw):,} records")

SENTINEL={"L_BR_FQ":[8,9],"D_1_1":[9],"edu":[9,99]}
for c,codes in SENTINEL.items():
    if c in raw: raw.loc[raw[c].isin(codes),c]=np.nan

raw["diabetes"]=((raw.get("HE_HbA1c")>=6.5)|(raw.get("HE_glu")>=126)|
    (raw.get("DE1_dg")==1)|(raw.get("DE1_32")==1)|(raw.get("DE1_31")==1)|
    (raw.get("HE_DM_HbA1c")==3)).astype("float")

adults = raw[raw["age"]>=19].copy()
analytic = adults.dropna(subset=PRED+STRAT+["diabetes"]).reset_index(drop=True)
analytic["sex"]=analytic["sex"].map({1:"Male",2:"Female"})
analytic["diabetes"]=analytic["diabetes"].astype(int)
print(f"Adults>=19: {len(adults):,}  Complete-case: {len(analytic):,}  Retention {len(analytic)/len(adults)*100:.1f}%")
print("Prevalence M/F/Tot:",
      round(analytic[analytic.sex=='Male'].diabetes.mean()*100,1),
      round(analytic[analytic.sex=='Female'].diabetes.mean()*100,1),
      round(analytic.diabetes.mean()*100,1))

KEEP = PRED+["sex","diabetes","year"] + (["wt_tot"] if "wt_tot" in analytic else [])
analytic[KEEP].to_parquet(OUT/"analytic_dataset.parquet", index=False)
# also keep an adults-level file (with income + weight + missingness flag) for sensitivity
adults2 = adults.copy()
adults2["complete"] = adults2.index.isin(
    adults.dropna(subset=PRED+STRAT+["diabetes"]).index).astype(int)
acols = ["age","ho_incm","diabetes","sex","complete"] + (["wt_tot"] if "wt_tot" in adults2 else [])
adults2[[c for c in acols if c in adults2]].to_parquet(OUT/"adults_for_missing.parquet", index=False)
print("has weight column:", "wt_tot" in analytic)
print("Saved analytic_dataset.parquet and adults_for_missing.parquet")
