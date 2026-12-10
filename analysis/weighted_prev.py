import numpy as np, pandas as pd, pyreadstat
from pathlib import Path
RAW=Path('../data')
FILES={2020:"hn20_all",2021:"hn21_all",2022:"hn22_all",2023:"hn23_all",2024:"hn24_all"}
OUTCOME_SRC=["HE_HbA1c","HE_glu","DE1_dg","HE_DM_HbA1c","DE1_32","DE1_31"]
PRED=["age","HE_BMI","HE_wc","HE_wt","HE_ht","N_EN","N_CHO","N_SUGAR","N_CHOL",
      "sm_presnt","dr_month","pa_aerobic","L_BR_FQ","edu","ho_incm","D_1_1"]
STRAT=["sex"]; WT=["wt_itvex"]
USE=OUTCOME_SRC+PRED+STRAT+WT
frames=[]
for yr,fn in FILES.items():
    df,_=pyreadstat.read_sas7bdat(str(RAW/f"{fn}.sas7bdat"),usecols=USE)
    df["year"]=yr; frames.append(df)
raw=pd.concat(frames,ignore_index=True)
SENT={"L_BR_FQ":[8,9],"D_1_1":[9],"edu":[9,99]}
for c,codes in SENT.items(): raw.loc[raw[c].isin(codes),c]=np.nan
raw["diabetes"]=((raw["HE_HbA1c"]>=6.5)|(raw["HE_glu"]>=126)|(raw["DE1_dg"]==1)|
    (raw["DE1_32"]==1)|(raw["DE1_31"]==1)|(raw["HE_DM_HbA1c"]==3)).astype(float)
adults=raw[raw["age"]>=19].copy()
cc=adults.dropna(subset=PRED+STRAT+["diabetes"]).copy()  # complete-case (analytic sample)
cc["sex"]=cc["sex"].map({1:"Male",2:"Female"})

def wmean(d,wcol='wt_itvex'):
    w=d[wcol].values; y=d['diabetes'].values
    ok=~np.isnan(w)
    return np.sum(w[ok]*y[ok])/np.sum(w[ok])

print("Weight var: wt_itvex (interview+exam). n with weight in CC:", cc['wt_itvex'].notna().sum(), "/", len(cc))
print("\n=== Diabetes prevalence: unweighted vs survey-weighted (complete-case analytic sample) ===")
for sx in ['Male','Female','All']:
    d = cc if sx=='All' else cc[cc.sex==sx]
    uw=d['diabetes'].mean(); ww=wmean(d)
    print(f"{sx:7s}: unweighted {uw*100:5.1f}%   weighted {ww*100:5.1f}%")

print("\n=== By income quartile (All sexes) ===")
for q in [1,2,3,4]:
    d=cc[cc.ho_incm==q]
    print(f"  Income Q{q}: unweighted {d['diabetes'].mean()*100:5.1f}%   weighted {wmean(d)*100:5.1f}%   (n={len(d)})")
