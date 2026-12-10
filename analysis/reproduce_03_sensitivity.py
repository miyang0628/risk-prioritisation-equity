import json
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat

KN = Path("data")
DATA = Path("data")
OUT = Path("results/tables"); OUT.mkdir(exist_ok=True)
FILES={2020:"hn20_all",2021:"hn21_all",2022:"hn22_all",2023:"hn23_all",2024:"hn24_all"}
OUTCOME_SRC=["HE_HbA1c","HE_glu","DE1_dg","HE_DM_HbA1c","DE1_32","DE1_31"]
PRED=["age","HE_BMI","HE_wc","HE_wt","HE_ht","N_EN","N_CHO","N_SUGAR","N_CHOL",
      "sm_presnt","dr_month","pa_aerobic","L_BR_FQ","edu","ho_incm","D_1_1"]
STRAT=["sex"]; WT="wt_itvex"
SEGFRAC={"Male":0.25,"Female":0.40}

# rebuild complete-case analytic sample WITH wt_itvex, merged to scored probs
frames=[]
for yr,fn in FILES.items():
    _,meta=pyreadstat.read_sas7bdat(str(KN/f"{fn}.sas7bdat"),metadataonly=True)
    use=[c for c in OUTCOME_SRC+PRED+STRAT+[WT] if c in set(meta.column_names)]
    df,_=pyreadstat.read_sas7bdat(str(KN/f"{fn}.sas7bdat"),usecols=use)
    df["year"]=yr; frames.append(df)
raw=pd.concat(frames,ignore_index=True)
SENT={"L_BR_FQ":[8,9],"D_1_1":[9],"edu":[9,99]}
for c,codes in SENT.items(): raw.loc[raw[c].isin(codes),c]=np.nan
raw["diabetes"]=((raw["HE_HbA1c"]>=6.5)|(raw["HE_glu"]>=126)|(raw["DE1_dg"]==1)|
    (raw["DE1_32"]==1)|(raw["DE1_31"]==1)|(raw["HE_DM_HbA1c"]==3)).astype(float)
adults=raw[raw["age"]>=19].copy()
cc=adults.dropna(subset=PRED+STRAT+["diabetes"]).reset_index(drop=True)
cc["sex"]=cc["sex"].map({1:"Male",2:"Female"})
cc["diabetes"]=cc["diabetes"].astype(int)
print("wt_itvex present in CC:", cc[WT].notna().sum(), "/", len(cc))

# attach calibrated prob + flag by matching the scored parquet order (same prep, same order)
rows=[]
for sx in ["Male","Female"]:
    sc=pd.read_parquet(DATA/f"scored_{sx.lower()}.parquet").reset_index(drop=True)
    ccs=cc[cc.sex==sx].reset_index(drop=True)
    assert len(sc)==len(ccs), f"len mismatch {sx}: {len(sc)} vs {len(ccs)}"
    # sanity: same diabetes vector & income vector order
    same = (sc["diabetes"].values==ccs["diabetes"].values).mean()
    d=ccs.copy(); d["prob_cal"]=sc["prob_cal"].values
    thr=np.quantile(d["prob_cal"].values, 1-SEGFRAC[sx])
    d["flag"]=(d["prob_cal"].values>=thr).astype(int)
    d["w"]=d[WT].values
    print(f"[{sx}] order-match diabetes={same:.3f}  thr={thr:.3f}")
    for q in [1,2,3,4]:
        g=d[d.ho_incm==q]
        w=g["w"].values; ok=~np.isnan(w)
        uw_flag=g["flag"].mean()*100
        w_flag=np.sum(w[ok]*g["flag"].values[ok])/np.sum(w[ok])*100
        uw_prev=g["diabetes"].mean()*100
        w_prev=np.sum(w[ok]*g["diabetes"].values[ok])/np.sum(w[ok])*100
        rows.append(dict(sex=sx,income=q,n=len(g),
            flag_unw=round(uw_flag,1),flag_wtd=round(w_flag,1),
            prev_unw=round(uw_prev,1),prev_wtd=round(w_prev,1)))

res=pd.DataFrame(rows)
# Q1/Q4 ratios, unweighted vs weighted
print("\n=== SENSITIVITY: segment-inclusion (flag) & prevalence, unweighted vs survey-weighted ===")
print(res.to_string(index=False))
summary=[]
for sx in ["Male","Female"]:
    r=res[res.sex==sx].set_index("income")
    fr_uw=r.loc[1,"flag_unw"]/r.loc[4,"flag_unw"]
    fr_w =r.loc[1,"flag_wtd"]/r.loc[4,"flag_wtd"]
    pr_uw=r.loc[1,"prev_unw"]/r.loc[4,"prev_unw"]
    pr_w =r.loc[1,"prev_wtd"]/r.loc[4,"prev_wtd"]
    summary.append(dict(sex=sx,
        flag_ratio_Q1Q4_unw=round(fr_uw,2),flag_ratio_Q1Q4_wtd=round(fr_w,2),
        prev_ratio_Q1Q4_unw=round(pr_uw,2),prev_ratio_Q1Q4_wtd=round(pr_w,2)))
sm=pd.DataFrame(summary)
print("\n=== Q1/Q4 ratios: unweighted vs weighted (gradient survives weighting?) ===")
print(sm.to_string(index=False))
res.to_csv(OUT/"sensitivity_weighted.csv",index=False)
sm.to_csv(OUT/"sensitivity_ratios.csv",index=False)
json.dump({"by_income":rows,"ratios":summary},open(OUT/"sensitivity.json","w"),indent=2)
print("\nSaved sensitivity_weighted.csv, sensitivity_ratios.csv")
