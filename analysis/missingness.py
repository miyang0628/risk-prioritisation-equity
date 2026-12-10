import numpy as np, pandas as pd, pyreadstat, json
from pathlib import Path
RAW=Path('../data')  # contains all 5 waves
FILES={2020:"hn20_all",2021:"hn21_all",2022:"hn22_all",2023:"hn23_all",2024:"hn24_all"}
OUTCOME_SRC=["HE_HbA1c","HE_glu","DE1_dg","HE_DM_HbA1c","DE1_32","DE1_31"]
PRED=["age","HE_BMI","HE_wc","HE_wt","HE_ht","N_EN","N_CHO","N_SUGAR","N_CHOL",
      "sm_presnt","dr_month","pa_aerobic","L_BR_FQ","edu","ho_incm","D_1_1"]
STRAT=["sex"]; USE=OUTCOME_SRC+PRED+STRAT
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
complete_mask=adults[PRED+STRAT+["diabetes"]].notna().all(axis=1)
adults["_complete"]=complete_mask
print(f"Adults >=19y: {len(adults):,}")
print(f"Complete-case: {complete_mask.sum():,} ({complete_mask.mean()*100:.1f}%)")
print(f"Dropped (incomplete): {(~complete_mask).sum():,} ({(~complete_mask).mean()*100:.1f}%)")

# income distribution: retained vs dropped. ho_incm itself may be missing in dropped -> keep as 'missing'
def incdist(sub):
    v=sub['ho_incm']
    out={}
    for q in [1,2,3,4]:
        out[f'Q{q}']=round((v==q).mean()*100,1)
    out['missing']=round(v.isna().mean()*100,1)
    return out

ret=adults[adults._complete]; drp=adults[~adults._complete]
print("\n=== Household-income distribution (%) ===")
dist=pd.DataFrame({'Retained (complete-case)':incdist(ret),'Dropped (incomplete)':incdist(drp)})
print(dist.to_string())

# Among records where ho_incm IS observed, is low income over-represented among dropped?
obs=adults[adults['ho_incm'].notna()].copy()
print("\n=== Among adults with OBSERVED income: drop rate by income quartile ===")
tab=obs.groupby('ho_incm').apply(lambda g: pd.Series({
    'n':len(g),'drop_rate_pct':round((~g._complete).mean()*100,1)}))
print(tab.to_string())
# relative risk of being dropped: Q1 vs Q4
q1=(~obs[obs.ho_incm==1]._complete).mean(); q4=(~obs[obs.ho_incm==4]._complete).mean()
print(f"\nDrop-rate ratio Q1/Q4 (observed-income adults): {q1/q4:.2f}  (Q1={q1*100:.1f}%, Q4={q4*100:.1f}%)")

# prevalence among dropped-but-outcome-observed, by income (direction of bias check)
do=adults[(~adults._complete)&adults['diabetes'].notna()&adults['ho_incm'].notna()]
print("\n=== Diabetes prevalence among DROPPED records (outcome+income observed), by income ===")
print(do.groupby('ho_incm')['diabetes'].agg(['mean','size']).round(3).to_string())

res={'n_adults':int(len(adults)),'n_complete':int(complete_mask.sum()),
     'retention_pct':round(complete_mask.mean()*100,1),
     'income_dist':dist.to_dict(),
     'drop_rate_by_income':tab.to_dict(),'drop_ratio_Q1_Q4':round(q1/q4,2)}
json.dump(res,open('./missingness_result.json','w'),indent=2)
print("\nSaved missingness_result.json")
