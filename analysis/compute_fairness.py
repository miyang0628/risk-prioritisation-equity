import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(42)

REPO='..'
SEGFRAC={'male':0.25,'female':0.40}

def boot_ci(stat_fn, *arrays, n=2000, alpha=0.05):
    idx=np.arange(len(arrays[0])); vals=[]
    for _ in range(n):
        b=rng.choice(idx,size=len(idx),replace=True)
        try: vals.append(stat_fn(*[a[b] for a in arrays]))
        except Exception: pass
    vals=np.array([v for v in vals if v==v])
    if len(vals)==0: return (np.nan,np.nan)
    return (np.percentile(vals,100*alpha/2), np.percentile(vals,100*(1-alpha/2)))

def rates(y,flag):
    # positive decision = in priority segment (flag=1)
    P=(y==1); N=(y==0)
    tpr = flag[P].mean() if P.sum()>0 else np.nan   # = 1 - FNR
    fpr = flag[N].mean() if N.sum()>0 else np.nan
    return tpr,fpr

rows=[]
auc_rows=[]
for sex in ['male','female']:
    df=pd.read_parquet(f'{REPO}/data/scored_{sex}.parquet')
    y=df['diabetes'].values.astype(int)
    p=df['prob_cal'].values.astype(float)
    inc=df['ho_incm'].values
    thr=np.quantile(p,1-SEGFRAC[sex])
    flag=(p>=thr).astype(int)
    for q in [1,2,3,4]:
        m=(inc==q)
        yq,fq,pq=y[m],flag[m],p[m]
        tpr,fpr=rates(yq,fq)
        fnr=1-tpr
        tpr_ci=boot_ci(lambda yy,ff: rates(yy,ff)[0], yq,fq)
        fpr_ci=boot_ci(lambda yy,ff: rates(yy,ff)[1], yq,fq)
        # subgroup AUC
        try:
            auc=roc_auc_score(yq,pq); auc_ci=boot_ci(lambda yy,pp: roc_auc_score(yy,pp), yq,pq)
        except Exception:
            auc,auc_ci=np.nan,(np.nan,np.nan)
        rows.append(dict(sex=sex,income=q,n=int(m.sum()),prev=round(yq.mean(),3),
                         flag_rate=round(fq.mean(),3),
                         TPR=round(tpr,3),TPR_lo=round(tpr_ci[0],3),TPR_hi=round(tpr_ci[1],3),
                         FPR=round(fpr,3),FPR_lo=round(fpr_ci[0],3),FPR_hi=round(fpr_ci[1],3),
                         FNR=round(fnr,3),
                         AUC=round(auc,3),AUC_lo=round(auc_ci[0],3),AUC_hi=round(auc_ci[1],3)))
    # equalized-odds gaps Q1 vs Q4
    sub=pd.DataFrame([r for r in rows if r['sex']==sex])
    q1=sub[sub.income==1].iloc[0]; q4=sub[sub.income==4].iloc[0]
    auc_rows.append(dict(sex=sex,
        TPR_gap_Q1_Q4=round(q1.TPR-q4.TPR,3),
        FPR_gap_Q1_Q4=round(q1.FPR-q4.FPR,3),
        FNR_gap_Q1_Q4=round(q1.FNR-q4.FNR,3),
        AUC_gap_Q1_Q4=round(q1.AUC-q4.AUC,3)))

res=pd.DataFrame(rows)
gaps=pd.DataFrame(auc_rows)
res.to_csv('./fairness_by_income.csv',index=False)
gaps.to_csv('./equalized_odds_gaps.csv',index=False)
pd.set_option('display.width',200,'display.max_columns',30)
print("=== Per-income-quartile rates (positive decision = priority-segment flag) ===")
print(res.to_string(index=False))
print("\n=== Equalized-odds gaps (Q1 lowest - Q4 highest) ===")
print(gaps.to_string(index=False))
