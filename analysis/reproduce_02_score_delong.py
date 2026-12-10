import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb, scipy.stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = Path("data")
MODELS = Path("models")
OUT = Path("results/tables"); OUT.mkdir(exist_ok=True)
SEED = 42; np.random.seed(SEED)
PRED = ["age","HE_BMI","HE_wc","HE_wt","HE_ht","N_EN","N_CHO","N_SUGAR","N_CHOL",
        "sm_presnt","dr_month","pa_aerobic","L_BR_FQ","edu","ho_incm","D_1_1"]
SEGFRAC = {"male":0.25,"female":0.40}

# ---- DeLong correlated-ROC test (two models) -- from repo notebook 03 ----
def compute_midrank(x):
    J=np.argsort(x); Z=x[J]; N=len(x); T=np.zeros(N); i=0
    while i<N:
        j=i
        while j<N and Z[j]==Z[i]: j+=1
        T[i:j]=0.5*(i+j-1)+1; i=j
    T2=np.empty(N); T2[J]=T; return T2

def delong_two(y, p1, p2):
    y=np.asarray(y); pos=y==1; neg=y==0; m=pos.sum(); n=neg.sum()
    preds=np.vstack([p1,p2]); tx=preds[:,pos]; ty=preds[:,neg]
    tz=np.concatenate([tx,ty],axis=1); k=2
    v01=np.empty((k,m)); v10=np.empty((k,n)); aucs=np.empty(k)
    for r in range(k):
        mrx=compute_midrank(tx[r]); mry=compute_midrank(ty[r]); mrz=compute_midrank(tz[r])
        aucs[r]=(mrz[:m].sum()-m*(m+1)/2)/(m*n)
        v01[r]=(mrz[:m]-mrx)/n; v10[r]=1.0-(mrz[m:]-mry)/m
    sx=np.cov(v01); sy=np.cov(v10); s=sx/m+sy/n
    d=aucs[0]-aucs[1]; var=s[0,0]+s[1,1]-2*s[0,1]
    if var<=0: return aucs[0],aucs[1],d,1.0,np.nan
    z=d/np.sqrt(var); p=2*(1-scipy.stats.norm.cdf(abs(z)))
    return aucs[0],aucs[1],d,p,z

# ---- DeLong for two INDEPENDENT ROC AUCs (different subgroups) ----
# variance of a single AUC via its structural components (Sen/Hanley), then z-test
def auc_variance(y,p):
    y=np.asarray(y); pos=y==1; neg=y==0; m=pos.sum(); n=neg.sum()
    tx=p[pos][None,:]; ty=p[neg][None,:]; tz=np.concatenate([tx,ty],axis=1)
    mrx=compute_midrank(tx[0]); mry=compute_midrank(ty[0]); mrz=compute_midrank(tz[0])
    auc=(mrz[:m].sum()-m*(m+1)/2)/(m*n)
    v01=(mrz[:m]-mrx)/n; v10=1.0-(mrz[m:]-mry)/m
    var=np.var(v01,ddof=1)/m + np.var(v10,ddof=1)/n
    return auc,var,m,n

def delong_independent(y1,p1,y2,p2):
    a1,var1,m1,n1=auc_variance(y1,p1); a2,var2,m2,n2=auc_variance(y2,p2)
    d=a1-a2; var=var1+var2
    z=d/np.sqrt(var); p=2*(1-scipy.stats.norm.cdf(abs(z)))
    return a1,a2,d,p,z,var1,var2

results={}; delong_rows=[]; scored={}
for sx in ["Male","Female"]:
    s=pd.read_parquet(DATA/"analytic_dataset.parquet")
    s=s[s.sex==sx].reset_index(drop=True)
    X=s[PRED].values; y=s["diabetes"].values
    params=json.load(open(MODELS/f"xgb_{sx.lower()}_params.json"))
    base=xgb.XGBClassifier(**params,eval_metric="logloss",random_state=SEED,n_jobs=4)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    p_raw=cross_val_predict(base,X,y,cv=cv,method="predict_proba",n_jobs=4)[:,1]
    # Platt using saved params if present, else fit
    pf=MODELS/f"platt_{sx.lower()}.json"
    eps=1e-6; logit=np.log(np.clip(p_raw,eps,1-eps)/np.clip(1-p_raw,eps,1-eps))
    if pf.exists():
        pp=json.load(open(pf)); coef=pp["coef"]; icpt=pp["intercept"]
        z=coef*logit+icpt; p_cal=1/(1+np.exp(-z))
    else:
        platt=LogisticRegression().fit(logit.reshape(-1,1),y); p_cal=platt.predict_proba(logit.reshape(-1,1))[:,1]
    s=s.assign(prob_raw=p_raw, prob_cal=p_cal)
    s.to_parquet(DATA/f"scored_{sx.lower()}.parquet", index=False)
    scored[sx]=s
    overall_auc=roc_auc_score(y,p_cal)
    print(f"[{sx}] n={len(y)} overall AUC(cal)={overall_auc:.3f} raw={roc_auc_score(y,p_raw):.3f}")
    # subgroup AUCs by income
    for q in [1,2,3,4]:
        m=s.ho_incm==q
        results[(sx,q)] = (s.diabetes[m].values, s.prob_cal[m].values)
    # DeLong Q1 vs Q4 (independent subgroups)
    y1,p1=results[(sx,1)]; y4,p4=results[(sx,4)]
    a1,a4,d,pval,zz,v1,v4=delong_independent(y1,p1,y4,p4)
    delong_rows.append(dict(sex=sx, comparison="Q1 vs Q4",
        AUC_Q1=round(a1,3), AUC_Q4=round(a4,3), delta=round(d,3),
        z=round(zz,3), p_value=pval, se=round(np.sqrt(v1+v4),4)))
    # also adjacent and Q1 vs Q2, Q1 vs Q3 for completeness
    for qa,qb in [(1,2),(1,3),(2,4),(3,4)]:
        ya,pa=results[(sx,qa)]; yb,pb=results[(sx,qb)]
        aa,ab,dd,pp2,zz2,_,_=delong_independent(ya,pa,yb,pb)
        delong_rows.append(dict(sex=sx, comparison=f"Q{qa} vs Q{qb}",
            AUC_Q1=round(aa,3), AUC_Q4=round(ab,3), delta=round(dd,3),
            z=round(zz2,3), p_value=pp2, se=np.nan))

dl=pd.DataFrame(delong_rows)
dl["p_fmt"]=dl["p_value"].apply(lambda x: "<0.001" if x<0.001 else f"{x:.3f}")
dl.to_csv(OUT/"delong_income.csv", index=False)
print("\n=== DeLong tests: subgroup AUC comparisons by income (independent-sample) ===")
print(dl[["sex","comparison","AUC_Q1","AUC_Q4","delta","z","p_fmt"]].to_string(index=False))
