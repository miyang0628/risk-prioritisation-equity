import numpy as np, pandas as pd
from pathlib import Path
import scipy.stats as st
DATA = Path("data")
SEGFRAC = {"male":0.25,"female":0.40}

def hc1_lpm(y, x_q1, x_q4):
    # flag ~ 1 + I(Q1) + I(Q4) restricted to Q1,Q4 : test coef on Q1 (ref Q4)
    # build design on subset Q1 or Q4
    pass

rows=[]
for sex in ["male","female"]:
    df=pd.read_parquet(DATA/f"scored_{sex}.parquet")
    p=df["prob_cal"].values; inc=df["ho_incm"].values
    thr=np.quantile(p,1-SEGFRAC[sex]); flag=(p>=thr).astype(float)
    m=np.isin(inc,[1,4]); y=flag[m]; q1=(inc[m]==1).astype(float)
    n1=int((inc[m]==1).sum()); n4=int((inc[m]==4).sum())
    # ---- LPM with HC1 robust SE: y = b0 + b1*q1 ----
    X=np.column_stack([np.ones_like(q1), q1])
    XtX_inv=np.linalg.inv(X.T@X)
    beta=XtX_inv@X.T@y
    resid=y-X@beta
    n,k=X.shape
    # HC1
    S=(X*resid[:,None])
    meat=S.T@S
    cov=XtX_inv@meat@XtX_inv*(n/(n-k))
    se=np.sqrt(np.diag(cov))
    t=beta[1]/se[1]; p_lpm=2*(1-st.norm.cdf(abs(t)))
    # ---- Logistic (Newton-Raphson, simple) ----
    import numpy as _np
    b=_np.zeros(2)
    for _ in range(100):
        eta=X@b; mu=1/(1+_np.exp(-eta)); W=mu*(1-mu)
        WX=X*W[:,None]
        H=X.T@WX
        g=X.T@(y-mu)
        step=_np.linalg.solve(H,g); b=b+step
        if _np.max(_np.abs(step))<1e-10: break
    covb=_np.linalg.inv(H)
    se_b=_np.sqrt(_np.diag(covb))
    zlog=b[1]/se_b[1]; p_log=2*(1-st.norm.cdf(abs(zlog)))
    OR=np.exp(b[1])
    rows.append(dict(sex=sex,n_Q1=n1,n_Q4=n4,
        flag_Q1=round(y[q1==1].mean(),3),flag_Q4=round(y[q1==0].mean(),3),
        LPM_diff=round(beta[1],3),LPM_se=round(se[1],4),LPM_p=p_lpm,
        logit_OR=round(OR,2),logit_z=round(zlog,2),logit_p=p_log))
r=pd.DataFrame(rows)
for c in ["LPM_p","logit_p"]:
    r[c]=r[c].apply(lambda x:"<0.001" if x<0.001 else f"{x:.3f}")
print(r.to_string(index=False))
r.to_csv("results/tables/lpm_logit.csv",index=False)
