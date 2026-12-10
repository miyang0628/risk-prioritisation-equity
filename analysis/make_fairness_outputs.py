import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.calibration import calibration_curve
rng=np.random.default_rng(42)
REPO='..'
SEGFRAC={'male':0.25,'female':0.40}

# ---------- Reliability-by-income figure (grayscale, 16:9-ish two panels) ----------
fig,axes=plt.subplots(1,2,figsize=(10,4.2),dpi=300)
greys={1:'0.1',2:'0.4',3:'0.6',4:'0.78'}
mk={1:'o',2:'s',3:'^',4:'D'}
for ax,sex in zip(axes,['male','female']):
    df=pd.read_parquet(f'{REPO}/data/scored_{sex}.parquet')
    for q in [1,2,3,4]:
        m=df['ho_incm']==q
        y=df.loc[m,'diabetes'].values; p=df.loc[m,'prob_cal'].values
        frac_pos,mean_pred=calibration_curve(y,p,n_bins=5,strategy='quantile')
        ax.plot(mean_pred,frac_pos,marker=mk[q],color=greys[q],lw=1.3,ms=5,
                label=f'Income Q{q}'+(' (lowest)' if q==1 else ' (highest)' if q==4 else ''))
    ax.plot([0,0.6],[0,0.6],ls=':',color='0.3',lw=1)
    ax.set_title(f'{sex.capitalize()}',fontsize=11)
    ax.set_xlabel('Mean predicted probability',fontsize=9)
    ax.set_ylabel('Observed frequency',fontsize=9)
    ax.set_xlim(0,0.65); ax.set_ylim(0,0.65)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7,frameon=False,loc='upper left')
    ax.set_facecolor('white')
fig.patch.set_facecolor('white')
plt.tight_layout()
plt.savefig('./fig_reliability_by_income.png',facecolor='white',bbox_inches='tight')
print("Saved reliability figure.")

# ---------- LaTeX table from the computed fairness CSV ----------
res=pd.read_csv('./fairness_by_income.csv')
def fmt(r):
    return (f"{r['AUC']:.3f} [{r['AUC_lo']:.3f}, {r['AUC_hi']:.3f}]",
            f"{r['FPR']:.3f} [{r['FPR_lo']:.3f}, {r['FPR_hi']:.3f}]",
            f"{r['FNR']:.3f}")
lines=[]
for sex in ['male','female']:
    sub=res[res.sex==sex]
    for _,r in sub.iterrows():
        a,fp,fn=fmt(r)
        q=int(r['income']); qlab=f"Q{q}"+(" (lowest)" if q==1 else " (highest)" if q==4 else "")
        lines.append(f"{sex.capitalize() if q==1 else ''} & {qlab} & {int(r['n'])} & {r['flag_rate']:.3f} & {fp} & {fn} & {a} \\\\")
print("\n".join(lines))
