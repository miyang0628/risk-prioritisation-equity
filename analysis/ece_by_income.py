# Subgroup Expected Calibration Error (ECE) by income quartile (manuscript section 3.5 / Figure 8)
import numpy as np, pandas as pd
REPO='..'
def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e, N = 0.0, len(y)
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            e += (m.sum() / N) * abs(p[m].mean() - y[m].mean())
    return e
for sex in ['male', 'female']:
    df = pd.read_parquet(f'{REPO}/data/scored_{sex}.parquet')
    for q in [1, 2, 3, 4]:
        m = df['ho_incm'] == q
        y = df.loc[m, 'diabetes'].values.astype(int)
        p = df.loc[m, 'prob_cal'].values
        print(sex, f'Q{q}', 'ECE', round(ece(y, p), 3), 'n', int(m.sum()))
