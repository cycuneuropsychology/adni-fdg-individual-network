"""Longitudinal analyses of DMN network metrics: cognitive slopes (linear mixed
models), conversion (Cox regression) and incremental prognostic value over
regional SUVR and Centiloid (likelihood-ratio test, Harrell's C with bootstrap
optimism correction, NRI, IDI and time-dependent AUC).

Usage: python 06_longitudinal.py <out_dir> [n_bootstrap=1000]
Metrics are z-scored across all participants; HRs are per 1 SD.
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netlib import NET, NODAL, SUBNET, harrell_c, side_cols

out = sys.argv[1]
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
rng = np.random.default_rng(2026)
B = pd.read_csv(f'{out}/participants.csv')
LG = pd.read_csv(f'{out}/cognition_long.csv')
S = pd.read_csv(f'{out}/FDG_AAL90_SUVR.csv')
L = pd.read_csv(f'{out}/nodal_metrics.csv')
SN = pd.read_csv(f'{out}/subnetwork_metrics.csv')
COV = 'Age+Female+Edu'
METRICS = ['aNe', 'aDc', 'aBc', 'aNLe', 'aNCp'] + SUBNET + ['SUVR']

for side in ['L', 'Bi']:
    c = side_cols(NET['DMN'], side)
    for m in METRICS:
        if m == 'SUVR':
            v = S[c].mean(axis=1).values
        elif m in SUBNET:
            v = SN[f'DMN_{side}_{m}'].values
        else:
            v = L[L.metric == m][c].mean(axis=1).values
        B[f'{m}_{side}'] = (v - v.mean()) / v.std()
B['CL_z'] = (B.CENTILOIDS - B.CENTILOIDS.mean()) / B.CENTILOIDS.std()
LG = LG.merge(B[['RID', 'MCI', 'Apos', 'Age', 'Female', 'Edu'] + [f'{m}_{s}' for m in METRICS for s in ['L', 'Bi']]], on='RID')

# 1. Cognitive slopes and Cox models by group
rows = []
groups = [('CN A-', 0, 0), ('CN A+', 0, 1), ('MCI A-', 1, 0), ('MCI A+', 1, 1)]
for side in ['L', 'Bi']:
    for m in METRICS:
        x = f'{m}_{side}'
        for lab, dx, a in groups:
            G = B[(B.MCI == dx) & (B.Apos == a)].dropna(subset=['time'])
            G = G[G.time > 0]
            forms = [('demog', f'{x}+{COV}')]
            if m != 'SUVR':
                forms += [('+SUVR', f'{x}+SUVR_{side}+{COV}'), ('+CL', f'{x}+CL_z+{COV}'),
                          ('+SUVR+CL', f'{x}+SUVR_{side}+CL_z+{COV}')]
            for adj, f in forms:
                g = G.dropna(subset=['CENTILOIDS']) if 'CL' in adj else G
                r = PHReg.from_formula(f'time ~ {f}', g, status=g.event.values).fit()
                i = list(r.model.exog_names).index(x)
                rows.append(dict(side=side, metric=m, group=lab, test=f'Cox HR {adj}', est=np.exp(r.params[i]),
                                 lo=np.exp(r.params[i] - 1.96 * r.bse[i]), hi=np.exp(r.params[i] + 1.96 * r.bse[i]),
                                 p=r.pvalues[i], n=len(g), events=int(g.event.sum())))
            for o in ['ADNI_MEM', 'ADNI_EF', 'ADNI_LAN', 'ADNI_VS']:
                d = LG[(LG.MCI == dx) & (LG.Apos == a)].dropna(subset=[o])
                mm = smf.mixedlm(f'{o} ~ t*{x} + t*Age + t*Female + t*Edu', d, groups=d.RID,
                                 re_formula='~t').fit(reml=True, method='lbfgs')
                rows.append(dict(side=side, metric=m, group=lab, test=f'{o} slope (SD/y per SD)',
                                 est=mm.params[f't:{x}'], p=mm.pvalues[f't:{x}'], n=d.RID.nunique()))
pd.DataFrame(rows).to_csv(f'{out}/longitudinal_DMN.csv', index=False)


# 2. Incremental prognostic value in A+ MCI (left DMN)
def cox(d, X):
    return PHReg(d.time.values, d[X].values, status=d.event.values, ties='breslow').fit(disp=0)


def incremental(label, d, M0, M1):
    d = d.dropna(subset=['time', 'event'] + M1).copy()
    m0, m1 = cox(d, M0), cox(d, M1)
    c0, c1 = harrell_c(d.time, d.event, d[M0].values @ m0.params), harrell_c(d.time, d.event, d[M1].values @ m1.params)
    LR = 2 * (m1.llf - m0.llf)
    dC, opt0, opt1 = [], [], []
    for _ in range(NB):
        db = d.iloc[rng.integers(0, len(d), len(d))]
        try:
            b0, b1 = cox(db, M0), cox(db, M1)
        except Exception:
            continue
        cb0, cb1 = harrell_c(db.time, db.event, db[M0].values @ b0.params), harrell_c(db.time, db.event, db[M1].values @ b1.params)
        dC.append(cb1 - cb0)
        opt0.append(cb0 - harrell_c(d.time, d.event, d[M0].values @ b0.params))
        opt1.append(cb1 - harrell_c(d.time, d.event, d[M1].values @ b1.params))
    lo, hi = np.percentile(dC, [2.5, 97.5])
    return dict(model=label, n=len(d), events=int(d.event.sum()), C_base=c0, C_full=c1, dC=c1 - c0, dC_lo=lo, dC_hi=hi,
                C_base_opt=c0 - np.mean(opt0), C_full_opt=c1 - np.mean(opt1), LR=LR, df=len(M1) - len(M0),
                p_LR=stats.chi2.sf(LR, len(M1) - len(M0)))


base = ['Age', 'Female', 'Edu']
Ap = B[(B.MCI == 1) & (B.Apos == 1)]
inc = [incremental('A+ MCI: demog+SUVR+CL vs +aNe', Ap, base + ['SUVR_L', 'CL_z'], base + ['SUVR_L', 'CL_z', 'aNe_L']),
       incremental('A+ MCI: demog+SUVR+CL vs +aDc', Ap, base + ['SUVR_L', 'CL_z'], base + ['SUVR_L', 'CL_z', 'aDc_L']),
       incremental('A+ MCI: demog+CL vs +SUVR', Ap, base + ['CL_z'], base + ['CL_z', 'SUVR_L']),
       incremental('A+ MCI: demog+CL vs +aNe', Ap, base + ['CL_z'], base + ['CL_z', 'aNe_L']),
       incremental('All MCI: demog+Apos+SUVR+CL vs +aNe', B[B.MCI == 1], base + ['Apos', 'SUVR_L', 'CL_z'],
                   base + ['Apos', 'SUVR_L', 'CL_z', 'aNe_L'])]
pd.DataFrame(inc).to_csv(f'{out}/incremental_Cindex.csv', index=False)


# 3. Category-free NRI, IPCW IDI and time-dependent AUC at 2 and 3 years (A+ MCI)
def km(T, E, censoring=False):
    ev = (E == 0) if censoring else (E == 1)
    ut = np.unique(T[ev])
    if not len(ut):
        return lambda x, left=False: np.ones(len(np.atleast_1d(x)))
    S = np.cumprod(1 - np.array([((T == u) & ev).sum() for u in ut]) / np.array([(T >= u).sum() for u in ut]))

    def f(x, left=False):
        idx = np.searchsorted(ut, np.atleast_1d(x), side='left' if left else 'right') - 1
        return np.where(idx >= 0, S[np.maximum(idx, 0)], 1.0)
    return f


def risk(d, X, t):
    m = cox(d, X)
    tm, H = m.baseline_cumulative_hazard[0][0], m.baseline_cumulative_hazard[0][1]
    H0 = H[tm <= t][-1] if (tm <= t).any() else 0.0
    return 1 - np.exp(-H0 * np.exp(d[X].values @ m.params))


M0, M1 = base + ['SUVR_L', 'CL_z'], base + ['SUVR_L', 'CL_z', 'aNe_L']


def reclass(d, t):
    T, E = d.time.values, d.event.values
    p0, p1 = risk(d, M0, t), risk(d, M1, t)
    PD = 1 - km(T, E)(t)[0]
    up, dn = p1 > p0, p1 < p0
    PDup, PDdn = 1 - km(T[up], E[up])(t)[0], 1 - km(T[dn], E[dn])(t)[0]
    nri_e = (PDup * up.mean() - PDdn * dn.mean()) / PD
    nri_ne = ((1 - PDdn) * dn.mean() - (1 - PDup) * up.mean()) / (1 - PD)
    case, ctrl = (T <= t) & (E == 1), T > t
    w = 1 / np.maximum(km(T, E, censoring=True)(T[case], left=True), 1e-6)
    idi = (np.average(p1[case], weights=w) - np.average(p0[case], weights=w)) - (p1[ctrl].mean() - p0[ctrl].mean())

    def auc(p):
        cmp = (p[case][:, None] > p[ctrl][None, :]) + 0.5 * (p[case][:, None] == p[ctrl][None, :])
        return (cmp * w[:, None]).sum() / (w.sum() * ctrl.sum())
    a0, a1 = auc(p0), auc(p1)
    return dict(NRI=nri_e + nri_ne, NRI_events=nri_e, NRI_nonevents=nri_ne, IDI=idi, AUC_base=a0, AUC_full=a1, dAUC=a1 - a0)


d = Ap.dropna(subset=['time', 'event'] + M1)
res = []
for t in [2, 3]:
    est = reclass(d, t)
    bs = []
    for _ in range(NB):
        try:
            bs.append(reclass(d.iloc[rng.integers(0, len(d), len(d))], t))
        except Exception:
            pass
    bs = pd.DataFrame(bs)
    for k, v in est.items():
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        res.append(dict(horizon_y=t, metric=k, est=v, lo=lo, hi=hi, n_boot=len(bs)))
pd.DataFrame(res).to_csv(f'{out}/NRI_IDI_tdAUC.csv', index=False)
print(pd.DataFrame(inc).round(3).to_string(index=False))
