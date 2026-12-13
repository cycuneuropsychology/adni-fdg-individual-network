"""Cross-sectional analyses: diagnosis x amyloid interaction on network metrics,
and network-cognition associations by diagnosis and amyloid status.

Usage: python 05_cross_sectional.py <out_dir>
Metrics are z-scored across participants with known amyloid status. Linear models
adjust for age, sex and education. Benjamini-Hochberg FDR across the seven
networks within each metric x hemisphere (x outcome x group) family.
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netlib import NET, NODAL, SIDES, SUBNET, bh_fdr, partial_corr, side_cols

out = sys.argv[1]
B = pd.read_csv(f'{out}/participants.csv')
S = pd.read_csv(f'{out}/FDG_AAL90_SUVR.csv')
L = pd.read_csv(f'{out}/nodal_metrics.csv')
SN = pd.read_csv(f'{out}/subnetwork_metrics.csv')
assert (B.image_id.values == S.image_id.values).all()

METRICS = ['aNe', 'aDc', 'aBc', 'aNLe', 'aNCp'] + SUBNET + ['SUVR']
cols = {}
for n, rs in NET.items():
    for side in SIDES:
        c = side_cols(rs, side)
        for m in NODAL:
            cols[f'{n}_{m}_{side}'] = L[L.metric == m][c].mean(axis=1).values
        for m in SUBNET:
            cols[f'{n}_{m}_{side}'] = SN[f'{n}_{side}_{m}'].values
        cols[f'{n}_SUVR_{side}'] = S[c].mean(axis=1).values
D = pd.concat([B.reset_index(drop=True), pd.DataFrame(cols)], axis=1)
D = D[D.Apos.notna()].copy()
D['grp'] = D.group + np.where(D.Apos == 1, '+', '-')
COV = 'Age+Female+Edu'
COG = ['ADNI_MEM', 'ADNI_EF', 'ADNI_LAN', 'ADNI_VS']

grp_rows, cog_rows = [], []
for n in NET:
    for side in SIDES:
        for m in METRICS:
            v = f'{n}_{m}_{side}'
            if not D[v].std() > 0:  # constant metric (e.g. a tiny subgraph): nothing to test
                continue
            D['z'] = (D[v] - D[v].mean()) / D[v].std()
            means = D.groupby('grp').z.mean()
            fit = smf.ols(f'z~MCI*Apos+{COV}', D).fit()
            cn = smf.ols(f'z~Apos+{COV}', D[D.MCI == 0]).fit()
            mci = smf.ols(f'z~Apos+{COV}', D[D.MCI == 1]).fit()
            grp_rows.append(dict(network=n, side=side, metric=m,
                                 **{f'mean_{g}': means[g] for g in ['NC-', 'NC+', 'MCI-', 'MCI+']},
                                 CN_adj_diff=cn.params['Apos'], CN_p=cn.pvalues['Apos'],
                                 MCI_adj_diff=mci.params['Apos'], MCI_p=mci.pvalues['Apos'],
                                 interaction_beta=fit.params['MCI:Apos'], interaction_p=fit.pvalues['MCI:Apos']))
            for o in COG:
                row = dict(network=n, side=side, metric=m, outcome=o)
                for dx in (0, 1):
                    for a in (0, 1):
                        G = D[(D.MCI == dx) & (D.Apos == a)].dropna(subset=[o])
                        r, p = partial_corr(G.z.values, G[o].values, G[['Age', 'Female', 'Edu']].values)
                        key = f"{'MCI' if dx else 'NC'}{'+' if a else '-'}"
                        row[f'{key}_r'], row[f'{key}_p'] = r, p
                    G = D[D.MCI == dx].dropna(subset=[o])
                    row[f"{'MCI' if dx else 'NC'}_moderation_p"] = smf.ols(f'{o}~z*Apos+{COV}', G).fit().pvalues['z:Apos']
                if m != 'SUVR':  # independence from regional SUVR in A+ MCI
                    G = D[(D.MCI == 1) & (D.Apos == 1)].dropna(subset=[o])
                    row['MCI+_r_adjSUVR'], row['MCI+_p_adjSUVR'] = partial_corr(
                        G.z.values, G[o].values, G[['Age', 'Female', 'Edu', f'{n}_SUVR_{side}']].values)
                cog_rows.append(row)

G = pd.DataFrame(grp_rows)
G['interaction_q'] = G.groupby(['metric', 'side']).interaction_p.transform(bh_fdr)
C = pd.DataFrame(cog_rows)
for key in ['NC-', 'NC+', 'MCI-', 'MCI+']:
    C[f'{key}_q'] = C.groupby(['metric', 'side', 'outcome'])[f'{key}_p'].transform(bh_fdr)
for key in ['NC', 'MCI']:
    C[f'{key}_moderation_q'] = C.groupby(['metric', 'side', 'outcome'])[f'{key}_moderation_p'].transform(bh_fdr)
G.to_csv(f'{out}/dx_by_amyloid_interaction.csv', index=False)
C.to_csv(f'{out}/network_cognition_by_group.csv', index=False)
print(G[(G.network == 'DMN') & (G.side == 'L')].round(3).to_string(index=False))
