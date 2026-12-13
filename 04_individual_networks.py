"""Build one individual metabolic network per participant and compute nodal and
subnetwork graph metrics. CN participants are referenced to all other CN
(leave-one-out); MCI participants to all CN.

Usage: python 04_individual_networks.py <out_dir>
Reads <out_dir>/FDG_AAL90_SUVR.csv; writes nodal_metrics.csv (long format:
one row per participant x metric, 90 region columns) and subnetwork_metrics.csv.
"""
import sys

import numpy as np
import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netlib import NET, SIDES, individual_network, nodal_metrics_auc, subnetwork_metrics_auc, side_cols

out = sys.argv[1]
S = pd.read_csv(f'{out}/FDG_AAL90_SUVR.csv')
REG = list(S.columns[3:93])
X = S[REG].values
is_cn = (S.group == 'NC').values
cn_X = X[is_cn]
subsets = {(n, side): [REG.index(c) for c in side_cols(rs, side)] for n, rs in NET.items() for side in SIDES}

nodal_rows, sub_rows = [], []
for i in range(len(S)):
    ref = np.delete(X, [i], 0)[np.delete(is_cn, [i])] if is_cn[i] else cn_X
    M = individual_network(X[i], ref)
    for metric, v in nodal_metrics_auc(M).items():
        nodal_rows.append({'PTID': S.PTID[i], 'image_id': S.image_id[i], 'group': S.group[i],
                           'metric': metric, **dict(zip(REG, v))})
    sm = subnetwork_metrics_auc(M, subsets)
    sub_rows.append({'PTID': S.PTID[i], 'image_id': S.image_id[i], 'group': S.group[i],
                     **{f'{n}_{side}_{m}': v for (n, side, m), v in sm.items()}})
    if (i + 1) % 50 == 0:
        print(i + 1, 'of', len(S))

pd.DataFrame(nodal_rows).to_csv(f'{out}/nodal_metrics.csv', index=False)
pd.DataFrame(sub_rows).to_csv(f'{out}/subnetwork_metrics.csv', index=False)
