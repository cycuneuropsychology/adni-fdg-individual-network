"""Shared definitions: AAL90 network assignment, individual metabolic networks
(Huang et al. 2020 effect-size method) and graph metrics (area under the curve
across densities 0.05-0.50)."""
import numpy as np
import pandas as pd
import bct
from scipy import stats

# Seven large-scale networks (Yeo et al. 2011) assigned to AAL regions (region
# stem; _L / _R appended per hemisphere).
NET = {
    'DMN': ['Frontal_Sup_Orb', 'Frontal_Sup_Medial', 'Frontal_Med_Orb', 'Cingulum_Post',
            'Angular', 'Precuneus', 'Temporal_Mid'],
    'FPN': ['Frontal_Sup', 'Frontal_Mid', 'Frontal_Mid_Orb', 'Frontal_Inf_Tri', 'Caudate'],
    'SAL': ['Frontal_Inf_Oper', 'Insula', 'Cingulum_Ant', 'Cingulum_Mid', 'SupraMarginal',
            'Temporal_Sup'],
    'DAN': ['Parietal_Sup', 'Parietal_Inf', 'Thalamus'],
    'SMN': ['Precentral', 'Rolandic_Oper', 'Supp_Motor_Area', 'Postcentral',
            'Paracentral_Lobule', 'Putamen', 'Pallidum', 'Heschl'],
    'VIS': ['Calcarine', 'Cuneus', 'Lingual', 'Occipital_Sup', 'Occipital_Mid',
            'Occipital_Inf', 'Fusiform', 'Temporal_Inf'],
    'LIM': ['Frontal_Inf_Orb', 'Olfactory', 'Rectus', 'Hippocampus', 'ParaHippocampal',
            'Amygdala', 'Temporal_Pole_Sup', 'Temporal_Pole_Mid'],
}
SIDES = ['Bi', 'L', 'R']
NODAL = ['aDc', 'aNCp', 'aNe', 'aNLe', 'aBc']
SUBNET = ['Eg', 'Eloc', 'Cp']
DENSITIES = np.round(np.arange(0.05, 0.501, 0.05), 2)
N_ROI = 90
IU = np.triu_indices(N_ROI, 1)
N_EDGE = len(IU[0])


def side_cols(stems, side):
    sides = ['L', 'R'] if side == 'Bi' else [side]
    return [f'{r}_{s}' for r in stems for s in sides]


def individual_network(x, ref):
    """x: one participant's 90 regional SUVRs; ref: reference (CN) SUVR matrix.
    ESD(i,j) = |(x_i-mu_i)-(x_j-mu_j)| / sqrt((s_i^2+s_j^2)/2);
    edge = (1 - tanh(ESD)) * reference inter-regional Pearson r."""
    mu = ref.mean(0)
    sd = ref.std(0, ddof=1)
    r_ref = np.corrcoef(ref.T)
    d = x - mu
    esd = np.abs(d[:, None] - d[None, :]) / np.sqrt((sd[:, None] ** 2 + sd[None, :] ** 2) / 2)
    M = (1 - np.tanh(esd)) * r_ref
    np.fill_diagonal(M, 0)
    return M


def _binary_graph(M, density):
    order = np.argsort(-M[IU])
    A = np.zeros((N_ROI, N_ROI))
    sel = order[:int(round(density * N_EDGE))]
    A[IU[0][sel], IU[1][sel]] = 1
    return A + A.T


def nodal_metrics_auc(M):
    """Nodal degree (aDc), clustering (aNCp), nodal efficiency (aNe), nodal local
    efficiency (aNLe) and betweenness (aBc), each as AUC across densities."""
    out = {k: [] for k in NODAL}
    for s in DENSITIES:
        A = _binary_graph(M, s)
        D = bct.distance_bin(A)
        ok = np.isfinite(D) & (D > 0)
        invD = np.zeros_like(D)
        invD[ok] = 1 / D[ok]
        out['aDc'].append(A.sum(0))
        out['aNCp'].append(bct.clustering_coef_bu(A))
        out['aNe'].append(invD.sum(1) / (N_ROI - 1))
        out['aNLe'].append(bct.efficiency_bin(A, local=True))
        out['aBc'].append(bct.betweenness_bin(A) / ((N_ROI - 1) * (N_ROI - 2)))
    return {k: np.trapezoid(np.array(v), DENSITIES, axis=0) for k, v in out.items()}


def subnetwork_metrics_auc(M, subsets):
    """Global efficiency (Eg), mean local efficiency (Eloc) and mean clustering (Cp)
    of each within-network subgraph of the thresholded whole-brain graph."""
    acc = {k: {m: [] for m in SUBNET} for k in subsets}
    for s in DENSITIES:
        A = _binary_graph(M, s)
        for k, ix in subsets.items():
            a = A[np.ix_(ix, ix)]
            acc[k]['Eg'].append(bct.efficiency_bin(a))
            acc[k]['Eloc'].append(np.mean(bct.efficiency_bin(a, local=True)))
            acc[k]['Cp'].append(np.mean(bct.clustering_coef_bu(a)))
    return {(k[0], k[1], m): np.trapezoid(v, DENSITIES) for k, d in acc.items() for m, v in d.items()}


def partial_corr(x, y, Z):
    """Partial Pearson correlation of x and y adjusting for columns of Z."""
    Z = np.column_stack([np.ones(len(x)), Z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r = np.corrcoef(rx, ry)[0, 1]
    df = len(x) - Z.shape[1] - 1
    t = r * np.sqrt(df / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), df)


def bh_fdr(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def harrell_c(time, event, risk):
    t, e, r = map(np.asarray, (time, event, risk))
    comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    num = ((r[:, None] > r[None, :]) & comp).sum() + 0.5 * ((r[:, None] == r[None, :]) & comp).sum()
    return num / comp.sum()


def zscore(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / np.nanstd(v, ddof=1)
