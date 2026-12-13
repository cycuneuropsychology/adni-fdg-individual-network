"""Assemble the baseline participant table and longitudinal follow-up.

Usage: python 02_build_participants.py <fdg_list.csv> <PTDEMOG.csv> <UCBERKELEY_AMY_6MM.csv> <UWNPSYCHSUM.csv> <DXSUM.csv> <out_dir>

<fdg_list.csv>: one row per participant with columns PTID, image_id (numeric IDA
image id), FDG (scan date) and group (NC or MCI): the baseline FDG scans selected
from ADNIGO/ADNI-2 (see README).
Amyloid status/Centiloid and ADNI composite scores are taken from the record
closest to the FDG scan within 365 days.
Writes participants.csv (baseline) and cognition_long.csv (all follow-up visits).
"""
import sys

import numpy as np
import pandas as pd

lst_p, dem_p, amy_p, uw_p, dx_p, out = sys.argv[1:7]
lst = pd.read_csv(lst_p)
lst['FDG'] = pd.to_datetime(lst.FDG, format='mixed')
lst['RID'] = lst.PTID.str[-4:].astype(int)


def first_valid(s):
    s = s.dropna()
    return s.iloc[0] if s.size else np.nan


dm = pd.read_csv(dem_p, low_memory=False)
dm['VISDATE'] = pd.to_datetime(dm.VISDATE, errors='coerce')
dem = dm.sort_values(['RID', 'VISDATE']).groupby('RID').agg(
    PTGENDER=('PTGENDER', first_valid), PTDOB=('PTDOB', first_valid),
    PTEDUCAT=('PTEDUCAT', first_valid)).reset_index()


def nearest(df, date_col, cols, window=365):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    m = lst[['RID', 'FDG']].merge(df[['RID', date_col] + cols], on='RID')
    m['gap'] = (m[date_col] - m.FDG).dt.days
    m = m[m.gap.abs() <= window]
    return m.loc[m.groupby('RID').gap.apply(lambda g: g.abs().idxmin())][['RID'] + cols]


COG = ['ADNI_MEM', 'ADNI_EF', 'ADNI_LAN', 'ADNI_VS']
amy = nearest(pd.read_csv(amy_p, low_memory=False), 'SCANDATE', ['AMYLOID_STATUS', 'CENTILOIDS'])
uw_all = pd.read_csv(uw_p, low_memory=False)
uw = nearest(uw_all, 'EXAMDATE', COG)
B = lst.merge(dem, on='RID', how='left').merge(amy, on='RID', how='left').merge(uw, on='RID', how='left')
B['Age'] = (B.FDG - pd.to_datetime(B.PTDOB, errors='coerce', format='mixed')).dt.days / 365.25
B['Female'] = (B.PTGENDER == 2).astype(float)
B['Edu'] = B.PTEDUCAT
B['image_id'] = 'I' + B.image_id.astype(str)
B['MCI'] = (B.group == 'MCI').astype(int)
B['Apos'] = B.AMYLOID_STATUS

# Progression: CN -> MCI or dementia; MCI -> dementia (DXSUM DIAGNOSIS 1=CN, 2=MCI, 3=AD)
dx = pd.read_csv(dx_p, low_memory=False)
dx['EXAMDATE'] = pd.to_datetime(dx.EXAMDATE, errors='coerce')
Dx = B[['RID', 'FDG', 'MCI']].merge(dx[['RID', 'EXAMDATE', 'DIAGNOSIS']], on='RID')
Dx['t'] = (Dx.EXAMDATE - Dx.FDG).dt.days / 365.25
Dx = Dx[(Dx.t > 0.05) & Dx.DIAGNOSIS.isin([1, 2, 3])]
ev_cn = Dx[(Dx.MCI == 0) & (Dx.DIAGNOSIS >= 2)].groupby('RID').t.min()
ev_mci = Dx[(Dx.MCI == 1) & (Dx.DIAGNOSIS == 3)].groupby('RID').t.min()
last = Dx.groupby('RID').t.max()
t_ev = np.where(B.MCI == 1, B.RID.map(ev_mci), B.RID.map(ev_cn))
B['event'] = pd.notna(t_ev).astype(int)
B['time'] = pd.Series(t_ev).fillna(B.RID.map(last)).values
B.to_csv(f'{out}/participants.csv', index=False)

uw_all['EXAMDATE'] = pd.to_datetime(uw_all.EXAMDATE, errors='coerce')
LG = B[['RID', 'FDG']].merge(uw_all[['RID', 'EXAMDATE'] + COG], on='RID')
LG['t'] = (LG.EXAMDATE - LG.FDG).dt.days / 365.25
LG = LG[LG.t >= -0.5].sort_values(['RID', 't'])
LG.to_csv(f'{out}/cognition_long.csv', index=False)
print(B.groupby(['group', 'Apos'], dropna=False).size())
