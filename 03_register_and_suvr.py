"""Spatially normalize each FDG image to the SPM12 PET template (ANTs affine + SyN)
and extract regional SUVRs for the 90 cerebral AAL regions, using the whole
cerebellum (AAL regions 91-116, volume-weighted) as reference.

Usage: python 03_register_and_suvr.py <nifti_dir> <spm12_PET.nii> <aal.nii> <aal_labels.txt> <participants.csv> <out_dir>
<aal_labels.txt>: the AAL label file (one region per line, name in the 2nd column).
<participants.csv>: output of 02_build_participants.py (columns PTID, image_id, group).
Writes <out_dir>/FDG_AAL90_SUVR.csv.
"""
import os
import sys

import ants
import numpy as np
import pandas as pd

nii_dir, tmpl_path, aal_path, lab_path, part_csv, out_dir = sys.argv[1:7]
os.makedirs(f'{out_dir}/reg', exist_ok=True)
tmpl = ants.image_read(tmpl_path)
aal = ants.resample_image_to_target(ants.image_read(aal_path), tmpl,
                                    interp_type='genericLabel').numpy().astype(int)
masks = [aal == l for l in range(1, 117)]
labels = [l.split()[1] for l in open(lab_path).read().strip().splitlines()][:116]
tm = tmpl.numpy()
brain = tm > tm.max() * 0.2

P = pd.read_csv(part_csv)
rows, qc = [], []
for iid in P.image_id:
    cache = f'{out_dir}/reg/{iid}.npz'
    if not os.path.exists(cache):
        reg = ants.registration(tmpl, ants.image_read(f'{nii_dir}/{iid}.nii.gz'),
                                type_of_transform='SyN')
        w = reg['warpedmovout'].numpy()
        np.savez(cache, means=np.array([w[m].mean() for m in masks]),
                 nvox=np.array([m.sum() for m in masks]),
                 corr=np.corrcoef(w[brain], tm[brain])[0, 1])
    z = np.load(cache)
    m, nv = z['means'], z['nvox']
    cereb = (m[90:116] * nv[90:116]).sum() / nv[90:116].sum()
    rows.append(m[:90] / cereb)
    qc.append(float(z['corr']))

S = pd.DataFrame(rows, columns=labels[:90])
S.insert(0, 'group', P.group.values)
S.insert(0, 'image_id', P.image_id.values)
S.insert(0, 'PTID', P.PTID.values)
S['template_corr'] = qc
S.to_csv(f'{out_dir}/FDG_AAL90_SUVR.csv', index=False)
print('SUVR written for', len(S), 'scans; median template r =', round(float(np.median(qc)), 3))
