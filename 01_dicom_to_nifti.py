"""Convert ADNI FDG-PET DICOM series ("Coreg, Avg, Std Img and Vox Siz, Uniform
6mm Res") to NIfTI.

Usage: python 01_dicom_to_nifti.py <dicom_root> <nifti_out_dir>
<dicom_root> is the folder downloaded from the ADNI IDA (PTID/series/date/I<image id>/*.dcm).
"""
import glob
import os
import sys

import nibabel as nib
import numpy as np
import pydicom


def dcm2nii(series_dir):
    ds = [pydicom.dcmread(f) for f in glob.glob(f'{series_dir}/*.dcm')]
    iop = np.array(ds[0].ImageOrientationPatient, float)
    r, c = iop[:3], iop[3:]
    n = np.cross(r, c)
    ds.sort(key=lambda x: np.dot(n, np.array(x.ImagePositionPatient, float)))
    vol = np.stack([x.pixel_array.astype(np.float32) * float(getattr(x, 'RescaleSlope', 1))
                    + float(getattr(x, 'RescaleIntercept', 0)) for x in ds], -1)
    ps = [float(v) for v in ds[0].PixelSpacing]
    p0 = np.array(ds[0].ImagePositionPatient, float)
    p1 = np.array(ds[-1].ImagePositionPatient, float)
    A = np.eye(4)
    A[:3, 0] = c * ps[0]
    A[:3, 1] = r * ps[1]
    A[:3, 2] = (p1 - p0) / (len(ds) - 1)
    A[:3, 3] = p0
    A = np.diag([-1, -1, 1, 1]) @ A  # LPS -> RAS
    return nib.Nifti1Image(vol, A)


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for d in sorted(glob.glob(f'{src}/*/*/*/I*')):
        out = f'{dst}/{os.path.basename(d)}.nii.gz'
        if not os.path.exists(out):
            nib.save(dcm2nii(d), out)
    print('converted', len(glob.glob(f'{dst}/*.nii.gz')))
