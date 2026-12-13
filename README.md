# Amyloid-dependent DMN hub integration in individual FDG-PET metabolic networks

Analysis code for:

> Chen K-T, Huang S-Y, et al. Amyloid-dependent reorganization of left default mode network hub integration in individual FDG-PET metabolic networks: associations with cognition and progression to Alzheimer's dementia. *Eur J Nucl Med Mol Imaging* (submitted).

The pipeline builds one metabolic network per participant from a single [18F]FDG-PET scan with the effect-size method of Huang et al. (Front Neurosci 2020;14:344), computes graph metrics with the Brain Connectivity Toolbox, and tests how amyloid status modifies network measures and their associations with cognition and progression.

## Data

No ADNI data are included. ADNI data are available to qualified researchers at [adni.loni.usc.edu](https://adni.loni.usc.edu) after approval of a data use application; the ADNI Data Use Agreement does not allow redistribution.

You need:

| Input | Source |
|---|---|
| Baseline FDG-PET, "Coreg, Avg, Std Img and Vox Siz, Uniform 6mm Res" (DICOM) | ADNI Image and Data Archive, ADNIGO and ADNI-2 |
| `fdg_list.csv`: PTID, image_id, FDG (scan date), group (NC/MCI) | Your image download list |
| PTDEMOG, UCBERKELEY_AMY_6MM, UWNPSYCHSUM (ADNI composites), DXSUM | ADNI study data tables |
| SPM12 PET template (`toolbox/OldNorm/PET.nii`) | SPM12 |
| AAL atlas (SPM12 version) and its label file | e.g. `nilearn.datasets.fetch_atlas_aal(version='SPM12')` |

## Pipeline

Run the scripts in `scripts/` in order; `<out>` is one output folder.

```bash
python scripts/01_dicom_to_nifti.py <dicom_root> <nifti_dir>
python scripts/02_build_participants.py fdg_list.csv PTDEMOG.csv UCBERKELEY_AMY_6MM.csv UWNPSYCHSUM.csv DXSUM.csv <out>
python scripts/03_register_and_suvr.py <nifti_dir> PET.nii aal.nii aal_labels.txt <out>/participants.csv <out>
python scripts/04_individual_networks.py <out>
python scripts/05_cross_sectional.py <out>
python scripts/06_longitudinal.py <out> 1000
```

| Step | What it does |
|---|---|
| 01 | DICOM to NIfTI |
| 02 | Baseline table: demographics, amyloid status and Centiloid (UC Berkeley 6 mm) and ADNI composites nearest the FDG scan within 365 days; progression (CN to MCI/dementia, MCI to dementia) and follow-up cognition |
| 03 | ANTs affine + SyN registration to the SPM12 PET template; 90 cerebral AAL regional SUVRs, whole-cerebellum reference |
| 04 | Individual networks: ESD(i,j) = \|(x_i − μ_i) − (x_j − μ_j)\| / √((s_i² + s_j²)/2); edge = (1 − tanh ESD) × CN reference correlation. CN referenced leave-one-out, MCI to all CN. Binary graphs at densities 0.05–0.50 (step 0.05); nodal degree, clustering, nodal efficiency, nodal local efficiency, betweenness and subnetwork global/local efficiency and clustering as area under the curve |
| 05 | Network-level means (seven Yeo networks; left, right, bilateral); diagnosis × amyloid interaction; network–cognition partial correlations and amyloid moderation; FDR across networks |
| 06 | Linear mixed models of cognitive slopes; Cox models of conversion; incremental value over SUVR and Centiloid (likelihood-ratio test, Harrell's C with optimism correction, NRI, IDI, time-dependent AUC) |

The AAL-to-network assignment is in `scripts/netlib.py` (`NET`).

## Environment

Python 3.13 with the packages pinned in `requirements.txt`. Registration of 580 scans takes several hours on a single CPU; network construction about 1 h.

## License

MIT (see `LICENSE`).
