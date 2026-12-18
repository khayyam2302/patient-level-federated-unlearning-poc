# Patient-level federated unlearning: population vs per-patient auditing

Code for the proof of concept in:

> Khan MA, Ghaffar F, Shvetsov AV. *Verifiable patient-level federated unlearning in healthcare AI: a narrative review of methods, privacy assurance and clinical validation.* Submitted to BMC Medical Informatics and Decision Making.

The experiment asks whether a population-average membership-inference attack can "pass" an unlearned model that a per-patient attack (U-LiRA; Hayes et al., 2025) shows still carries the patient, and what happens when a patient with records at two hospitals is removed at only one of them.

## Setup

- **Data:** UCI Heart Disease, four centres (Cleveland, Hungary, Switzerland, Long Beach VA), as used in the FLamby Fed-Heart-Disease task. After dropping `slope`, `ca` and `thal` and any record with a missing value, 740 patients remain (303 / 261 / 46 / 130).
- **Split:** 70/30 per centre, stratified by label (517 train, 223 test).
- **Two-site patients:** 20 Cleveland training patients get a second, slightly perturbed record at the Hungarian centre.
- **Model:** one-hidden-layer MLP (32 units), FedAvg over four clients, 60 rounds, 2 local epochs.
- **Runs:** 80. In each run, 10 of the 20 two-site patients are trained on and then removed; the other 10 are never included.
- **Arms:**

| Arm | Description |
|---|---|
| `orig` | No removal (reference) |
| `exact` | Exact federated retraining without both records |
| `exact_site` | Exact retraining, Cleveland record only (linkage missed) |
| `approx` | 10 steps of clipped gradient ascent on both records + 5 FedAvg repair rounds |
| `approx_site` | Same approximate method, Cleveland record only |

- **Attacks:** population attack (one threshold on the patient score) and U-LiRA (per-patient Gaussians fitted on 64 shadow runs, evaluated on 16 held-out runs).
- **Clinical metrics:** test AUROC, Brier score, calibration slope, calibration-in-the-large, and sex and age subgroup gaps.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python poc.py   # downloads the data on first run, then takes under a minute on a laptop CPU
```

`results/` already holds the tables reported in the paper. A fresh run reproduces them exactly (fixed seeds; tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.10).

## Data source

The canonical source is the UCI Machine Learning Repository: Janosi A, Steinbrunn W, Pfisterer M, Detrano R. *Heart Disease* (1988), https://doi.org/10.24432/C52P4X (CC BY 4.0). On first run, `poc.py` downloads the processed files from GitHub mirrors into `data/` and checks these SHA-256 prefixes:

| File | Rows | SHA-256 (first 12) |
|---|---|---|
| processed.cleveland.data | 303 | a74b7efa387b |
| processed.hungarian.data | 294 | d1ad108f7857 |
| processed.switzerland.data | 123 | 834a405ccf5b |
| processed.va.data | 200 | e7c93d8d0d2a |

If you download the files from UCI yourself, place them in `data/` under these names.

## Output files

- `results/poc_results_by_arm.csv`: attack AUROCs with 95% bootstrap intervals, TPR at 5% FPR, and clinical metrics (mean and SD over 80 runs) for each arm.
- `results/poc_per_patient_ulira_auc.csv`: per-patient U-LiRA AUROC for the approximate, exact and one-site arms.

## Limitations

Small tabular data, simulated two-site patients, a simulated federation, pooled feature standardisation, and one generic approximate method. The approximate method is a stand-in for the gradient-based family, not a reproduction of a published federated unlearning method. The results illustrate a qualitative point; they do not estimate failure rates on clinical imaging or EHR data.

## Licence

MIT. See `LICENSE`.
