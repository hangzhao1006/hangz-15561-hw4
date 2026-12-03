# Wrist-IMU Action Recognition (UTD-MHAD)

15.561 HW4: an AI-assisted machine-learning project.
Webpage: <https://hangzhao1006.github.io/hangz-15561-hw4/> (built from `docs/index.html` with GitHub Pages; see "Publishing" below).

This project recognises which of 27 actions a person performed from a 3-axis
accelerometer plus 3-axis gyroscope on the wrist. It compares three
approaches on people the system has never seen:

| Approach | Type | What it learns from |
|---|---|---|
| DTW template matching | **non-AI** | nothing is trained; a new recording is matched to stored reference recordings by elastic distance |
| Random forest on 240 hand-crafted features | classical ML | labelled training recordings |
| Residual 1-D CNN on the raw signal | deep learning | labelled training recordings |

It reuses and re-evaluates the IMU branch of my earlier PG-MoE project
([Multi-Modal-AI/final_project](https://github.com/hangzhao1006/Multi-Modal-AI/tree/main/final_project)). That project picked its best epoch by looking at test accuracy
after every epoch. Here, all choices are made with cross-validation on the
training subjects only, and the test subjects are scored once
(see `scripts/04_original_protocol_leakage.py` for how much difference that makes).

<!-- RESULTS:START -->
## Results (test subjects 2, 4, 6, 8)

| Method | Type | Accuracy (seed 0) | 5-seed mean ± sd | Macro-F1 |
|---|---|---|---|---|
| Random forest | classical ML | 85.6% | 86.3% ± 0.8 | 0.845 |
| 1-D CNN | deep learning | 84.9% | 84.5% ± 0.6 | 0.835 |
| DTW, all templates | non-AI | 79.1% | – | 0.779 |
| DTW, 1 template per class | non-AI | 71.4% | – | 0.688 |
| Always guess the most common class | trivial reference | 3.7% | – | 0.003 |

CNN vs random forest: McNemar p = 0.78 (tie). Both beat DTW (p = 0.006 and 0.003).  
Original project's protocol (best epoch picked on test): 81.2% ± 0.9; last epoch: 80.0% ± 0.8.
<!-- RESULTS:END -->

## Reproducing the results

Tested with Python 3.10–3.13 on CPU only (no GPU needed). A full run takes about 30 minutes on a laptop.

```bash
git clone https://github.com/hangzhao1006/hangz-15561-hw4.git && cd hangz-15561-hw4
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Get the data

The 861 inertial recordings used here are **included in this repository** under
`data/UTD-MHAD/Inertial/` (6.8 MB), so no download is needed. They come from
UTD-MHAD (Chen, Jafari & Kehtarnavaz, ICIP 2015), which is free for research use;
please cite the paper below if you reuse them.

To use a fresh copy instead, download **Inertial.zip** from the official page
<https://personal.utdallas.edu/~kehtar/UTD-MHAD.html> and unzip it so the files sit at

```
data/UTD-MHAD/Inertial/a1_s1_t1_inertial.mat
...                    (861 files)
```

If the official site is unavailable, the same 861 files are mirrored at
<https://github.com/sanjeetarya001/UTD_MHAD_Dataset> (folder `Inertial/`).
`scripts/01_check_data.py` checks every file against the SHA-256 list in
`data_manifest.txt`, so you can confirm you have exactly the data behind the reported numbers.

### 2. Run everything

```bash
bash run_all.sh
```

or step by step:

| Script | What it does | Output |
|---|---|---|
| `python -m pytest -q tests` | 21 unit tests for input validation & preprocessing | – |
| `scripts/01_check_data.py` | verifies the dataset, summary statistics | `results/data_summary.json` |
| `scripts/02_model_selection.py` | leave-one-subject-out CV on training subjects 1,3,5,7 to choose every hyper-parameter (≈15 min) | `results/model_selection.json` |
| `scripts/02b_confidence_thresholds.py` | per-model confidence threshold for the UNCERTAIN flag, from out-of-fold predictions on training subjects | `results/thresholds.json` |
| `scripts/03_final_evaluation.py` | refits the chosen configs on all training subjects and scores test subjects 2,4,6,8 once (CNN and RF over 5 seeds) | `results/final_results.json`, `results/test_predictions.npz`, `models/cnn_seed0.pt` |
| `scripts/04_original_protocol_leakage.py` | reruns the original project's protocol (best epoch picked on test) | `results/original_protocol.json` |
| `scripts/05_robustness.py` | noisy / truncated / sped-up / partly missing inputs, plus invalid-input handling | `results/robustness.json` |
| `scripts/06_make_figures.py` | all figures from saved results (no training) | `figures/*.png`, `docs/data.json` |
| `scripts/07_build_webpage.py` | fills the webpage template with the numbers from `results/` | `docs/index.html` |

Every number on the webpage is inserted by `07_build_webpage.py` from the JSON
files in `results/`. None are typed in by hand.

CNN results depend slightly on hardware and PyTorch version. Seeds are fixed,
but CPU/GPU kernels are not bit-identical, so expect ±1 percentage point per seed.
The random forest and DTW numbers should reproduce exactly.

### 3. Classify a single recording

```bash
python predict.py data/UTD-MHAD/Inertial/a5_s2_t1_inertial.mat
python predict.py my_recording.csv     # T rows x 6 columns: ax ay az (g), gx gy gz (deg/s)
```

Invalid input (wrong shape, too short/long, constant, out of physical range,
>10 % missing) is rejected with a message and exit code 2; small gaps are interpolated.
Predictions below the model's confidence threshold (`results/thresholds.json`, chosen by CV on training subjects) are flagged `UNCERTAIN`.

## Repository layout

```
har/            library code
  data.py         loading, input validation, fixed-length preprocessing, standardisation
  features.py     hand-crafted features for the random forest
  cnn.py          1-D CNN, augmentation, training loop (fixed epochs, no test peeking)
  templates.py    DTW template matching (non-AI baseline)
  metrics.py      accuracy + bootstrap CI, macro-F1, top-3, McNemar, risk-coverage
  pipeline.py     glue used by the scripts
scripts/        numbered pipeline steps (see table above)
tests/          unit tests
predict.py      command-line classifier
results/        JSON outputs of every step (committed)
figures/        PNG figures (committed)
models/         trained CNN used by predict.py
docs/           webpage (GitHub Pages root)
```

## Publishing the webpage

Push the repository to GitHub, then go to Settings → Pages → Build from branch →
`main` / `/docs`. The page will be at <https://hangzhao1006.github.io/hangz-15561-hw4/>.
Open that URL in a private window to check it works without being signed in.

## No secrets

The project makes no API calls and needs no keys.

## Data citation

C. Chen, R. Jafari, N. Kehtarnavaz. "UTD-MHAD: A Multimodal Dataset for Human
Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor."
IEEE ICIP 2015.
