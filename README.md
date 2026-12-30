<div align="center">

# 🦿 Lokomat Gait Analysis & Joint-Angle Prediction

**End-to-end ML pipeline for robotic gait rehabilitation: signal cleaning → kinematic analysis → joint-angle forecasting → explainable AI → therapist decision-support app**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/SHAP-XAI-FF0D57?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white"/>
</p>

<img src="assets/model_comparison.png" width="90%" alt="Validation MAE by model and patient profile"/>

<sub>Validation MAE (°) of all models, overall and per patient profile. The MLP cuts error by ~90% vs. the persistence baseline.</sub>

</div>

---

## 📌 Overview

The **Lokomat** is a treadmill-based robotic exoskeleton used in gait rehabilitation. It measures hip and knee angles while the therapist sets body-weight support (BWS), guidance force (GF) and speed.

This project uses the **RehabSynth v1.0** dataset (85 synthetic patients · 850 sessions · 20 Hz · 4 joint angles) to:

1. 🧹 **Clean** raw sensor streams: detect NaNs, spikes and freezes, interpolate short gaps and apply a Butterworth filter
2. 📐 **Analyze** gait kinematics: cycle detection, range of motion (ROM), symmetry, cycle variability, velocity, acceleration and jerk
3. 🔮 **Predict** all four joint angles **50 ms ahead** from the last **2 s** of motion
4. 🔍 **Explain** the predictions with **SHAP**: which joint and which part of the history drives each prediction?
5. 🖥️ **Serve** the results in an interactive **Streamlit decision-support panel** for therapists

> ⚠️ The data is **synthetic**. The results are not a diagnosis or a clinical efficacy claim.

---

## 🏆 Results

Validation set: **15 held-out patients, 30,000 windows**. Patients never overlap between train and validation.

| Model | Best setting | MAE (°) | Skill vs. persistence |
|---|---|---|---|
| Persistence (baseline) | next = last value | 3.234 | — |
| Ridge | α = 1 | 0.742 | 0.771 |
| kNN | k = 15 | 0.476 | 0.853 |
| HistGradientBoosting | lr 0.05 · 31 leaves | 0.387 | 0.880 |
| LightGBM | 31 leaves | 0.387 | 0.880 |
| **MLP** | **(256, 128) · α = 0.001** | **0.336** | **0.896** |

*Skill = 1 − MAE / MAE<sub>persistence</sub>*

- Per joint, the MLP reaches hip 0.28–0.29° and knee 0.39°. Knee errors are about 1.4× hip errors because the knee has a larger ROM and moves faster.
- The hardest profile is P4 (irregular gait, 0.402°) and the easiest is P2 (restricted ROM, 0.299°).

---

## 🧠 Method

### 1. Signal cleaning
- Timestamps are mapped to a regular **20 Hz grid**.
- **Isolated-spike rule:** a sample counts as a spike only if it jumps away from **both** neighbours in opposite directions (hip > 5°, knee > 6.5°). This avoids false alarms during fast knee swing.
- Freezes are flagged, gaps of **≤ 1.2 s** are interpolated and longer gaps are kept as NaN.
- A 4th-order **6 Hz Butterworth** low-pass filter is applied. The model input uses a **causal** (past-only) version.
- Only the stable segment (30–570 s) is analyzed.

<img src="assets/signal_cleaning.png" width="90%" alt="Raw vs cleaned joint-angle signal"/>

### 2. Kinematic analysis
- Gait cycles are detected from hip-angle peaks: **670,946 cycles** in total.
- Per cycle: **ROM**, cycle duration and its coefficient of variation, and the **affected/healthy-side symmetry** ratio.
- Angular velocity, acceleration and jerk are computed from the filtered signals.

<img src="assets/rom_by_profile.png" width="90%" alt="ROM, cycle variability and symmetry by patient profile"/>

The ROM-restricted profile (P2) shows **−25% knee ROM** vs. the reference profile. The asymmetric (P3) and mixed (P5) profiles have the lowest affected/healthy knee ratio (≈ 0.92).

### 3. Forecasting
- **Input:** the last 40 samples (2 s) × 4 joints, giving **160 lag features**, plus 6 therapist settings known at prediction time (speed, BWS, GF, ROM scales, hip offset).
- **Target:** the four joint angles 50 ms ahead, learned as a **delta** from the last observation.
- **Leakage fix:** the first version used zero-phase (`filtfilt`) inputs. These leak future information and made Ridge look unrealistically good (0.25°). The final pipeline uses **causally filtered inputs**, which gives honest errors.
- Hyper-parameters are chosen on the validation patients only. The test patients are reserved for the final evaluation.

### 4. Explainable AI
- **TreeSHAP** on LightGBM and **PermutationExplainer** on the MLP, aggregated by *source joint × lag window*.
- The most recent samples (t-1…t-5, 50–250 ms) dominate. For hip targets, the **same-side knee** contributes more than the hip itself. The contralateral joints add about 30%.
- LightGBM and MLP importance rankings agree (Spearman ρ ≈ 0.73–0.87).
- Waterfall plots explain individual patients and sessions. Seven expected control mechanisms (GF, speed, BWS…) are checked against the SHAP values and error patterns.

<img src="assets/shap_joint_lag_heatmap.png" width="100%" alt="SHAP share by source joint and lag window"/>

### 5. Therapist decision-support app
[`src/app.py`](src/app.py) is a **Streamlit** dashboard built on the same core module as the notebooks ([`src/lokomat_core.py`](src/lokomat_core.py)). It offers:
- Patient and session selection, with profile and affected side
- Raw vs. cleaned motion plots with spike and freeze markers
- Kinematic metrics compared with the profile average
- Prediction vs. ground truth vs. persistence, with per-session MAE
- SHAP explanations for the selected window
- A progress tracker across 10 sessions

### 6. Command-line pipeline
[`pipeline/`](pipeline/) holds plain Python scripts that run the whole workflow outside a notebook:

| Step | Script | What it does |
|---|---|---|
| 1 | `temiz_kaydet.py` | Cleans all raw sessions: 20 Hz grid, spike/freeze removal, ≤ 1.2 s interpolation, 6 Hz Butterworth. Writes `temiz_veri/data/<patient>/<session>.csv` |
| 2 | `kalite_raporu.py` | Compares clean vs. raw data per session and per profile, and flags sessions unfit for training |
| 3 | `proje.py` | Causal cleaning → lag features → persistence, Ridge and HistGB → MAE/RMSE, overall and per profile |
| 4 | `tahmin.py` | Trains the final HistGB model on train + validation patients, then writes `tahmin.csv` for an unseen test folder |

**Pipeline results** (validation patients):

| Model | MAE (°) | RMSE (°) |
|---|---|---|
| Persistence | 3.224 | 4.227 |
| Ridge | 0.802 | 1.331 |
| **HistGradientBoosting** | **0.361** | **0.707** |

---

## 🗂️ Repository Structure

```text
Lokomat-Gait-Analysis/
├── notebooks/
│   ├── 01_data_cleaning.ipynb            # grid alignment, defect detection, filtering
│   ├── 02_motion_analysis.ipynb          # cycles, ROM, symmetry, derivatives
│   ├── 03_joint_angle_baseline.ipynb     # first forecasting baseline (Ridge, HistGB)
│   └── 04_final_prediction_xai_app.ipynb # final pipeline: 6 models, SHAP, app
├── src/
│   ├── lokomat_core.py   # shared cleaning / windowing / metrics module
│   └── app.py            # Streamlit decision-support panel
├── pipeline/             # command-line workflow
│   ├── temiz_kaydet.py   # 1. clean & save sessions
│   ├── kalite_raporu.py  # 2. data-quality report
│   ├── proje.py          # 3. train & evaluate models
│   └── tahmin.py         # 4. final model & test predictions
├── assets/               # figures used in this README
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Get the data
Download **[RehabSynth v1.0 – Lokomat](https://www.kaggle.com/datasets/siyahkale/rehabsynth-v1-0-lokomat)** from Kaggle.

### 2. Run the notebooks
They run as-is on Kaggle: add the dataset as an input and run all cells. Locally:

```bash
git clone https://github.com/Banihzn/Lokomat-Gait-Analysis.git
cd Lokomat-Gait-Analysis
pip install -r requirements.txt
jupyter lab notebooks/
```

### 3. Run the command-line pipeline
Copy the dataset contents (`patients.csv`, `sessions.csv`, `data/`) into `pipeline/`, then:

```bash
cd pipeline
python temiz_kaydet.py                     # clean all sessions
python kalite_raporu.py                    # quality report  → sonuc/
python proje.py                            # train & evaluate → sonuc/sonuc_tablosu.csv
python tahmin.py egit                      # train final model → model.joblib
python tahmin.py tahmin --test <test_dir>  # predictions → tahmin.csv
```

### 4. Launch the app
Run `04_final_prediction_xai_app.ipynb` first. It saves `models/*.joblib`, `seans_olcutleri.csv` and `arka_plan.npy`. Copy those next to `src/app.py`, then:

```bash
cd src
LOKOMAT_ROOT=/path/to/lokomat_ogrenci_v1.0 streamlit run app.py
```

---

## 📚 References

- Kuo et al., 2021: machine-learning prediction of functional recovery after Lokomat training
- Patterson et al., 2010: gait symmetry measures
- Xiang et al.: systematic review of explainable AI (SHAP, LIME) in gait analysis

---

<div align="center">
<sub>Developed as part of a robotic rehabilitation course project series.</sub>
</div>
