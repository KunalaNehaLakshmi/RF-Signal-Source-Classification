# RF Signal Source Classification using GNU Radio

RF Signal Source Classification using GNU Radio is an end-to-end software-defined radio (SDR) and machine learning pipeline designed to generate, capture, featurize, and classify real-world RF signal sources — **Audio** (16-QAM modulated WAV), **Random Digital Data** (16-QAM modulated uniform bytes), and **Gaussian Noise** — from complex I/Q baseband recordings.

This repository combines:
1. **Recovered archival project artifacts:** six canonical GNU Radio 3.10.12 flowgraphs (TX/RX pairs for all three classes), their sanitized auto-generated Python scripts, the extracted `760 × 159` tabular feature dataset, and technical hardware/DSP audit notes.
2. **A new reproducibility extension** ([`src/evaluate_models.py`](src/evaluate_models.py) + [`tests/test_pipeline.py`](tests/test_pipeline.py)): a clean, leak-free `scikit-learn` `Pipeline` benchmark and validation test suite built strictly on the recovered `760 × 159` CSV.

> **Archival & Provenance Notice:** Original ML training scripts, Jupyter notebooks, model checkpoints, and the earlier `1,500 × 113` dataset referenced in project slides were **not recovered** from the archive. The code under `src/` and outputs under `results/` are a **new reproducibility extension**, **not** recovered historical source code, and do **not** claim to reproduce the unrecovered historical `67%` Random Forest presentation metric. See [docs/HISTORICAL_RESULTS.md](docs/HISTORICAL_RESULTS.md) for the full provenance breakdown.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Key Engineering Contributions](#key-engineering-contributions)
- [System Architecture](#system-architecture)
- [End-to-End Pipeline](#end-to-end-pipeline)
- [Hardware & Software Stack](#hardware--software-stack)
- [GNU Radio Flowgraph Overview](#gnu-radio-flowgraph-overview)
- [Digital Signal Processing Methodology](#digital-signal-processing-methodology)
- [Dataset & Feature Engineering](#dataset--feature-engineering)
- [Preprocessing & Evaluation Methodology](#preprocessing--evaluation-methodology)
- [Reproducibility Extension Results (Recovered 760 × 156 CSV)](#reproducibility-extension-results-recovered-760--156-csv)
- [Historical Reported Results (Unreproduced Reference)](#historical-reported-results-unreproduced-reference)
- [Repository Structure](#repository-structure)
- [Installation & Usage](#installation--usage)
- [Reproducibility](#reproducibility)
- [Technical Limitations](#technical-limitations)
- [Future Improvements](#future-improvements)
- [Contributors](#contributors)
- [References](#references)
- [License](#license)

---

## Problem Statement

Dense wireless environments contain heterogeneous signal sources ranging from modulated payloads to stochastic interference and thermal noise. Manually inspecting raw complex I/Q streams is slow and brittle under real hardware impairments (frequency offset, DC offset, gain drift, and multipath). This project investigates how low-cost SDR hardware paired with statistical, spectral, and time-frequency feature engineering and classical ML classifiers can automate 3-class RF source identification while enforcing **recording-level validation** to prevent data leakage.

---

## Key Engineering Contributions

- **Dual-SDR Signal Acquisition Architecture:** Designed six dedicated GNU Radio 3.10.12 TX/RX flowgraphs covering 16-QAM Audio, 16-QAM Random Digital Data, and Gaussian Noise transmission (ADALM-Pluto) and filtered/resampled `complex64` I/Q capture (RTL-SDR).
- **Extracted Amplitude-Envelope Feature Dataset:** Curated a clean tabular feature CSV (`760` segments × `156` TSFEL-style amplitude features across `19` unique recordings, zero NaNs/duplicates, no raw I/Q redistribution required).
- **Leak-Free Reproducibility Extension:** Implemented a deterministic `scikit-learn` evaluation pipeline (`src/evaluate_models.py`) comparing **Random Forest**, **XGBoost**, **SVM** (Linear, RBF C=1, RBF C=100, Poly), and **MLP** with strictly in-fold `VarianceThreshold(0.0)`, `StandardScaler`, and optional `PCA(0.95)`, evaluated under both **`GroupKFold`** and **`StratifiedGroupKFold`** alongside a **`StratifiedKFold` leakage check** (`84.1%–99.9%` vs. `42.0%–70.5%`).
- **Automated Validation Tests:** Added 10 `unittest` checks covering dataset schema, feature/metadata separation, group disjointness, in-fold constant-feature removal, determinism, and saved output artifacts.
- **Post-Hoc DSP & Hardware Audit:** Documented real engineering findings from the recovered flowgraphs, including the 2.4 GHz vs. RTL-SDR V3 tuning-range mismatch, redundant RRC filtering, TX sample-rate mismatches, throttle/hardware sink conflicts, and TX attenuation bounds.
- **Publication Hygiene & Portability:** Replaced hardcoded Windows paths and machine-specific USB URIs with environment-variable placeholders while preserving original DSP parameters unchanged.

---

## System Architecture

```mermaid
flowchart LR
    subgraph TX["TX Subsystem (ADALM-Pluto)"]
        A["Audio WAV (48 kHz)"] --> M1["16-QAM + RRC Shaping"]
        R["Uniform Random Bytes"] --> M2["16-QAM + RRC Shaping"]
        N["Complex Gaussian Noise"] --> T["Throttle (1 MS/s)"]
        M1 --> P["PlutoSDR Sink (fc32, 1 MS/s)"]
        M2 --> P
        T --> P
    end

    subgraph CH["Wireless Channel"]
        P -.->|"RF Propagation\n(configured: 2.4 GHz*)"| S
    end

    subgraph RX["RX Subsystem (RTL-SDR)"]
        S["RTL-SDR Source (2.4 MS/s)"] --> LPF["FIR Low-Pass Filter\n(Hamming, fc=500 kHz)"]
        LPF --> RS["Rational Resampler\n(5 / 12 → 1.0 MS/s)"]
        RS --> FS["Complex64 File Sink (.dat)"]
    end

    subgraph ML["Reproducibility Extension (src/evaluate_models.py)"]
        FS --> FE["Amplitude Envelope |I+jQ|\n& TSFEL Feature Extraction*"]
        FE --> CSV["SDR_Source_Classification_Dataset.csv\n(760 × 159)"]
        CSV --> CV["GroupKFold / StratifiedGroupKFold\n(grouped by filename)"]
        CV --> PIPE["In-Fold Pipeline:\nVarianceThreshold → StandardScaler → [PCA 95%]"]
        PIPE --> CLF["RF / XGBoost / SVM / MLP"]
    end
```

*\*Note: See [Technical Limitations](#technical-limitations) and [docs/HARDWARE_AND_FLOWGRAPH_NOTES.md](docs/HARDWARE_AND_FLOWGRAPH_NOTES.md) regarding the 2.4 GHz configuration vs. standard RTL-SDR V3 tuning limits and the unrecovered feature-extraction script.*

---

## End-to-End Pipeline

1. **Signal Generation & Modulation (GNU Radio):**
   - *Audio:* 48 kHz WAV input scaled (`0.3`), resampled (`1000/48`), converted to bytes (`float_to_char`, scale `127`), and 16-QAM modulated.
   - *Random:* Uniform random bytes packed (`bits_per_chunk=4`) and 16-QAM modulated.
   - *Noise:* Direct complex Gaussian noise generation (`amp=0.5`, adjustable `0.1–1.0`).
2. **RF Transmission (ADALM-Pluto):** `iio_pluto_sink` configured at `1 MS/s` baseband rate, `1 MHz` RF bandwidth, and `2.4 GHz` LO frequency.
3. **RF Reception & Baseband Conditioning (RTL-SDR):** `rtlsdr_source` at `2.4 MS/s` → Hamming FIR low-pass filter (`500 kHz` cutoff, `100 kHz` transition width) → rational resampler (`5/12`) → `1.0 MS/s` `complex64` `.dat` recordings.
4. **Segmentation & Feature Extraction (Archived Output):** Instantaneous amplitude envelope (`|I + jQ|`) segmented into 40 windows per recording (`19` recordings → `760` rows) and summarized into `156` statistical, spectral, cepstral, spectrogram, ECDF, and wavelet features.
5. **Reproducible Evaluation (`src/evaluate_models.py`):** Recording-level `GroupKFold` and `StratifiedGroupKFold` splits grouped by `filename`, strictly in-fold preprocessing (`VarianceThreshold`, `StandardScaler`, optional `PCA(0.95)`), fixed seed `42`, plus a separate random `StratifiedKFold` leakage audit.

---

## Hardware & Software Stack

- **Transmitter SDR:** Analog Devices ADALM-Pluto (`gr-iio`, `325 MHz – 3.8 GHz` native range)
- **Receiver SDR:** RTL-SDR V3 (`gr-osmosdr`, `~24 MHz – 1.766 GHz` native range — see compatibility note)
- **SDR / DSP Framework:** GNU Radio Companion `3.10.12.0` (Python / PyQt5 flowgraphs)
- **ML & Evaluation Stack:** Python `3.14.3`, NumPy `2.5.1`, Pandas `3.0.5`, SciPy `1.18.0`, scikit-learn `1.9.0`, XGBoost `3.4.0`, Matplotlib `3.11.1`, PyYAML `6.0.3`
- **Testing:** Python standard-library `unittest`

---

## GNU Radio Flowgraph Overview

All six canonical flowgraphs live in [`gnuradio/flowgraphs/`](gnuradio/flowgraphs/), with their auto-generated Python scripts separated under [`gnuradio/generated/`](gnuradio/generated/):

| Flowgraph | Direction | Modulation / Source | Baseband Rate | Key Blocks |
|---|---|---|---|---|
| `Audio_TX_Corrected.grc` | TX | WAV → 16-QAM | `1 MS/s` (sink)* | `wavfile_source`, `rational_resampler(1000/48)`, `constellation_modulator`, `interp_fir_filter(RRC)`, `iio_pluto_sink` |
| `Audio_RX_Corrected.grc` | RX | RTL-SDR Capture | `2.4 → 1.0 MS/s` | `rtlsdr_source`, `low_pass_filter(500 kHz)`, `rational_resampler(5/12)`, `blocks_file_sink` |
| `Noise_TX_Corrected.grc` | TX | Complex Gaussian | `1 MS/s` | `analog_noise_source_x`, `blocks_throttle2`, `iio_pluto_sink`, histogram/spectrum sinks |
| `Noise_RX_Corrected.grc` | RX | RTL-SDR Capture | `2.4 → 1.0 MS/s` | `rtlsdr_source`, `low_pass_filter(500 kHz)`, `rational_resampler(5/12)`, `complex_to_float`, `blocks_file_sink` |
| `Random_TX_Corrected.grc` | TX | Random Bytes → 16-QAM | `1 MS/s` (sink)* | `analog_random_uniform_source_x`, `blocks_throttle2`, `unpacked_to_packed(4)`, `constellation_modulator`, `interp_fir_filter(RRC)`, `iio_pluto_sink` |
| `Random_RX_Corrected.grc` | RX | RTL-SDR Capture | `2.4 → 1.0 MS/s` | `rtlsdr_source`, `low_pass_filter(500 kHz)`, `rational_resampler(5/12)`, `blocks_file_sink` |

*\*Actual effective stream rates upstream of the PlutoSDR sink differ due to redundant RRC interpolation; see [docs/HARDWARE_AND_FLOWGRAPH_NOTES.md](docs/HARDWARE_AND_FLOWGRAPH_NOTES.md#3-dsp--configuration-issues-identified-in-recovered-flowgraphs).*

---

## Digital Signal Processing Methodology

- **16-QAM Modulation:** Maps 4-bit symbols onto a 16-point QAM constellation (`differential=False`, `samples_per_symbol=4`, `excess_bw=0.35`).
- **Pulse Shaping:** Root-Raised-Cosine (RRC) filtering with roll-off factor `0.35` and `101` taps (`firdes.root_raised_cosine`). Note that `digital.constellation_modulator` already includes internal RRC shaping.
- **Anti-Aliasing Low-Pass Filtering (RX):** Complex FIR low-pass filter (`WIN_HAMMING`, cutoff `500 kHz`, transition width `100 kHz`) applied prior to resampling to suppress out-of-band energy.
- **Rational Resampling (RX):** Interpolation by `5` and decimation by `12`, reducing RTL-SDR capture rate from `2.4 MS/s` to `1.0 MS/s` complex64 baseband before saving to `.dat`.

---

## Dataset & Feature Engineering

The recovered extracted dataset [`data/SDR_Source_Classification_Dataset.csv`](data/SDR_Source_Classification_Dataset.csv) contains:

- **Dimensions:** `760` rows × `159` columns (`3` metadata/label columns + `156` numerical `amplitude_*` features)
- **Recordings:** `19` unique `.dat` recordings × `40` segments each
- **Classes:** `audio` (240 rows, 6 files), `noise` (280 rows, 7 files), `random` (240 rows, 6 files)
- **Data Quality:** `0` missing/NaN/Inf values, `0` duplicate rows, `1` zero-variance column (`amplitude_Zero crossing rate = 0.0`, dropped inside CV folds)
- **Feature Families:** Statistical & temporal descriptors (37), spectrogram mean coefficients (32), spectral statistics (12), MFCCs (12), LPCCs (12), ECDF features (14), and wavelet statistics across 9 scales (37)

Raw `complex64` `.dat` captures (>20 GB total in the private archive) are intentionally excluded. Full provenance, column families, and discrepancy notes against the earlier `1,500 × 113` slide summary are documented in [`data/README.md`](data/README.md).

---

## Preprocessing & Evaluation Methodology

Implemented in [`src/evaluate_models.py`](src/evaluate_models.py) with `RANDOM_SEED = 42`:

1. **Strict Feature Selection:** Only the `156` numerical `amplitude_*` columns are passed to models; `filename`, `segment_id`, and `label` are explicitly excluded and asserted absent.
2. **Recording-Level Splitting:** Evaluated with both `GroupKFold(n_splits=5)` and `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `filename` (zero recording overlap between train and test verified on every fold). Every fold of `StratifiedGroupKFold` contains all 3 classes.
3. **In-Fold Preprocessing (`sklearn.pipeline.Pipeline`):** `VarianceThreshold(0.0)` (removes `amplitude_Zero crossing rate`) → `StandardScaler()` → optional `PCA(n_components=0.95, random_state=42)` (compresses 155 active features to 14–15 components for SVM and MLP models) → Classifier.
4. **Leakage Control Comparison:** A separate naive random `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` run quantifies how severely segment-level splitting inflates accuracy when consecutive segments from the same `.dat` recording cross fold boundaries.

---

## Reproducibility Extension Results (Recovered 760 × 156 CSV)

> **New Reproducibility Extension** — generated by `python -B -m src.evaluate_models` on the recovered `760 × 159` CSV. Full per-fold metrics, class distributions, and confusion matrices are stored in [`results/evaluation_summary.md`](results/evaluation_summary.md) and [`results/evaluation_summary.json`](results/evaluation_summary.json).

| Model | `GroupKFold` (5-fold) Mean Acc | `GroupKFold` Mean Macro F1 | `StratifiedGroupKFold` (5-fold) Mean Acc | `StratifiedGroupKFold` Mean Macro F1 | Random `StratifiedKFold` Acc *(LEAKAGE CHECK)* |
|---|---:|---:|---:|---:|---:|
| Random Forest | **60.92% ± 16.30%** | **0.6091 ± 0.1677** | 59.75% ± 25.24% | 0.5158 ± 0.2817 | 99.87% ± 0.26% |
| XGBoost | 45.83% ± 22.84% | 0.4354 ± 0.1841 | **70.54% ± 12.31%** | **0.6832 ± 0.1415** | 99.74% ± 0.32% |
| SVM (Linear, PCA 95%) | 47.12% ± 26.91% | 0.4316 ± 0.2583 | 47.21% ± 11.46% | 0.4288 ± 0.0844 | 84.08% ± 3.68% |
| SVM (RBF C=1, PCA 95%) | 46.08% ± 21.06% | 0.4397 ± 0.2182 | 42.96% ± 17.55% | 0.3775 ± 0.1446 | 99.08% ± 0.67% |
| MLP (PCA 95%) | 46.00% ± 26.31% | 0.4272 ± 0.2506 | 44.33% ± 13.64% | 0.4105 ± 0.1071 | 99.74% ± 0.32% |
| SVM (RBF C=100, PCA 95%) | 44.17% ± 25.35% | 0.4067 ± 0.2404 | 42.12% ± 16.84% | 0.3988 ± 0.1435 | 99.87% ± 0.26% |
| SVM (Poly, PCA 95%) | 42.00% ± 20.27% | 0.3793 ± 0.1879 | 43.92% ± 14.04% | 0.3502 ± 0.1288 | 88.95% ± 1.69% |

**Key Takeaways:**
- **Leakage impact:** Random `StratifiedKFold` inflates scores to **84.08% – 99.87%** because segments from the same recording share hardware gain, DC offset, and channel artifacts across train and test folds.
- **Small-group variance:** With only **19 recordings** (`6–7` per class), changing which 1–2 recordings land in each fold swings XGBoost from **45.83%** (`GroupKFold`) to **70.54%** (`StratifiedGroupKFold`). Neither number should be treated as a stable production benchmark until more independent recordings are collected.
- **Error pattern:** Under `StratifiedGroupKFold`, `audio` is recognized well by tree models (XGBoost: `239/240` true `audio` segments correct), while `noise` and `random` remain heavily confused (XGBoost: `128` `noise` predicted as `random`, `91` `random` predicted as `noise`).

![Model comparison across GroupKFold, StratifiedGroupKFold, and random StratifiedKFold leakage check](results/model_comparison.png)

![Out-of-fold confusion matrices under 5-fold StratifiedGroupKFold](results/confusion_matrices.png)

---

## Historical Reported Results (Unreproduced Reference)

The table below preserves the **historical accuracies reported in the original project presentation** (evaluated on the **unrecovered `1,500 × 113` dataset**). Because the original training scripts, model checkpoints, and `1,500 × 113` CSV were not recovered, these values are **separate from and NOT reproduced by** the new extension above:

| Model | Configuration Notes | Historical Reported Accuracy | Status |
|---|---|---:|---|
| Random Forest | Tabular features | **67%** | Historical (unreproduced) |
| SVM (Polynomial) | PCA dimensionality reduction | **61.6%** | Historical (unreproduced) |
| SVM (RBF) | `C=100`, PCA | **56.7%** | Historical (unreproduced) |
| SVM (RBF) | `C=1, gamma=auto`, PCA | **56.3%** | Historical (unreproduced) |
| MLP Neural Network | Dense layers, normalized features | **55%** | Historical (unreproduced) |
| Linear SVM | PCA | **53.6%** | Historical (unreproduced) |
| XGBoost | Gradient boosting | **50%** | Historical (unreproduced) |

---

## Repository Structure

```text
RF-Signal-Source-Classification/
├── .gitignore
├── README.md
├── requirements.txt
├── config/
│   └── sdr_config.example.yaml          # Placeholder SDR URIs, frequencies, and paths
├── data/
│   ├── README.md                        # Dataset schema, provenance & leakage warning
│   └── SDR_Source_Classification_Dataset.csv   # Extracted features (760 × 159, ~2.31 MiB)
├── docs/
│   ├── HARDWARE_AND_FLOWGRAPH_NOTES.md  # 2.4 GHz compatibility & DSP audit findings
│   └── HISTORICAL_RESULTS.md            # Historical metrics vs. reproducibility extension
├── gnuradio/
│   ├── flowgraphs/                      # Canonical GNU Radio 3.10.12 .grc files
│   │   ├── Audio_TX_Corrected.grc
│   │   ├── Audio_RX_Corrected.grc
│   │   ├── Noise_TX_Corrected.grc
│   │   ├── Noise_RX_Corrected.grc
│   │   ├── Random_TX_Corrected.grc
│   │   └── Random_RX_Corrected.grc
│   └── generated/                       # Sanitized GRC-generated PyQt5 Python scripts
│       ├── README.md
│       ├── Audio_TX_Corrected.py
│       ├── Audio_RX_Corrected.py
│       ├── Noise_TX_Corrected.py
│       ├── Noise_RX_Corrected.py
│       ├── Random_TX_Corrected.py
│       └── Random_RX_Corrected.py
├── results/                             # Outputs from the new reproducibility extension
│   ├── evaluation_summary.json
│   ├── evaluation_summary.md
│   ├── model_comparison.png
│   └── confusion_matrices.png
├── src/                                 # New reproducibility extension (not original code)
│   ├── __init__.py
│   └── evaluate_models.py
└── tests/
    └── test_pipeline.py                 # 10 unittest validation & integrity checks
```

---

## Installation & Usage

### 1. Run the Reproducible ML Evaluation & Tests (No SDR Hardware Required)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt

# Run the evaluation pipeline (regenerates results/*.json, *.md, *.png)
python -B -m src.evaluate_models --data data/SDR_Source_Classification_Dataset.csv --out results --seed 42

# Run the dataset & pipeline validation tests (10 checks)
python -B -m unittest discover -s tests -v
```

### 2. Opening or Running the GNU Radio Flowgraphs

GNU Radio (`3.10.x`), PyQt5, `gr-iio`, and `gr-osmosdr` are system-level packages (recommended via Radioconda or `conda-forge` on Windows/Linux).

> **Before running any flowgraph:** Read [docs/HARDWARE_AND_FLOWGRAPH_NOTES.md](docs/HARDWARE_AND_FLOWGRAPH_NOTES.md), confirm legal RF transmit settings/attenuation, and configure a center frequency supported by both your TX and RX hardware.

Open any `.grc` file in GNU Radio Companion:

```bash
gnuradio-companion gnuradio/flowgraphs/Audio_RX_Corrected.grc
```

Or run a sanitized generated script after setting the required environment variables (see [`config/sdr_config.example.yaml`](config/sdr_config.example.yaml)):

```powershell
# Example for Windows PowerShell (do not run TX without attenuation & authorization)
$env:RFSENSE_PLUTO_URI = "ip:192.168.2.1"
$env:RFSENSE_AUDIO_INPUT = "C:\path\to\sample_audio.wav"
python gnuradio/generated/Audio_TX_Corrected.py
```

---

## Reproducibility

| Component | Reproducible Today? | Notes |
|---|---|---|
| Dataset schema & integrity validation | **Yes** | Verified by `tests/test_pipeline.py` (10/10 passing) |
| New `src/evaluate_models.py` benchmark | **Yes** | Deterministic (`seed=42`); outputs committed under `results/` |
| Exact historical ML metrics (67% RF, etc.) | **No** | Original training scripts, checkpoints, and `1,500 × 113` CSV were not recovered |
| Live RF capture from `.grc` flowgraphs | **Requires hardware & config fixes** | Requires resolving 2.4 GHz RTL-SDR tuning limit and local paths/URIs |

---

## Technical Limitations

1. **Missing Original ML Source Code:** Training scripts, notebooks, feature extraction code, and model artifacts were not recovered from the original project workspace.
2. **Dataset Version Mismatch:** Only the `760 × 159` TSFEL-style CSV was recovered; the `1,500 × 113` dataset described in historical slides is unavailable.
3. **2.4 GHz vs. RTL-SDR V3 Tuning Range:** Recovered `*_Corrected.grc` files specify `2.4 GHz`, beyond a standard RTL-SDR V3's native `~1.766 GHz` upper limit, with no downconverter documented in the archive.
4. **DSP Flowgraph Defects:** Redundant RRC pulse shaping, TX sample-rate mismatches (32× Audio TX, 2× Random TX), throttle + hardware sink coupling, negative attenuation range when `tx_gain > 10 dB`, and unscaled RX QT GUI sink axes (`2.4 MHz` instead of `1.0 MHz`).
5. **Small Recording Count:** Only `19` unique recordings (`6–7` per class) exist in the recovered CSV, causing large fold-to-fold variance under recording-level CV.
6. **Zero-Variance Envelope Feature:** `amplitude_Zero crossing rate` is constantly `0.0` because it was computed on the non-negative envelope `|I + jQ|`. It is dropped strictly inside each CV fold via `VarianceThreshold(0.0)`.
7. **Unconfirmed TSFEL Sampling Rate:** Spectrogram frequency column names span `0–50 Hz`, consistent with TSFEL's default `fs=100` rather than the `1 MS/s` baseband rate.

---

## Future Improvements

- Fix the GNU Radio TX/RX flowgraphs: remove redundant RRC filters, align effective symbol/sample rates, remove `blocks_throttle2` from hardware-sink graphs, clamp PlutoSDR attenuation to `[0, 89.75] dB`, and set mutually supported carrier frequencies (e.g., `915 MHz` or dual-Pluto for `2.4 GHz`).
- Expand the dataset with substantially more independent recordings across rooms, distances, SNR regimes, gain settings, and modulation types (BPSK, QPSK, AM/FM, OFDM).
- Add a clean TSFEL / complex-I/Q feature-extraction module extracting phase and frequency-domain descriptors directly from `I + jQ` rather than only the amplitude envelope `|I + jQ|`.
- Benchmark repeated `StratifiedGroupKFold` and leave-one-recording-out CV alongside end-to-end complex I/Q deep learning architectures (1D CNN / ResNet / spectral CNN).

---

## Contributors

- **Kunala Neha Lakshmi** — [@KunalaNehaLakshmi](https://github.com/KunalaNehaLakshmi)
- **Mutyala Aditya Ram** — [@MutyalaAdityaRam](https://github.com/MutyalaAdityaRam)
- **Suraparaju Varshini** — GitHub username to be confirmed

---

## References

1. GNU Radio Project, *GNU Radio Documentation (v3.10)* — https://wiki.gnuradio.org/
2. Analog Devices, *ADALM-Pluto Active Learning Module Reference* — https://wiki.analog.com/university/tools/pluto
3. RTL-SDR Blog, *RTL-SDR V3 Specifications and R820T2/R860 Tuner Range* — https://www.rtl-sdr.com/
4. Barandas, M. et al. (2020), *TSFEL: Time Series Feature Extraction Library*, SoftwareX — https://github.com/fraunhoferportugal/tsfel
5. O'Shea, T. J., & Clancy, T. C. (2016), *Convolutional Radio Modulation Recognition Networks*, EANN / IEEE MILCOM.
6. Breiman, L. (2001), *Random Forests*, Machine Learning, 45(1), 5–32.
7. Chen, T., & Guestrin, C. (2016), *XGBoost: A Scalable Tree Boosting System*, KDD.
8. Robinson, M. C., & Popovic, B. (2018), *Minimum Error Design for Transceiver Models Using Software-Defined Radio and GNU Radio*.

---

## License

License selection is **pending team confirmation**. No open-source license has been assigned yet; all rights remain reserved by the contributors until a license is formally added.
