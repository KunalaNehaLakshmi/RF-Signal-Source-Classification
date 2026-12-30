# Dataset Documentation (`SDR_Source_Classification_Dataset.csv`)

> **Publication Status Notice:** `data/SDR_Source_Classification_Dataset.csv` is **kept local and temporarily excluded from Git staging** pending explicit redistribution approval from all contributors. The file itself contains no PII, private paths, or raw audio/RF recordings.

This directory documents the sole extracted tabular feature dataset recovered from the RF Signal Source Classification project archive. Raw `complex64` RF captures (`.dat`), ZIP archives, audio source files, and redundant capture copies are intentionally excluded from this public repository.

## 1. File Overview

| Property | Verified Value |
|---|---|
| Filename | `SDR_Source_Classification_Dataset.csv` |
| File size | 2,424,982 bytes (~2.31 MiB) |
| SHA-256 | `34e45a5db114f695a16c53fb7ec8fb0e998cb3976bf4bb75c83ec4d67e911384` (verified identical to archive duplicate) |
| Rows (samples / segments) | **760** |
| Total columns | **159** |
| Metadata & label columns | **3** (`filename`, `segment_id`, `label`) |
| Numerical feature columns | **156** (all prefixed `amplitude_*`) |
| Unique recordings (`filename`) | **19** (40 segments per recording) |
| Missing / NaN / Inf values | **0** |
| Duplicate full rows | **0** |
| Zero-variance columns | **1** (`amplitude_Zero crossing rate`, constant `0.0`) |
| Personal paths / PII | **None** |

## 2. Class Distribution & Recording Groups

Every recording contributes exactly **40 segments** (`segment_id` 1–40):

| Class (`label`) | Recordings | Recording Identifiers (`filename`) | Rows | Share |
|---|---:|---|---:|---:|
| `audio` | 6 | `audio_15.dat` – `audio_20.dat` | 240 | 31.6% |
| `noise` | 7 | `noise_1.dat`, `noise_15.dat` – `noise_20.dat` | 280 | 36.8% |
| `random` | 6 | `random_15.dat` – `random_20.dat` | 240 | 31.6% |
| **Total** | **19** | — | **760** | **100.0%** |

> **Important Note on Discrepancy with Historical Documentation:**  
> Earlier project slides and written summaries describe a **1,500-sample × 113-feature** (or **111-feature**) dataset containing raw time-series samples (`seq_0`–`seq_99`) alongside summary statistics and FFT features. **That 1,500 × 113 CSV is not present in the recovered archive.** The recovered `SDR_Source_Classification_Dataset.csv` (760 × 159) contains **156 amplitude-envelope features** generated in the style of the [TSFEL](https://github.com/fraunhoferportugal/tsfel) library (Time Series Feature Extraction Library).

## 3. Provenance & Feature Extraction Methodology

Cross-checking the filenames and amplitude distributions confirms that `SDR_Source_Classification_Dataset.csv` was extracted from the **19 `complex64` `.dat` recordings** in the archived 19-file capture subset (`dataset.zip`):

- Each `.dat` file stores interleaved 32-bit little-endian IEEE 754 float I/Q samples (`numpy.complex64`, 8 bytes per sample).
- All 156 features are prefixed `amplitude_`, indicating extraction from the instantaneous amplitude envelope $|I + jQ|$. This explains why `amplitude_Zero crossing rate` is identically `0.0` across all 760 segments (a non-negative envelope never crosses zero).
- Spectrogram frequency bin labels run from `0.0Hz` to `50.0Hz` (Nyquist frequency of `100 Hz`), which is consistent with TSFEL's default `fs=100` parameter rather than the physical RF/baseband sample rate of 1 MS/s. The original feature extraction script was not recovered, so the exact window length, hop size, and `fs` configuration cannot be confirmed directly from source code.

## 4. Schema & Feature Groups

### Metadata & Target Columns (3)

| Column | Type | Description |
|---|---|---|
| `filename` | string | Source recording identifier (e.g., `audio_16.dat`). **Use as the `groups` vector in `GroupKFold`; never pass as a model feature.** |
| `segment_id` | integer | Segment index within each recording (`1` to `40`). **Exclude from model features.** |
| `label` | string | Target class: `audio`, `noise`, or `random`. |

### Feature Column Groups (156)

| Feature Family | Count | Examples |
|---|---:|---|
| Statistical / Temporal / Other | 37 | `Mean`, `Standard deviation`, `Variance`, `Root mean square`, `Kurtosis`, `Skewness`, `Entropy`, `Absolute energy`, `Average power`, `Autocorrelation`, `Interquartile range`, `Max`, `Min`, `Zero crossing rate` (constant `0.0`) |
| Spectrogram mean coefficients (`0.0Hz`–`50.0Hz`) | 32 | `amplitude_Spectrogram mean coefficient_0.0Hz` … `50.0Hz` |
| Spectral descriptors | 12 | `Spectral centroid`, `Spectral entropy`, `Spectral kurtosis`, `Spectral roll-off`, `Spectral roll-on`, `Spectral skewness`, `Spectral slope`, `Spectral spread`, `Spectral variation` |
| MFCC (`0`–`11`) | 12 | `amplitude_MFCC_0` … `amplitude_MFCC_11` |
| LPCC (`0`–`11`) | 12 | `amplitude_LPCC_0` … `amplitude_LPCC_11` |
| ECDF (`0`–`9`), percentiles & counts | 14 | `amplitude_ECDF_0` … `9`, `ECDF Percentile_0/1`, `ECDF Percentile Count_0/1` |
| Wavelet features (abs mean, energy, std, variance, entropy) | 37 | 9 scales each (`2.78Hz`–`25.0Hz`) + `Wavelet entropy` |
| **Total** | **156** | — |

### Key Feature Means by Class (Summary Snapshot)

| Class | `amplitude_Mean` | `amplitude_Standard deviation` | `amplitude_Average power` | `amplitude_Kurtosis` | `amplitude_Skewness` | `amplitude_Entropy` |
|---|---:|---:|---:|---:|---:|---:|
| `audio` | 0.01399 | 0.00105 | 0.02025 | 139.677 | 1.698 | 0.755 |
| `noise` | 0.01370 | 0.00105 | 0.01909 | 70.863 | 1.175 | 0.752 |
| `random` | 0.01374 | 0.00139 | 0.01931 | 9.176 | 1.147 | 0.897 |

## 5. Evaluation Hygiene & Data Leakage Warning

Because all 40 segments from a given `.dat` file share recording-level hardware gain, DC offset, and ambient channel conditions, **random train/test or `StratifiedKFold` splits severely leak recording identity into validation folds**.

- **Mandatory split strategy:** Use `sklearn.model_selection.GroupKFold` (or `StratifiedGroupKFold`) grouped by `filename`.
- **Mandatory preprocessing scoping:** Fit `StandardScaler`, feature-variance filtering (to drop `amplitude_Zero crossing rate`), and `PCA` strictly **inside each training fold** using a `scikit-learn` `Pipeline`.
- **Do not use `filename` or `segment_id` as input features.**

## 6. Quick Verification Snippet

```python
import pandas as pd

df = pd.read_csv("data/SDR_Source_Classification_Dataset.csv")
print("Shape:", df.shape)
print("Classes:\n", df["label"].value_counts())
print("Unique recordings:", df["filename"].nunique())
print("Missing values:", int(df.isna().sum().sum()))
```

## 7. Excluded Raw Captures

The original project workspace holds raw `complex64` `.dat` recordings across several directories (not redistributed here due to large file sizes—over 20 GB total—and storage/redistribution hygiene):

- 59-file full capture set (`Audio`: 20, `noise`: 19 [missing index 9], `random`: 20)
- 19-file archived capture subset corresponding to this CSV
- Duplicate 30-file early capture sets (smaller files)

To reproduce feature extraction from scratch, collect new complex I/Q recordings via the GNU Radio flowgraphs (after addressing the hardware configuration notes in [HARDWARE_AND_FLOWGRAPH_NOTES.md](../docs/HARDWARE_AND_FLOWGRAPH_NOTES.md)), take the amplitude envelope `np.abs(iq)`, segment each recording into equal-length windows, and apply TSFEL feature extraction with recording-level filenames preserved.
