# Hardware Compatibility & GNU Radio Flowgraph Audit Notes

This document records the technical findings from inspecting the six canonical GNU Radio Companion (`grc_version: 3.10.12.0`) flowgraphs recovered for this RF Signal Source Classification project. No experimental DSP parameters or carrier frequencies were silently altered in the published flowgraphs.

---

## 1. Critical Hardware Compatibility Finding: 2.4 GHz Center Frequency vs. RTL-SDR V3

All six recovered `*_Corrected.grc` flowgraphs specify:

```text
center_freq = 2400000000  (2.4 GHz)
```

- **ADALM-Pluto (Transmitter):** Tuning range is **325 MHz – 3.8 GHz** (expandable via software modification to ~70 MHz – 6 GHz). It **supports 2.4 GHz**.
- **Standard RTL-SDR Blog V3 (Receiver, R820T2/R860 tuner):** Native tuning range is **24 MHz – 1.766 GHz** (with direct sampling down to ~500 kHz). It **cannot natively tune to 2.4 GHz** without an external RF downconverter (e.g., an MMDS/S-band downconverter).

### Evidence Found in the Original Archive

- No documentation, flowgraph block, or hardware note in the recovered archive mentions an external downconverter, LNB, or RF mixer.
- One earlier draft flowgraph (`PlutoTransmitter.grc`, excluded from this publication copy as superseded) used **`915 MHz`**, which falls inside both the ADALM-Pluto and standard RTL-SDR V3 tuning ranges.
- Another early draft (`source_receiver.grc`, excluded due to syntax/configuration errors) specified **`1.5 GHz`**.
- The final submitted flowgraphs (`*_Corrected.grc`) were all set to **`2.4 GHz`**.

**Unresolved Limitation:** Because the original lab hardware setup is not documented beyond the GRC files and reports, it cannot be confirmed from the archive alone whether a downconverter was used, whether another receiver was substituted during capture, or whether the 2.4 GHz value was entered into the submitted GRC files after capture. **Before running live captures, configure both TX and RX to a single mutually supported, legally authorized frequency band (e.g., 433 MHz or 915 MHz depending on local regulations, or use a dual-Pluto / wide-range SDR receiver for 2.4 GHz).**

---

## 2. Verified Flowgraph Architectures

### Transmitters (ADALM-Pluto Sink, `fc32`, `samplerate = 1 MS/s`, `bandwidth = 1 MHz`)

| Flowgraph | Signal Chain | Key Parameters |
|---|---|---|
| `Audio_TX_Corrected.grc` | `wavfile_source` → `multiply_const` → `rational_resampler` → `float_to_char` → `constellation_modulator` → `interp_fir_filter` → `iio_pluto_sink` | WAV 48 kHz; gain 0.3; resample 1000/48; scale 127; 16-QAM (`sps=4`, `excess_bw=0.35`); RRC FIR (`interp=4`, 101 taps) |
| `Noise_TX_Corrected.grc` | `analog_noise_source_x` → `blocks_throttle2` → `iio_pluto_sink` | Complex Gaussian (`amp=0.5`, slider 0.1–1.0, `seed=0`); throttle `1 MS/s` |
| `Random_TX_Corrected.grc` | `analog_random_uniform_source_x` → `blocks_throttle2` → `unpacked_to_packed` → `constellation_modulator` → `interp_fir_filter` → `iio_pluto_sink` | Random bytes `[0, 256)`; throttle `125 kB/s`; `bits_per_chunk=4`; 16-QAM (`sps=4`, `excess_bw=0.35`); RRC FIR (`interp=4`, 101 taps) |

### Receivers (RTL-SDR Source, `fc32`, `sample_rate = 2.4 MS/s` → Resampled to `1.0 MS/s`)

| Flowgraph | Signal Chain | Key Parameters |
|---|---|---|
| `Audio_RX_Corrected.grc` | `rtlsdr_source` → `low_pass_filter` → `rational_resampler` → `blocks_file_sink` (+ QT GUI sinks) | `gain=30 dB`, `if_gain=20`, `bb_gain=20`, AGC off; LPF Hamming (`fc=500 kHz`, `tw=100 kHz`); resample `5/12` → `1.0 MS/s` |
| `Noise_RX_Corrected.grc` | Same RX chain + `complex_to_float` → `qtgui_histogram_sink` | Same LPF and `5/12` resampler → `1.0 MS/s` |
| `Random_RX_Corrected.grc` | Same RX chain (+ Constellation, Frequency, Waterfall sinks) | Same LPF and `5/12` resampler → `1.0 MS/s` |

---

## 3. DSP & Configuration Issues Identified in Recovered Flowgraphs

These issues were present in the original `*_Corrected.grc` files and are **documented rather than silently rewritten** so the recovered experimental artifacts remain faithful:

1. **Redundant RRC Pulse Shaping (`Audio_TX_Corrected`, `Random_TX_Corrected`):**  
   `digital.constellation_modulator` already performs internal Root-Raised-Cosine (RRC) pulse shaping (`samples_per_symbol=4`, `excess_bw=0.35`). Following it with an `interp_fir_filter_xxx` (`interp=4`) using another RRC filter applies RRC shaping twice and increases the sample rate by an extra 4×.
2. **TX Sample-Rate Mismatch into `iio_pluto_sink` (`1 MS/s`):**
   - `Audio_TX_Corrected.grc`: `48 kHz × (1000/48) = 1 MS/s` floats → `1 MS/s` bytes → 16-QAM (2 symbols/byte × 4 sps = `8 MS/s`) → RRC FIR (`×4`) = **`32 MS/s`**, feeding a PlutoSDR sink configured at **`1 MS/s`** (32× mismatch).
   - `Random_TX_Corrected.grc`: `125 kB/s` → `unpacked_to_packed(4)` (`62.5 kB/s`) → 16-QAM (2 symbols/byte × 4 sps = `500 kS/s`) → RRC FIR (`×4`) = **`2 MS/s`**, feeding a PlutoSDR sink configured at **`1 MS/s`** (2× mismatch).
3. **Byte Packing Truncation (`Random_TX_Corrected`):**  
   `analog_random_uniform_source_x` emits bytes in `[0, 256)`, but `unpacked_to_packed(bits_per_chunk=4)` only packs the lower 4 bits per input byte, discarding the upper nibble.
4. **Throttle + Hardware Sink Conflict (`Noise_TX_Corrected`, `Random_TX_Corrected`):**  
   `blocks_throttle2` is placed directly in series with `iio_pluto_sink`. In GNU Radio, combining software throttling with a hardware-clocked SDR sink introduces dual clock domains that can trigger underruns or overruns.
5. **Potentially Negative TX Attenuation (`Audio_TX_Corrected`, `Noise_TX_Corrected`, `Random_TX_Corrected`):**  
   `attenuation1` is parameterized as `10.0 - tx_gain`, while the GUI slider for `tx_gain` extends up to `+10 dB` (Audio TX) or `+20 dB` (Noise TX, Random TX). Values above `10 dB` produce negative attenuation (`-10 dB`), which exceeds ADALM-Pluto's valid attenuation range (`0` to `89.75 dB`).
6. **GUI Sink Axis Scaling (`*_RX_Corrected`):**  
   After the `5/12` rational resampler converts the stream from `2.4 MS/s` to `1.0 MS/s`, the downstream QT GUI Frequency, Waterfall, and Time sinks still pass `samp_rate = 2.4e6`, so plotted frequency/time axes are scaled by `2.4×`. (The saved `.dat` file itself contains the resampled `1.0 MS/s` stream.)
7. **Inconsistent Metadata vs. Slide Screenshots:**  
   Historical slide screenshots showed different ADALM-Pluto USB IIO URIs (`usb:<bus>.<dev>.<if>`) and output filenames (`noise_10.dat`, `random_20.dat`) compared to the final recovered `.grc` files (`noise_101.dat`, `random_210.dat`), reflecting manual edits across capture sessions. All machine-specific USB URIs have been replaced with `<PLUTO_IIO_URI>` in this publication copy.

---

## 4. Safety & Regulatory Note

Before enabling any SDR transmission:
- Use an RF attenuator and coaxial loopback or shielded enclosure whenever possible.
- Verify legal transmit permissions, frequency allocations, and maximum ERP for your jurisdiction.
- Never transmit over licensed cellular, aviation, public-safety, or broadcast bands.
