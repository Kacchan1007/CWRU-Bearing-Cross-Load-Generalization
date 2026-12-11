# Cross-Load Generalization in CWRU Bearing Fault Classification: Time- and Frequency-Domain Representation Comparison, Error Diagnosis, and Fusion Analysis

**ZHANG ZU-HAO (張祖豪)** · Department of Mechanical Engineering, National Central University

Introduction to Artificial Intelligence · Individual research project · December 2026

**English** · [繁體中文](README.zh-TW.md)

[Data](#dataset) · [Methods](#methodology) · [Controls](#controlled-experiments) · [Results](#key-results) · [Reproduction](#reproducibility) · [License](#references-and-license)

Rolling-element bearing faults can produce local impacts in acceleration signals. Changes in operating load and speed can change those signatures, so accuracy under a fixed operating condition tells only part of the story. This project tests ten-class fault classification when the entire test load is held out. It follows aggregate scores with classwise error diagnosis, fusion comparisons, and model controls.

## Research Highlights

- **18,400 vibration windows** across four loads and ten classes.
- **100 formal training runs** across five new architectures. **A_RF reached 96.03%** equal-load outer Macro-F1 on Balanced Nonoverlap, the highest among these five.
- **B102_FF uses 62.65% fewer theoretical Conv/Dense MACs per window** than A_RF. See the results below for the change in outer performance.

[Traditional Chinese report (43 pages)](docs/reports/CWRU_Final_Research_Report_ZH.pdf) · [English report (44 pages)](docs/reports/CWRU_Final_Research_Report_EN.pdf) · [Searchable Chinese slides (85 slides)](docs/slides/CWRU_Final_Presentation_ZH.pdf)

The reports and slides document the same study and retain the source citations. The slide PDF supports text search and chapter navigation.

> **Reading recommendation:** For the best reading experience, download the PDF files and open them in a dedicated PDF viewer to access interactive navigation, bookmarks, and full-text search. GitHub's built-in preview may not support all interactive features.

[Formal aggregate tables](results/README.md) · [Study protocol](protocol/README.md)

## Research Questions

1. **RQ1 — Cross-load representation.** How do time- and frequency-domain inputs perform on a held-out load, and how does test-window selection affect the comparison?
2. **RQ2 — Error diagnosis.** Which classes and windows are misclassified repeatedly, and what do paired errors, signal statistics, and internal representations reveal?
3. **RQ3 — Architecture and fusion.** What changes under a fixed topology, a matched parameter budget, or a fixed fusion rule? Do extra branches or weight searches improve outer-load performance?

## Dataset

The study uses CWRU drive-end acceleration from **40 recordings** across four loads (0–3 hp). The ten labels cover normal operation and three defect diameters (0.007, 0.014 and 0.021 in) for each of the ball, inner race and outer race. Each load contributes 460 windows per class, for **18,400 windows** of **1,024 samples**, with a candidate stride of 128 samples. The documented nominal sampling rate is **48 kHz**.

| Evaluation subset | Windows across all loads | Selection rule |
| --- | ---: | --- |
| Original | 18,400 | All retained windows |
| Nonoverlap | 15,702 | Disjoint raw-sample intervals within each recording |
| Balanced Nonoverlap | 2,480 | 62 windows per class and load, 620 per load |

Get the MAT files directly from CWRU. The [data guide](data/README.md) explains the source URLs, SHA-256 checks and exact target paths in the [40-recording manifest](data/official_sources.csv). [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file)

The recordings come from the official CWRU Bearing Data Center. The project plots and analyzes selected waveform windows, spectra and PCA results. The repository shares research documents and aggregate results. Obtain the recordings from the original provider. Full raw and derived datasets are excluded.

## Methodology

- **Inputs.** Raw uses per-window standardization. FFT uses rFFT to obtain the one-sided spectrum, takes magnitudes, casts to float32, then applies log1p and per-window standardization. FFT-DC subtracts the time-domain window mean before the same spectral steps. Both retain the zero-frequency bin. The time-domain and spectral CNN inputs contain 1,024 samples and 513 bins.
- **Outer LOLO and blocked split.** Hold out one complete load for testing. Split the three training loads chronologically within each recording into training and validation regions separated by a gap. Audit direct sample overlap across the split.
- **CNN and fusion.** 1D CNN branches learn local features, then pool them over positions. Feature concatenation joins pooled branch features before a common classifier. Probability fusion averages or weights class probabilities from separately trained models.

![Workflow from drive-end recordings through blocked LOLO, model comparison and controlled experiments](figures/research-workflow-en.svg)

### Research Workflow

Early exploration compared SVM, random forest and CNN baselines. The formal pipeline then compared Raw, FFT and fused representations with five seeds under LOLO. Paired confusion changes and cross-seed error persistence led to signal-feature analysis, frozen model feature-space analysis and branch intervention. The fusion study compared fixed averaging, validation-selected weights, Nested LOLO and a matched validation-source comparison. The final controls isolate specific changes in input representation, branch design or model pairing within the declared comparison.

## Controlled Experiments

| Control | What was kept fixed | What was compared |
| --- | --- | --- |
| **A — Input representation** | Dual-branch topology, independent branch weights and 221,370 trainable parameters | Raw + Raw, FFT-DC + FFT-DC and Raw + FFT-DC. Input lengths and MACs still differ. |
| **B — FFT-DC branches** | LOLO protocol and parameter budgets matched within 1% in each pair | B102_FF against the historical FFT-only DC single branch, and A_FF against the wide single-branch B220_F. Heads and compute still differ. |
| **C — Probability fusion** | Two previously trained models of 102,346 parameters each, probability weights 0.5/0.5 and partner seed rotation 1 → 7 → 21 → 42 → 123 → 1 | Same- versus mixed-modality pairs, separately for Raw-only and FFT-only DC anchors. |

The five new architectures used four held-out loads and five seeds, for 100 locked training runs. The primary metric is **Balanced Nonoverlap outer Macro-F1**, averaging seeds within each load and then weighting the four loads equally. Original and Nonoverlap are supporting views. [Protocol and access status](protocol/README.md)

## Key Results

### Five new architectures

All results below use Balanced Nonoverlap. MACs are the theoretical Conv/Dense multiply–accumulate count per window.

| Model | Macro-F1 | Accuracy | Parameters | MACs (M) |
| --- | ---: | ---: | ---: | ---: |
| A\_RR | 82.77% | 84.70% | 221,370 | 27.79 |
| A\_FF | 94.20% | 94.45% | 221,370 | 13.94 |
| A\_RF | **96.03%** | **96.15%** | 221,370 | 20.86 |
| B102\_FF | 93.84% | 94.19% | 102,094 | 7.79 |
| B220\_F | 95.13% | 95.31% | 221,426 | 20.55 |

### Where the errors concentrate

| Model | Load 0 | Load 1 | Load 2 | Load 3 |
| --- | ---: | ---: | ---: | ---: |
| A\_RR | 61.05% | 93.97% | 91.64% | 84.42% |
| A\_FF | 80.70% | 99.29% | 99.00% | 97.83% |
| A\_RF | 85.85% | 99.90% | 99.42% | 98.97% |
| B102\_FF | 80.40% | 98.90% | 98.93% | 97.14% |
| B220\_F | 83.90% | 99.23% | 98.90% | 98.48% |

All five architectures scored lowest at Load 0. For A_RF, Load 0 Macro-F1 was **85.85%**, compared with **99.90%**, **99.42%** and **98.97%** at Loads 1–3. Within Load 0, true `IR_014` (0.014-inch inner-race fault) had **46.77% mean recall** and **53.78% mean classwise F1**. Across the repeated evaluations of 62 windows with five seeds, the 310 decisions comprised **145 correct**, **84 Ball_014**, **75 OR_021** and **6 Ball_021**. The earlier comparison examined the other true-class direction, Ball_014 predicted as IR_014, with different models.

### Controlled comparisons

| Control | Comparison | Δ Macro-F1 (pp) | Net corrections |
| --- | ---: | ---: | ---: |
| A | A\_RR → A\_FF | +11.44 | +1,209 |
| A | A\_RR → A\_RF | +13.27 | +1,419 |
| A | A\_FF → A\_RF | +1.83 | +210 |
| B | H\_FFTDC → B102\_FF | -1.29 | -144 |
| B | B220\_F → A\_FF | -0.92 | -107 |
| C | Raw anchor, same → mixed | +9.78 | +1,160 |
| C | FFT anchor, same → mixed | -0.25 | -20 |

Deltas are the second model or arm minus the first, in percentage points of Macro-F1. Net corrections are paired changes in correctness, expressed as wrong→correct minus correct→wrong.

### Earlier probability-fusion study

In the separate Nested LOLO study, fixed equal averaging of FFT-only DC and Raw+FFT DC scored **96.43%** on outer Balanced Nonoverlap, compared with **96.39%** for a 5-point weight search and **96.09%** for a 21-point search. Across the 20 outer-load/seed pairs, the two searches had **0 wins, 17 ties, 3 losses** and **0 wins, 11 ties, 9 losses** against equal weights. Relative to the two individual predictors, equal averaging provided **151** and **160** net corrections across the paired evaluations. These experiments used a different set of models and comparisons from the five new control architectures.

### Key Findings

- **Load matters.** The Load 0 diagnosis exposes errors concealed by equal-load averages. Classwise analysis localizes a specific weakness in A_RF.
- **Models correct some of each other's errors.** Fixed probability averaging showed complementarity in the earlier study. Control C improved the Raw-anchor comparison, while the FFT-anchor comparison declined.
- **Input representation and branch count are separate design choices.** A_RF led the three fixed-topology A models. Both matched-budget B pairs favored the single-branch model on mean Macro-F1.
- **Weight-search complexity did not deliver stable outer gains.** The tested Nested LOLO grids improved inner scores over equal weights, yet their mean outer scores were lower.
- **Compute changes the engineering choice.** A_RF gave the highest mean Macro-F1 and Accuracy among the five new models. B102_FF used **62.65% fewer theoretical MACs** for **2.19 percentage points** less Macro-F1. Each of the other four models had higher Macro-F1 and lower MACs than A_RR in this comparison.

![Five formal architectures plotted by Conv/Dense MACs per window and Balanced Nonoverlap Macro-F1](figures/compute-tradeoff.svg)

[Load-by-load plot and figure sources](figures/README.md)

## Research Documents

[Traditional Chinese report (43 pages)](docs/reports/CWRU_Final_Research_Report_ZH.pdf) · [English report (44 pages)](docs/reports/CWRU_Final_Research_Report_EN.pdf) · [Searchable Chinese slides (85 slides)](docs/slides/CWRU_Final_Presentation_ZH.pdf)

See also the [document index](docs/STUDY_DOCUMENTS.md).

## Repository Structure

| Path | Current contents |
| --- | --- |
| [data/](data/README.md) · [environment/](environment/README.md) | Acquisition guide, official recording manifest and recorded environment |
| [src/canonical/](src/canonical/README.md) · [src/phase5/](src/phase5/README.md) | Data builder and selected archived study code |
| [protocol/](protocol/README.md) · [results/](results/README.md) | Locked design and full-precision aggregate tables |
| [figures/](figures/README.md) | README diagrams and a plot of saved aggregate coordinates |
| [docs/reproduction/](docs/reproduction/README.md) | Data-build command, archive dependencies and verification scope |

## Reproducibility

1. Download and verify the MATs with the [data guide](data/README.md) and compare the [recorded versions](environment/README.md) with your environment.
2. Run the [documented data-build command](docs/reproduction/README.md) in a new working directory. Selected archived study code is included for review. The historical training and evaluation stages require their original lock, inputs and receipts.
3. Delivery integrity and the canonical Level 1/2 checks passed. Two fixed models reproduced 28 of 28 class decisions and 280 probability elements in Level 3 Lite (maximum absolute difference **2.82 × 10⁻⁸**, tolerance **0.0001**, rtol **0**). The distinct GPU operator-placement check was unverified. End-to-end reproduction from this repository remains unverified.

## Limitations

Windows from the same vibration recording are dependent, and the five seeds share test windows. The three subsets are nested. All four outer loads were observed during the broader project, so the comparisons are exploratory and within CWRU. The design does not establish generalization to independent bearings or equipment. The actual DAQ clock is unknown, and recording 177 has a documented periodic signal anomaly. Matched parameter budgets leave representation, input length, architecture and compute differences. Theoretical MACs describe computation counts, while actual latency and resource use require deployment measurements.

## References and License

- Case Western Reserve University. [Bearing Data Center recordings and documentation](https://engineering.case.edu/bearingdatacenter/download-data-file).
- Smith and Randall (2015). [Benchmark study of the CWRU bearing data](https://doi.org/10.1016/j.ymssp.2015.04.021).
- Wheat et al. (2024). [Data leakage in vibration-signal bearing fault diagnosis](https://doi.org/10.1109/ACCESS.2024.3497716).

The [MIT License](LICENSE) applies to the 17 author-owned research programs explicitly listed in [License scope](LICENSE_SCOPE.md). Copyright (c) 2026 ZHANG ZU-HAO. Third-party data and materials retain their original rights. The MIT grant does not cover reports, slides, weights, saved predictions or data arrays. [Third-party notices](THIRD_PARTY_NOTICES.md) · [AI assistance](AI_ASSISTANCE.md)


