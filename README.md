# Cross-Load Generalization in CWRU Bearing Fault Classification: Time- and Frequency-Domain Representation Comparison, Error Diagnosis, and Fusion Analysis

**ZHANG ZU-HAO (張祖豪)** · Department of Mechanical Engineering, National Central University

Introduction to Artificial Intelligence · Individual research project · December 2026

**English** · [繁體中文](README.zh-TW.md)

[Data](#dataset) · [Methods](#methodology) · [Controls](#controlled-experiments) · [Results](#key-results) · [Reproduction](#reproducibility) · [License](#references-and-license)

A bearing fault may produce a characteristic vibration pattern, but that pattern can change with motor load and rotational speed. A classifier that performs well under one operating condition may therefore struggle under another.

This study uses the CWRU bearing dataset to investigate how time-domain and frequency-domain representations affect classification across operating loads. Rather than relying on overall accuracy alone, it examines recurring misclassifications, investigates complementary information in different representations, and compares model architectures and fusion strategies under controlled conditions.

## Research Highlights

- **18,400 vibration windows** from 40 recordings, covering four loads and ten classes.
- **100 training runs** across five new architectures, four held-out loads and five random seeds.
- **96.03% Macro-F1** for A_RF, the best of the five new architectures on the balanced, non-overlapping test subset, averaged equally across loads.
- **62.65% fewer theoretical MACs** for B102_FF than A_RF, with a reduction of 2.19 percentage points in Macro-F1.

### Reports and presentations

[Traditional Chinese report (43 pages)](docs/reports/CWRU_Final_Research_Report_ZH.pdf) · [English report (44 pages)](docs/reports/CWRU_Final_Research_Report_EN.pdf) · [Chinese presentation (85 slides)](docs/slides/CWRU_Final_Presentation_ZH.pdf) · [English presentation (95 slides)](docs/slides/CWRU_Final_Presentation_EN.pdf)

> **Reading recommendation:** Download the PDFs and open them in a dedicated PDF viewer to use chapter navigation, return-to-contents links, bookmarks and text search. GitHub's built-in preview may not support all interactive features.

[Experimental results](results/README.md) · [Study protocol](protocol/README.md)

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

The original recordings are available from the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file). The [data guide](data/README.md) and [40-recording manifest](data/official_sources.csv) identify the download URLs, file checksums and required directory layout. This repository includes analytical figures and aggregated research results, not the complete original or processed datasets.

## Methodology

**Signal representations.** Three basic input representations are compared: Raw, FFT and FFT-DC. Raw preserves the time-domain sequence and standardizes each window. FFT uses the real-valued FFT (rFFT), takes spectral magnitudes, converts them to float32, applies log1p and standardizes each window. FFT-DC first subtracts the time-domain mean and then follows the same spectral processing steps. Both spectral inputs retain the zero-frequency bin. The resulting CNN inputs contain 1,024 time samples or 513 frequency bins.

**Cross-load evaluation.** Leave-one-load-out (LOLO) evaluation holds out one entire load for testing and uses the remaining three for training and validation. Within each training recording, chronological blocks separated by a gap prevent direct sample overlap between training and validation. The three test subsets assess the effect of window overlap and class balance.

**Classification and fusion.** One-dimensional convolutional neural networks (1D CNNs) learn local patterns along the input sequence. Feature concatenation combines pooled branch features before a shared classifier; probability fusion instead combines class probabilities from separately trained models.

![Research workflow from vibration recordings to cross-load evaluation](figures/research-workflow-en.svg)

### Research Workflow

The study began by comparing SVM, random forest, 2D CNN and 1D CNN baselines. After selecting the 1D CNN as the basis for further experiments, it compared time-domain, spectral and combined inputs under LOLO with five random seeds. Paired predictions and recurring errors motivated signal analysis, PCA of frozen model features and branch intervention experiments. The next stage evaluated equal-weight probability fusion and validation-based weight selection, including nested LOLO and matched validation quotas. Finally, three controlled comparisons examined input representation, branch configuration and probability fusion separately.

## Controlled Experiments

| Control | What was kept fixed | What was compared |
| --- | --- | --- |
| **A — Input representation** | Dual-branch topology, independent branch weights and 221,370 trainable parameters | Raw + Raw, FFT-DC + FFT-DC and Raw + FFT-DC. Input lengths and MACs still differ. |
| **B — FFT-DC branches** | LOLO protocol and parameter budgets matched within 1% in each pair | B102_FF against the historical FFT-only DC single branch, and A_FF against the wide single-branch B220_F. Heads and compute still differ. |
| **C — Probability fusion** | Two previously trained models of 102,346 parameters each, probability weights 0.5/0.5 and partner seed rotation 1 → 7 → 21 → 42 → 123 → 1 | Same- versus mixed-modality pairs, separately for Raw-only and FFT-only DC anchors. |

Each of the five new architectures was trained for four held-out loads and five random seeds, giving 100 runs. The primary metric is **Macro-F1 on Balanced Nonoverlap**: scores are averaged across seeds within each load and then equally across the four loads. Original and Nonoverlap provide complementary comparisons. See the [experimental protocol](protocol/README.md).

## Key Results

### Five new architectures

All results below use Balanced Nonoverlap. A_RR uses two Raw branches, A_FF and B102_FF use two FFT-DC branches, A_RF combines Raw and FFT-DC, and B220_F uses one wider FFT-DC branch. MACs count theoretical convolutional and dense-layer multiply–accumulate operations per window.

| Model | Macro-F1 | Accuracy | Parameters | MACs (M) |
| --- | ---: | ---: | ---: | ---: |
| A\_RR | 82.77% | 84.70% | 221,370 | 27.79 |
| A\_FF | 94.20% | 94.45% | 221,370 | 13.94 |
| A\_RF | **96.03%** | **96.15%** | 221,370 | 20.86 |
| B102\_FF | 93.84% | 94.19% | 102,094 | 7.79 |
| B220\_F | 95.13% | 95.31% | 221,426 | 20.55 |

### Performance by operating load

The table reports Macro-F1 averaged over five seeds for each held-out load.

| Model | Load 0 | Load 1 | Load 2 | Load 3 |
| --- | ---: | ---: | ---: | ---: |
| A\_RR | 61.05% | 93.97% | 91.64% | 84.42% |
| A\_FF | 80.70% | 99.29% | 99.00% | 97.83% |
| A\_RF | 85.85% | 99.90% | 99.42% | 98.97% |
| B102\_FF | 80.40% | 98.90% | 98.93% | 97.14% |
| B220\_F | 83.90% | 99.23% | 98.90% | 98.48% |

The zero-load condition was the most difficult for all five architectures. For A_RF, Load 0 Macro-F1 was **85.85%**, compared with **99.90%**, **99.42%** and **98.97%** at Loads 1–3. Within Load 0, true `IR_014` (0.014-inch inner-race fault) had **46.77% mean recall** and **53.78% mean classwise F1**. Across the repeated evaluations of 62 windows with five seeds, the 310 decisions comprised **145 correct**, **84 Ball_014**, **75 OR_021** and **6 Ball_021**. An earlier experiment with different models examined the reverse confusion direction (Ball_014 misclassified as IR_014); the two analyses should not be conflated.

### Effects of representation, branch design and fusion

| Control | Comparison | Δ Macro-F1 (pp) | Net corrections |
| --- | ---: | ---: | ---: |
| A | A\_RR → A\_FF | +11.44 | +1,209 |
| A | A\_RR → A\_RF | +13.27 | +1,419 |
| A | A\_FF → A\_RF | +1.83 | +210 |
| B | H\_FFTDC → B102\_FF | -1.29 | -144 |
| B | B220\_F → A\_FF | -0.92 | -107 |
| C | Raw anchor, same → mixed | +9.78 | +1,160 |
| C | FFT anchor, same → mixed | -0.25 | -20 |

A positive difference means the second configuration achieved a higher Macro-F1. Net corrections count predictions changed from incorrect to correct, minus those changed from correct to incorrect, on matched test windows.

### Probability fusion and weight selection

In the separate Nested LOLO study, fixed equal averaging of FFT-only DC and Raw+FFT DC scored **96.43%** on outer Balanced Nonoverlap, compared with **96.39%** for a 5-point weight search and **96.09%** for a 21-point search. Across the 20 outer-load/seed pairs, the two searches had **0 wins, 17 ties, 3 losses** and **0 wins, 11 ties, 9 losses** against equal weights. Relative to the two individual predictors, equal averaging provided **151** and **160** net corrections across the paired evaluations. These experiments used a different set of models and comparisons from the five new control architectures.

### Key Findings

- **Operating conditions matter.** High average performance can conceal a difficult load or fault class. Load 0 and IR_014 illustrate why class-level diagnosis is necessary.
- **Complementary information can improve predictions.** Earlier equal-weight fusion corrected more errors than it introduced. In Control C, mixed representations improved the Raw-anchor comparison but not the FFT-anchor comparison.
- **Representation and architecture should be evaluated separately.** A_RF led the fixed-topology comparison, whereas single-branch models outperformed their approximately parameter-matched dual-branch spectral counterparts.
- **More complex fusion is not necessarily better.** The nested weight searches improved inner validation scores but did not improve mean held-out-load performance over equal weighting.
- **Model choice depends on computational requirements.** A_RF achieved the highest Macro-F1 and accuracy among the five new architectures. B102_FF offered a 62.65% reduction in theoretical MACs at a cost of 2.19 percentage points in Macro-F1. A_RR had both lower Macro-F1 and higher MACs than every other architecture in this comparison.

![Classification performance versus theoretical computational cost](figures/compute-tradeoff.svg)

[Load-by-load plot and figure sources](figures/README.md)

## Research Documents

[Traditional Chinese report (43 pages)](docs/reports/CWRU_Final_Research_Report_ZH.pdf) · [English report (44 pages)](docs/reports/CWRU_Final_Research_Report_EN.pdf) · [Searchable Chinese slides (85 slides)](docs/slides/CWRU_Final_Presentation_ZH.pdf) · [English presentation (95 slides)](docs/slides/CWRU_Final_Presentation_EN.pdf)

See also the [document index](docs/STUDY_DOCUMENTS.md).

## Repository Structure

| Path | Current contents |
| --- | --- |
| [data/](data/README.md) · [environment/](environment/README.md) | Acquisition guide, official recording manifest and recorded environment |
| [src/canonical/](src/canonical/README.md) · [src/phase5/](src/phase5/README.md) | Data builder and selected archived study code |
| [protocol/](protocol/README.md) · [results/](results/README.md) | Experimental design and full-precision results |
| [figures/](figures/README.md) | Research workflow and result visualizations |
| [docs/reproduction/](docs/reproduction/README.md) | Data-building instructions, dependencies and verification scope |

## Reproducibility

Start with the [data acquisition guide](data/README.md), [recorded software environment](environment/README.md) and [data-building instructions](docs/reproduction/README.md). The repository also provides selected research programs, experimental protocols and full-precision aggregate results for inspection. Some historical training and evaluation programs require archived inputs and supporting files that are not distributed here.

A limited numerical reproduction check on two frozen models matched all 28 class decisions and 280 probability values within an absolute tolerance of 0.0001 (relative tolerance 0; maximum absolute difference **2.82 × 10⁻⁸**). GPU operator placement was not independently verified, and the complete study has not been reproduced end to end from this public repository. See the [reproduction notes](docs/reproduction/README.md) for the verification scope.

## Limitations

The results describe cross-load performance within the CWRU dataset, rather than generalization to independent bearings or equipment. Windows from a recording remain statistically dependent even without direct overlap, and different training seeds reuse the same test windows. The three test subsets are nested. Because all four loads were examined during the broader research process, the comparisons are exploratory rather than an independent final test.

The 48 kHz rate is nominal; the actual acquisition clock was not independently calibrated, and recording 177 has a documented periodic anomaly. Approximately matching parameter counts does not equalize all architectural or computational differences. MACs estimate arithmetic work, not measured latency or resource consumption on a target device.

## References and License

- Case Western Reserve University. [Bearing Data Center recordings and documentation](https://engineering.case.edu/bearingdatacenter/download-data-file).
- Smith and Randall (2015). [Benchmark study of the CWRU bearing data](https://doi.org/10.1016/j.ymssp.2015.04.021).
- Wheat et al. (2024). [Data leakage in vibration-signal bearing fault diagnosis](https://doi.org/10.1109/ACCESS.2024.3497716).

The [MIT License](LICENSE) applies to the 17 author-owned research programs explicitly listed in [License scope](LICENSE_SCOPE.md). Copyright (c) 2026 ZHANG ZU-HAO. Third-party data and materials retain their original rights. The MIT grant does not cover reports, slides, weights, saved predictions or data arrays. [Third-party notices](THIRD_PARTY_NOTICES.md) · [AI assistance](AI_ASSISTANCE.md)


