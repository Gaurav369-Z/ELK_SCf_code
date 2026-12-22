# ELK SCF reliability: code and data

**Article:** Coupled numerical cutoffs and material-informed prediction of self-consistent field convergence in all-electron FP-LAPW calculations

**Authors:** Ashish Kandpal, Gaurav Zanjal, Faris K P, Anu, Dharmendra Singh.

Version 1.0 release candidate for author approval. This release candidate contains the research code, processed data, frozen model and numerical evidence for the article and Supporting Information. It has not been publicly deposited; author approval and redistribution checks are pending. The raw ELK output is distributed as a companion archive.

## Contents

| Directory | Description |
|---|---|
| `code/elk/` | Crystal descriptors, material selection, input generation, campaign execution and SCF outcome classification; exact archived F0 engine in `f0_parent/`. |
| `code/ml/` | Baselines, model development, validation, safeguards, frozen prediction and registration code. Identical script copies consolidated. |
| `code/analysis/` | Energy, trajectory, material susceptibility, execution, numerical baseline, forensic and scheduling analyses; historical figure-generation code. |
| `data/selection/` | 581 candidate descriptors, 84 selected materials and design/batch manifests. Extract `data/standardized_structures.tar.gz` for the 581 standardized JSON structures. |
| `data/analyses/` | 4A: energies and references; 4B: SCF trajectories; 4C: material descriptors and susceptibility; 4D: execution robustness; 4E: numerical baselines and independent predictions; energy_outliers: endpoint forensic analysis. |
| `data/development/` | Grouped splits, cross-validated predictions, learning curves, safeguards and scientific method/result records. |
| `model/` | Exact frozen model JSON, feature-only holdout input, original predictions, development datasets and freeze/prospective manifests. |
| `data/timing/` | Recorded execution times and retrospective scheduling replay. |
| `data/provenance/` | Source checksums, archived freeze and local identity records. |

## Verify the deposit

Extract both archives into the same parent directory. From this directory run:

```bash
python3 verify.py
python3 verify.py --raw-dir ../ELK_SCF_Raw_SCF_Evidence
```

Python 3.10+ with the standard library is sufficient. The first command checks release file hashes, 581 structures, historical and frozen artifacts, dataset linkage, selected article measures and independent prediction replay. The second also checks all raw archive members and validates the coverage of the 1,260 canonical points and 12 historical probes. No ELK execution or model fitting is required.

### Replay the frozen and supplementary model predictions

```bash
python3 code/ml/replay_predictions.py --output ../replayed_predictions.csv
```

This portable evaluator directly regenerates probabilities, flags, thresholds and routing from the saved model coefficients, scalers, applicability rules and feature-only Batch D records. It reads no outcome labels for the inference or comparison. All 315 configurations, two endpoints, and four models (B3, ML, B4 and B5) matched the archived probabilities and decisions: 2,520 probability comparisons, maximum absolute numerical discrepancy 3.33 × 10⁻¹⁶. The original guard and fallback fields also match. The original scientific algorithms, historical code and frozen bytes remain unchanged. B4/B5 are retrospective supplementary baseline fits, not new prospective models.

### Replay the extended trajectory analysis

```bash
python3 -m venv ../elk-replay-env
source ../elk-replay-env/bin/activate
python -m pip install -r requirements-ml.txt
python code/analysis/extend_trajectories.py \
  --input-dir data/analyses/4B --output-dir ../trajectory_replay
```

The existing script recreates the extended trajectory figure and fixed-window/iteration tables from 336 matched pairs and 38,581 trajectory rows. All eight generated CSV tables matched the archived tables in the release test (relative tolerance 10⁻⁹, absolute tolerance 10⁻¹⁰). This command replays the existing analysis, not a new DFT run or model fit.

## Result-to-file map

The directory paths below are relative to the main ZIP root. The above three workflows were tested directly from the staged data. Other scripts are retained as scientific implementations of historical analyses and may require their original input archives or adaptation.

| Manuscript and SI | Scientific data | Method source |
|---|---|---|
| Fig. 1 and Tables 1–2: selection and design | `data/selection/`, `data/standardized_structures.tar.gz` | `code/elk/dg2r_extract_descriptors.py`, `dg2r_select.py`, `elk_production/parameter_design.py` |
| Fig. 2, Table 4: outcomes | `data/analyses/4A/canonical_energy_audit.csv`, `4D/configuration_summary.csv`, companion raw outputs | `code/elk/elk_production/scientific_classifier.py`, `code/analysis/audit_energy.py`, `verify.py` |
| Fig. 3, Table 5, S12: cutoff interaction | `data/analyses/4D/paired_interactions.csv`, `interaction_sensitivity.csv`, canonical outcomes | `code/analysis/audit_execution.py`, `verify.py` |
| Fig. 4, S5, S14.1: matched trajectories | `data/analyses/4B/`, including `trajectory_report.json` | `code/analysis/analyze_trajectories.py`, `extend_trajectories.py`, `plot_trajectories.py` |
| S7, S13: energy and historical references | `data/analyses/4A/`, `energy_outliers/`, raw reference archive; both reference audit CSVs in 4A | `code/analysis/audit_energy.py`, `audit_outliers.py` |
| Fig. 5, Fig. S2, S8, S14.2: susceptibility | `data/analyses/4C/`, canonical outcomes | `code/analysis/analyze_susceptibility.py` |
| Fig. S1, Table 6, S1–S2: development models and safeguards | `data/development/`, `model/development_*.csv`, original OOF predictions in `data/analyses/4E/` | `code/ml/dg4_3_baselines.py`, `dg4_4_models.py`, `dg4_5_validate.py`, `dg4_5g_safeguards.py`, `dg4_5g_route_policy.py` |
| Figs. 6–7, Tables 3, 7, S3, S10: independent predictions | `model/`, `data/analyses/4E/` (including B4/B5 fit parameters and paired intervals) | `code/ml/dg4_6_freeze.py`, `replay_predictions.py`, `code/analysis/compare_baselines.py` |
| Fig. 8, S4, S9, S14.4: computational expense | `data/timing/`, `data/analyses/4D/` | `code/analysis/DG6_cost_replay.py`, `audit_execution.py`, `verify.py` |
| S6, S11–S12, S15: provenance | `data/provenance/`, `model/DG4_6_freeze_manifest.json`, raw-file register | `verify.py`, archived history and registration scripts in `code/ml/` |

The original Supporting Information cites historic stage archives. The current release consolidates those scientific files into the mapped directories. The full historical archive (including workstation metadata and interrupted runs) is private. Historical figure code `build_dg8.py` is not a turnkey rebuild of every final manuscript figure.

## Data conventions

84 materials from 11 prototype families; 15 settings each (1,260 canonical points). Batches A–C comprise 945 development points; D contains 315 reserved points. SCF_SUCCESS = 1,014, SCF_FAILURE = 199, UNRESOLVED = 47. Blank scientific labels in older tables denote unresolved. Confirmed failure is the positive class for scientific prediction (unresolved excluded); operational risk includes unresolved. Clean success excludes warning-bearing success. Energies are Hartree per cell, matched absolute energy changes meV per primitive-cell atom, requested reciprocal spacing kdist in Å⁻¹, gkmax and gmaxvr in bohr⁻¹, R = RGKMAX and eta = relative density/potential cutoff. Wall time is seconds, with a 14,400 s campaign cap. SCF success is not evidence of observable convergence. Schedule replay is retrospective, not measured speedup.

## Environment and historical code

ELK 11.0.2 (upstream: https://elk.sourceforge.io/); original local binary and 46 species definitions were checksum-matched. The local historical source archive and exact source-to-binary build were not verified. Official upstream source: https://sourceforge.net/projects/elk/files/elk-11.0.2.tgz/download (published SHA-256 dbb1f94bc14fd3247080ac3e56ee28d5d8f65ef364bdd4bef2e0d63b8d81fa56). The source distribution is upstream GNU GPL software (https://elk.sourceforge.io/). Binary/species/source distribution is not included; obtain these separately. The input files in the companion raw archive use `./species/` rather than the workstation path.

Recorded ML freeze: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. The requirements file pins the recorded ML freeze package versions plus SciPy, joblib, threadpoolctl and Matplotlib versions tested using Python 3.12.16 for the trajectory replay. Structural preparation used pymatgen, spglib and ASE; exact historical versions are unavailable. This is not a complete historical environment lock.

Original algorithms and frozen bytes are retained. Script names preserve historical stage identifiers. Review script arguments before running: some expect paths to earlier archives, manifests or the original project layout (including local defaults replaced by explicit placeholders). Identical scripts are grouped together for imports, but historical reruns may require reconstructing the original input layout. The original metadata, interrupted run and certain hash-locked source archives remain private; the historical campaign cannot be replayed end-to-end from this condensed deposit alone. The code is supplied for method inspection and future adaptation, not advertised as a tested turnkey installer. A new run or fit is unnecessary for verification. Do not overwrite the frozen records.

## Attribution and reuse

Crystal structures and derived standardized structures: Huber, S. P.; Minotakis, M.; Bercx, M.; Reents, T.; Eimre, K.; Paulish, N.; Hörmann, N.; Uhrin, M.; Pizzi, G.; Marzari, N. (2025). *MC3D: The Materials Cloud computational database of experimentally known stoichiometric inorganics*, Materials Cloud Archive 2025.139, version 2, https://doi.org/10.24435/materialscloud:jn-ac (https://archive.materialscloud.org/records/szjaf-cfv74). The source record specifies Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). We selected, filtered and standardized the published DFT-relaxed PBEsol-v2 geometries, derived descriptors and generated ELK representations. Credit the original authors, link the license and indicate these modifications. The upstream CIF archive MD5 (e8685514f00efb1b724792cb1f29d158) matched our local archive; all 581 candidate CIFs and 84 selected source CIFs matched. The MC3D paper explains that original experimental ICSD/MPDS CIFs were excluded from its public provenance for licensing reasons (https://doi.org/10.1039/D5DD00415B). This release uses the publicly distributed relaxed geometries, not those restricted original experimental CIFs; confirm any residual third-party rights before deposit.

Original ELK output bytes are preserved; only the species path in each input was changed. See the companion archive's raw-file register and `data/provenance/final_input_sha256_manifest.csv` for original base vs final input hashes. The original execution report's workstation host name and local executable path are omitted from `data/analyses/4D/execution_report.json`; see `data/provenance/source_register.csv`.

The authors' own independently authored scripts, research data and model artifacts remain pending explicit author approval of publication and license. No blanket license is assigned to third-party material; ELK is not bundled or re-licensed. This pre-deposit candidate does not grant redistribution permission over author-owned material. Keep applicable AI-use disclosures accurate. After approval, archive both ZIPs together (e.g., Zenodo), with appropriate file-level rights and a version-specific DOI. Cite the verified DOI in the article and Supporting Information.
