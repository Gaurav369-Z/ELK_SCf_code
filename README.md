# SCF convergence in all-electron FP-LAPW calculations

Code and data for **Coupled numerical cutoffs and material-informed prediction of self-consistent field convergence in all-electron FP-LAPW calculations**.

Ashish Kandpal, Gaurav Zanjal, Muhammed Faris kp, Anu and Dharmendra Singh.

## Repository contents

| Location | Contents |
|---|---|
| `code/elk/` | Structure descriptors, selection, input generation, campaign execution and outcome classification. |
| `code/ml/` | Numerical baselines, grouped model development, validation, safeguards, model freeze and prediction replay. |
| `code/analysis/` | Energy, SCF trajectory, descriptor, execution, model-comparison, scheduling and figure analysis. |
| `data/selection/` | 581 candidate descriptors, 84 selected materials and the 15-setting campaign design. |
| `data/standardized_structures.tar.gz` | 581 standardized structures in JSON format. |
| `data/analyses/` | Tables underlying the reported results, grouped by scientific topic. |
| `data/development/` | Grouped splits, cross-validation predictions and model development records. |
| `model/` | Frozen models, development data, feature-only independent dataset, predictions and freeze manifest. |
| `data/timing/` | Recorded execution times and retrospective scheduling analysis. |
| `data/provenance/` | Source identity, transformations and checksums. |
| `ELK_SCF_Raw_SCF_Evidence/` | ELK input/output evidence for 1,260 configurations and 12 historical reference probes. |

## Verification and reproduction

After cloning or extracting the repository archive, change to the repository root directory:

```bash
sha256sum -c --quiet SHA256SUMS
python3 verify.py --raw-dir ELK_SCF_Raw_SCF_Evidence
python3 code/ml/replay_predictions.py --output ../replayed_predictions.csv
```

The Python verification and prediction replay commands require Python 3.10+ and the standard library. The verifier checks file hashes, structure identity, frozen artifacts, raw member coverage, dataset linkage, cutoff interaction, independent discrimination and cost share. The prediction script reproduces the B3/ML and retrospective B4/B5 predictions from saved parameters using feature-only independent records; no outcome labels enter prediction. Neither command executes ELK or trains models.

To reproduce the fixed-window and iteration-level SCF trajectory results and figure:

```bash
python3 -m venv ../elk-replay-env
source ../elk-replay-env/bin/activate
python -m pip install -r requirements-ml.txt

python code/analysis/extend_trajectories.py \
  --input-dir data/analyses/trajectories \
  --output-dir ../trajectory_replay
```

The trajectory replay was checked against eight archived CSV tables from 336 matched pairs and 38,581 trajectory rows. All 2,520 independent probability comparisons and associated decisions matched the archived predictions to numerical precision.

## Results and corresponding files

| Article/SI results | Data location | Method implementation |
|---|---|---|
| Dataset and design (Fig. 1, Tables 1–2) | `data/selection/` | `code/elk/` |
| SCF outcomes (Fig. 2, Table 4) | `data/analyses/energy/canonical_energy_audit.csv`, `data/analyses/execution/configuration_summary.csv` | `code/elk/elk_production/scientific_classifier.py`, `verify.py` |
| Coupled cutoffs (Fig. 3, Table 5, S12) | `data/analyses/execution/paired_interactions.csv`, `interaction_sensitivity.csv` | `code/analysis/audit_execution.py`, `verify.py` |
| SCF trajectories (Fig. 4, S5, S14.1) | `data/analyses/trajectories/` | `code/analysis/extend_trajectories.py`, `analyze_trajectories.py` |
| Energies and reference probes (S7, S13) | `data/analyses/energy/`, `data/analyses/energy_outliers/` | `code/analysis/audit_energy.py`, `audit_outliers.py` |
| Material susceptibility (Fig. 5, Fig. S2, S8, S14.2) | `data/analyses/material_descriptors/` | `code/analysis/analyze_susceptibility.py` |
| Model development (Fig. S1, Table 6, S1–S2) | `data/development/`, `model/development_*.csv` | `code/ml/` |
| Independent predictions (Figs. 6–7, Tables 3, 7, S3, S10) | `model/`, `data/analyses/model_comparison/` | `code/ml/replay_predictions.py`, `dg4_6_freeze.py`, `code/analysis/compare_baselines.py` |
| Execution time (Fig. 8, S4, S9, S14.4) | `data/timing/`, `data/analyses/execution/` | `code/analysis/DG6_cost_replay.py`, `audit_execution.py` |
| Provenance (S6, S11–S12, S15) | `data/provenance/`, freeze manifest and raw-file register | `verify.py` |

The original stage identifiers in filenames, manifests and archival data are retained where they identify the historical calculation and freeze records. The verification, prediction replay and trajectory analysis workflows shown above are directly executable from this deposit. Other historical scripts, including figure code, document the methods but may require original input archives and directory layouts not included here.

This deposit is not a turnkey replay of the original ELK campaign or a complete rebuild of every manuscript figure. The original history and intermediate runs remain archived privately.

## Data conventions

The dataset contains 84 materials from 11 prototype families and 15 numerical settings each. Batches A–C contain 945 development points; Batch D contains 315 independent points.

The recorded outcomes are:

| Outcome | Number of configurations |
|---|---:|
| SCF_SUCCESS | 1,014 |
| SCF_FAILURE | 199 |
| UNRESOLVED | 47 |
| Total | 1,260 |

Scientific classification excludes unresolved points; operational risk includes them. Clean success excludes warning-bearing success. SCF success does not establish observable convergence.

Energies are in Hartree per cell, matched absolute energy changes in meV per primitive-cell atom, requested reciprocal spacing (kdist) in Å⁻¹ and gkmax/gmaxvr in bohr⁻¹. R denotes RGKMAX and eta the relative density/potential cutoff. Wall time is in seconds; the campaign cap is 14,400 s. Scheduling results are retrospective, not measured speedups.

## Software and provenance

The calculations used [ELK 11.0.2](https://elk.sourceforge.io/). The original local binary and 46 species definitions were checksum-matched. The original source archive was unavailable; the source-to-binary build remains unverified.

The [upstream source release](https://sourceforge.net/projects/elk/files/elk-11.0.2.tgz/download) has published SHA-256:

```text
dbb1f94bc14fd3247080ac3e56ee28d5d8f65ef364bdd4bef2e0d63b8d81fa56
```

ELK is distributed under the GNU GPL; its source distribution, executable and species files are not included.

The ML freeze recorded Python 3.13.5, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. The pinned packages in `requirements-ml.txt` reproduce the trajectory environment tested under Python 3.12.16. Structure preparation also used pymatgen, spglib and ASE; exact historical versions are unavailable. The requirements file is not a complete historical environment lock.

Raw outputs are byte-identical to the archived evidence. Input files have only the species path changed to `./species/`. The raw-file register and `data/provenance/final_input_sha256_manifest.csv` record the corresponding hashes.

Non-scientific host information and local path defaults were removed where appropriate. The freeze-linked source and model files are unchanged; comment-only edits and repository path changes to other scripts are documented in the source register.

## Structure source and rights

Huber, S. P.; Minotakis, M.; Bercx, M.; Reents, T.; Eimre, K.; Paulish, N.; Hörmann, N.; Uhrin, M.; Pizzi, G.; Marzari, N. (2025). *MC3D: The Materials Cloud computational database of experimentally known stoichiometric inorganics*, Materials Cloud Archive 2025.139, version 2, [DOI: 10.24435/materialscloud:jn-ac](https://doi.org/10.24435/materialscloud:jn-ac).

The [source record](https://archive.materialscloud.org/records/szjaf-cfv74) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The publicly released DFT-relaxed PBEsol-v2 structures were filtered and standardized to derive descriptors and ELK representations. The upstream CIF archive MD5 `e8685514f00efb1b724792cb1f29d158` and all 581 candidate / 84 selected source CIFs matched the local records.

Original experimental ICSD/MPDS CIFs excluded from the MC3D public provenance are not used here (source paper: [DOI: 10.1039/D5DD00415B](https://doi.org/10.1039/D5DD00415B)).

## License

The original author-controlled Python software in `code/`
and `verify.py` is distributed under the [MIT License](LICENSE).

Author-controlled research datasets, computational results,
processed descriptors, archived calculation evidence and
trained model artifacts are distributed under the
[Creative Commons Attribution 4.0 International License
(CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Third-party materials retain their applicable upstream
licensing and attribution requirements and are not relicensed
under the MIT License.

See [LICENSING.md](LICENSING.md) for detailed licensing
information.

## Citation

Users of the software and research data are requested to cite
the associated research publication and the versioned
repository record.

Citation metadata are provided in [CITATION.cff](CITATION.cff).
