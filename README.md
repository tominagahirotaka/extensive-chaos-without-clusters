# Code for "Extensive Chaos without Clusters in Globally Coupled Excitable Elements with Repulsive Interactions"

Author: Hirotaka Tominaga. Version v1.0.0 (2026-12-06). Repository: https://github.com/tominagahirotaka/extensive-chaos-without-clusters.
Data: https://doi.org/10.5281/zenodo.24887442 (Zenodo, v1.0.0). Code and data carry the same version number.
Citation: H. Tominaga, "Extensive Chaos without Clusters in Globally Coupled Excitable Elements with Repulsive
Interactions" (submitted to Chaos, manuscript CHA26-AR-03787), and the Zenodo record above.

This repository contains the scripts from which the figures and the numbers of the paper can be regenerated from stored
numerical outputs (Stage A), and the scripts that produced those outputs (Stage B). The stored outputs are archived
separately on Zenodo (https://doi.org/10.5281/zenodo.24887442) under the same version number. Code: MIT License (`LICENSE`);
data: CC BY 4.0.

## Getting the data

Download the Zenodo archive `extensive-chaos-without-clusters-data-v1.0.0` and copy its `analysis/` directory into the
root of this repository, so that the scripts find their inputs under `analysis/`. The archive also contains
`reference_outputs/`, the files regenerated in Stage A as used in the paper (same paths as in the project), for
comparison with the regenerated files.

```
pip install -r requirements.txt
cp -r <path to the Zenodo archive>/analysis .
```

Paths below are relative to the repository root.

## Two levels of reproduction

**Stage A: regeneration from stored outputs.** The lifetime tables, the summaries of the Lyapunov spectra and of the
single-element exponents, the stationarity test and Figs. 1-8 are recomputed from the files under `analysis/`. Only
`paper6_fig1_raster.py` integrates the system (N = 100 for 2e4 + 150 time units, about 3 s). See the section "Stage A:
check" for the result of the check.

**Stage B: recomputation.** The scripts that produced the stored outputs are included, with the parameter points,
seeds, integration method and step settings (paper, Sec. II; docstrings of the scripts). Stage B has not been verified
from this repository as a whole. All runs integrate Eq. (1) of the paper with the fourth-order Runge-Kutta method,
h = 0.005, compiled with Numba (`paper6_lifetime.advance` and its tangent-space versions in the scripts). The longest
runs (tmax 1e8 at N = 100) take about 12 hours each on one core.

## Stage A: commands

```
mkdir -p analysis/paper6_map                    # its only files are regenerated (the archive keeps them in reference_outputs/)
python scripts/paper6_life2_summary.py           # lifetimes at (0.45, -0.40), N = 5, subspace starts -> analysis/paper6_life2/summary_*.{json,txt}
python scripts/paper6_map_summary.py             # lifetime map (Sec. III) -> analysis/paper6_map/summary.{json,txt}
python scripts/paper6_edge_summary.py            # band edges and band middle (Sec. V) -> analysis/paper6_edge/summary_edge.{json,txt}
python scripts/paper6_stationarity.py            # stationarity of lambda_w (Sec. V C) -> analysis/paper6_stationarity/summary.{json,txt}
python scripts/paper6_lyapspec_fig.py --tag specB  # spectra at (0.44, -0.25) (Sec. IV) -> analysis/paper6_lyapspec/summary_specB.{json,txt}
python scripts/paper6_lyapspec_fig.py            # spectra at (0.45, -0.40) (Sec. VI) -> analysis/paper6_lyapspec/summary.{json,txt}
python scripts/paper6_lambda0_compare.py --spec-tag specB --lam0-tag lam0B --eps 0.44 --q -0.25 --suffix _B
                                                 # single-element exponents (Sec. IV) -> analysis/paper6_lambda0/compare_B.{json,txt}
python scripts/paper6_fig1_raster.py             # Fig. 1
python scripts/paper6_fig2_map.py                # Fig. 2
python scripts/paper6_figs_spectra.py            # Figs. 3-5
python scripts/paper6_fig6_bandB.py              # Fig. 6
python scripts/paper6_edge_summary.py            # (already run above) also writes Fig. 7
python scripts/paper6_fig8_contrast.py           # Fig. 8
```

The figure files are `analysis/paper6_figs/fig1_raster`, `fig2_map`, `fig3_spectra`, `fig4_dims`, `fig5_clv`,
`fig6_bandB`, `fig7_edge_tau` and `fig8_contrast` (`.pdf` and `.png`). The summary scripts also write working figures
(`fig_tau_N`, `fig_map`, `fig_edge_tau`, `fig_spectra*`, `fig_lambda0_B`, `fig_stationarity`) that are not used in the
paper.

| Item | Inputs (under `analysis/`) | Produced by (Stage B) |
|---|---|---|
| Sec. III, Fig. 2 (lifetime map) | `paper6_life2/map_e*_q*_N*_s*.json` | `paper6_life2.py` |
| Sec. IV, Figs. 3-5 (spectra at (0.44, -0.25)) | `paper6_lyapspec/specB_*`, `paper6_lambda0/lam0B_*`, `paper6_clv/clvB_*` | `paper6_lyapspec.py`, `paper6_lambda0.py`, `paper6_clv.py` |
| Sec. V A, Fig. 6 (band middle) | `paper6_life2/bandB_*` | `paper6_life2.py` |
| Sec. V B, Fig. 7 (band edges) | `paper6_life2/edge_*`, `edge8_*`, `edgeN7_*`, `edgeN8_*`; `paper6_edge/robust_edge*` | `paper6_life2.py`, `paper6_endrobust.py` |
| Sec. V C, Fig. 8 (contrast point) | `paper6_life2/rand_*`, `n5*`, `robust_rand*` | `paper6_life2.py`, `paper6_endrobust.py` |
| Sec. VI (spectra at (0.45, -0.40)) | `paper6_lyapspec/spec_*` | `paper6_lyapspec.py` |
| subspace starts (read by `paper6_life2_summary.py`) | `paper6_life2/sub*`, `robust_sub*` | `paper6_subrun.sh`, `paper6_subspace_init.py`, `paper6_life2.py`, `paper6_endrobust.py` |

## Judging the end states

`paper6_endrobust.py` stores, for each displaced end state, the growth rate of every window (`lams`) and the groups at
the start and the end, together with a verdict that is "chaos" if any single window exceeds 0.03. That verdict also
fires on the one or two windows just after the displacement while the state relaxes back to the same groups. The paper
(Sec. II G) and the summary scripts therefore judge a return to chaos from the mean growth rate of the last ten windows
(`paper6_life2_summary.verdict`); the stored verdict is not used.

## File list of the paper

`core_files_paper6.txt` lists the scripts and outputs needed for each figure and number of the paper;
`core_files_paper6_manifest.tsv` gives the size and SHA-256 checksum of each of the 16683 files. Both are included in
the code repository and in the data archive. Their paths are those of the original project: `scripts/` is in the code
repository, `analysis/` in the data archive, and the outputs regenerated in Stage A are in `reference_outputs/` of the
data archive (same paths). Every published file agrees with its checksum. `MANIFEST.sha256` gives the checksums of the
published files themselves.

## Software and computers

- Regeneration (Stage A) on 2026-12-06: Python 3.12.15, NumPy 2.5.4, SciPy 1.17.1, matplotlib 3.11.2, Pillow 13.0.0,
  Numba 0.68.0 (`requirements.txt`).
- Original computations: Python 3.12 with NumPy 2.5.4, SciPy 1.17.1, Numba 0.68.0 and OpenBLAS 0.3.34, on several
  x86-64 computers of the author. The outputs do not record the computer.
- Docstrings and comments refer to the author's working notes (for example `docs/RESULTS_NOTES.md`) and to file names
  of the original project; these notes are not part of this repository.

## Stage A: check

Checked on 2026-12-06 by placing this code and the `analysis/` directory of the data archive in a new empty directory
and running the commands above in order (about 25 s in all): the 31 JSON, text and PNG files of `reference_outputs/`
were identical byte for byte to the regenerated files, and the 8 figure PDFs were identical apart from their creation
dates.
