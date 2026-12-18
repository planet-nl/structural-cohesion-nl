# Outputs released by Statistics Netherlands (CBS)

These 31 files are the aggregated outputs of the code in `code/ra`, exported from the CBS Remote Access environment after the CBS output check (output request of 2026-12-07, released on 2026-12-09). `all_vars_count_mean_std.xlsx` is the corrected version released on 2026-12-14: the first version lacked the multiplexity columns (see `05_descriptive_output.py`). The notebooks in `code/local` use the files without changes.

All files follow the CBS output rules: no statistic on fewer than 10 persons, no single-person values (minima, maxima), no person-level data. Blank cells are suppressed values.

| File | Made by | Used for |
|---|---|---|
| `global_properties.csv` | 01 → 05 | Fig. 1A–C, Table SI2 |
| `all_vars_count_mean_std.xlsx` | 05 | Fig. 1D–H, Tables SI3–SI5 |
| `decomposition_with_ci_50_realizations.csv` | 06 | Fig. 2, Fig. SI1 |
| `clustering_closure_results.csv`, `clustering_degree_results.csv`, `clustering_degree_closure_pivot.csv` | 04 → 05 | Fig. 3 |
| `table1.xlsx` | 07 §1 | Table 1 |
| `excluded_zero_closure.csv` | 07 §6 | Table 1 (excluded observations) |
| `missing_parents_by_birth_year.csv` | 07 §A | Fig. SI2 |
| `restricted_sample_trajectories.csv`, `trajectories_without_work_layer.csv` | 07 §2 | Figs. SI3–SI4, Table SI1 |
| `fig_si3_si4_robustness.xlsx` | 07 §1 | Figs. SI4–SI7 |
| `event_study.csv` | 07 §5 | Fig. SI8 |
| `movers_by_move_year_shares.csv` | 07 §5 | Fig. SI9 |
| `correlation_table.xlsx` | 05 | Fig. SI10 |
| `sample_sizes.csv` | 05 | Table SI6 |
| `num_years_in_sample.csv` | 05 | Fig. SI11 |
| `difference_table_closure_2011_2021.xlsx` | 05 | Figs. SI12–SI13 |
| `missing_parents_by_year_sample.csv` | 07 §A | Fig. SI14 |
| `01_distributions.xlsx` | 05 | binned distributions of the model variables (not shown in the paper) |
| `closure_by_year_2010_2021.csv`, `degree_by_layer_sample.csv`, `same_individuals_2010_2011.csv`, `same_individuals_2011_2012.csv` | 07 §3 | response to reviewers |
| `clusters_{degree,excess_closure}_baseline_{2010,2011}.csv`, `individual_decline_shares.csv` | 07 §4 | response to reviewers |
| `event_windows_calendar.csv` | 07 §5 | response to reviewers |
| `distribution_change.csv` | 06 | response to reviewers |

"Made by" refers to the scripts in `code/ra`: 01 = `01_build_ego_networks.py`, …, 07 = `07_regressions_robustness_event_study.ipynb`; § is a section of the notebook.

## Differences between these files and a rerun of the code

The code in `code/ra` is the code that produced these files, cleaned up for publication (comments, file names, removal of exploratory and plotting cells). A few details of the released files are not reproduced exactly:

- `table1.xlsx` also contains a second set of estimates (`sample` = "published timing"), with the level variables measured in year t instead of t−1. It was made for the response to reviewers; the cleaned notebook estimates only the models of Table 1 (`sample` = "main"), on the same observations.
- `decomposition_with_ci_50_realizations.csv` labels the unexplained part of the single-variable Oaxaca–Blinder decomposition `ob_singe`, a typo that is fixed in `utils.py`; the notebooks in `code/local` map it to `ob_single`. The 2020–2021 pair was computed in a separate run of the same code. Every pair is bootstrapped with the same fixed seed, so the numbers equal those of a single run.
- `clustering_*` (Fig. 3): the trajectories were shuffled without a fixed seed before k-means. `04_trajectory_clustering.py` now fixes the seed, so a rerun is reproducible but may differ slightly from these files (cluster order or centroids).
