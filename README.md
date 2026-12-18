# Decreasing structural cohesion in a longitudinal population-scale social network of the Netherlands

Code and released aggregated data for the paper

> E. Bokányi, Y. Kazmina, E. M. Heemskerk, F. W. Takes. *Decreasing structural cohesion in a longitudinal population-scale social network of the Netherlands.*

The analysis follows the ego networks of a random sample of 50,000 residents of the Netherlands in a yearly population-scale network (family, household, work, school and neighbor ties) from 2011 to 2021. It measures structural cohesion by excess closure, decomposes its change into demographic and other parts, clusters individual trajectories, and relates yearly changes to network structure, multiplexity and relocation.

## Repository layout

```
code/ra/      analysis code, run inside the CBS Remote Access (RA) environment
code/local/   figures and tables of the paper, made from the released outputs
data/released/  aggregated outputs released by CBS (input of code/local; see its README)
figures/      Figures 1-3 and SI1-SI14, as in the paper
tables/       LaTeX rows of Table 1 and Tables SI1-SI6
```

## Data

The person-level data are register data of Statistics Netherlands (CBS). They can only be used inside the CBS Remote Access environment, after authorization by CBS ([microdata services](https://www.cbs.nl/en-gb/our-services/customised-services-microdata)). The network and node files are documented and deposited in the secure storage of the [ODISSEI portal](https://odissei-data.nl/facility/odissei-portal/):

- Compressed Population-scale Network Netherlands 2009–2023 in MLN format, [doi:10.34894/8575OP](https://doi.org/10.34894/8575OP) (CBS project 9629);
- Simplified Compressed Population-scale Network Netherlands 2009–2023 in MLN format (five layers, used here), [doi:10.34894/Z3V5RS](https://doi.org/10.34894/Z3V5RS);
- Detailed Node Attributes for Compressed Population-scale Network Netherlands 2009–2023, [doi:10.34894/UAISZB](https://doi.org/10.34894/UAISZB).

An overview of the datasets is at [planetnl.org](https://www.planetnl.org/data-planetnl). The address history (`GBAADRESOBJECTBUS`) and area codes are read from the standard CBS microdata collection.

Only aggregated outputs that passed the CBS output check leave the RA. They are in `data/released`.

## Running the code

### Inside the CBS RA (`code/ra`)

Run in this order from the project folder (`H:\longitudinal_anatomy`), which holds a `data` folder for intermediate person-level files. Every script lists its inputs and outputs at the top. The outputs for the output check are written to `output_{date}/`.

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_build_ego_networks.py` | draws the 50k sample; network sizes; ego networks, clustering and excess closure; spatial variables | `data/sample_50k.csv`, `data/egonetworks_{year}_undirected.npz`, `data/global_properties_{date}.csv` |
| 2 | `02_relocations.py` | relocation between municipalities, districts and neighborhoods | `data/location_change_{year}_last_year.csv.gz` |
| 3 | `03_build_panel.py` | person-year panel: levels at t, levels at t−1 (`*_lag`), changes from t−1 to t, demographics | `data/panel_{date}.csv.gz` |
| 4 | `04_trajectory_clustering.py` | k-means clusters of degree and closure trajectories (Fig. 3) | `data/clustering_*.csv` |
| 5 | `05_descriptive_output.py` | descriptive statistics; collects the outputs of 01 and 04 | 10 files in `output_{date}/` |
| 6 | `06_decomposition_bootstrap.py` (with `utils.py`) | Oaxaca–Blinder and DFL decompositions with bootstrap; TVD | `decomposition_with_ci_50_realizations.csv`, `distribution_change.csv` |
| 7 | `07_regressions_robustness_event_study.ipynb` | Table 1, robustness checks, restricted samples, event study, checks for the response to reviewers | 19 files in `output_{date}/` |

The paths at the top of each script point to the folders of the RA (`G:\DataStorage\CPNN\...`, `H:\...`). Steps 1 and 7 (section 2c) load the full network once per year and take hours.

Python packages used in the RA: `mlnlib` ([github.com/planet-nl/mlnlib](https://github.com/planet-nl/mlnlib), version 0.3.0 has the same closure code as the version used), `polars`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `statsmodels`, `linearmodels`, `geopandas`.

### Locally (`code/local`)

```
cd code/local
jupyter nbconvert --to notebook --execute --inplace 01_main_figures_tables.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_si_figures_tables.ipynb
```

`01_main_figures_tables.ipynb` makes Figures 1–3 and Table 1; `02_si_figures_tables.ipynb` makes the figures and tables of the Supplementary Information. Both read only `data/released` and write to `figures/` and `tables/`. Tested with Python 3.12, pandas 2.2, numpy 1.26, matplotlib 3.10, seaborn 0.13 and openpyxl 3.1; with these versions the figures are pixel-identical to those in the paper.

## Paper items

| Paper | Figure or table file | Made by | Released input |
|---|---|---|---|
| Figure 1 | `fig1_network_trends.png` | local 01 | `global_properties.csv`, `all_vars_count_mean_std.xlsx` |
| Figure 2 | `fig2_dfl_decomposition.png` | local 01 | `decomposition_with_ci_50_realizations.csv` |
| Figure 3 | `fig3_trajectory_clusters.png` | local 01 | `clustering_*.csv` |
| Table 1 | `table1_rows.tex` | local 01 | `table1.xlsx` |
| Fig. SI1 | `figSI01_oaxaca_blinder.png` | local 02 | `decomposition_with_ci_50_realizations.csv` |
| Fig. SI2 | `figSI02_missing_parents_by_birth_year.png` | local 02 | `missing_parents_by_birth_year.csv` |
| Fig. SI3, Table SI1, Fig. SI4 | `figSI03_…`, `tableSI1_…`, `figSI04_…` | local 02 | `restricted_sample_trajectories.csv`, `trajectories_without_work_layer.csv`, `fig_si3_si4_robustness.xlsx` |
| Figs. SI5–SI7 | `figSI05_…`, `figSI06_…`, `figSI07_…` | local 02 | `fig_si3_si4_robustness.xlsx` |
| Figs. SI8–SI9 | `figSI08_event_study_relocation.png`, `figSI09_move_timing.png` | local 02 | `event_study.csv`, `movers_by_move_year_shares.csv` |
| Fig. SI10 | `figSI10_correlation_matrix.png` | local 02 | `correlation_table.xlsx` |
| Tables SI2–SI6 | `tableSI2_…`, `tableSI3_SI5_…`, `tableSI6_…` | local 02 | `global_properties.csv`, `all_vars_count_mean_std.xlsx`, `sample_sizes.csv` |
| Fig. SI11 | `figSI11_years_in_sample.png` | local 02 | `num_years_in_sample.csv` |
| Figs. SI12–SI13 | `figSI12_…`, `figSI13_…` | local 02 | `difference_table_closure_2011_2021.xlsx` |
| Fig. SI14 | `figSI14_missing_parents_by_year.png` | local 02 | `missing_parents_by_year_sample.csv` |

`data/released/README.md` lists which RA script produced each released file, and the few details in which a rerun of the code would differ from the released files.

## License

MIT, see `LICENSE`. The released data in `data/released` are aggregated results of the authors' calculations on non-public CBS microdata.
