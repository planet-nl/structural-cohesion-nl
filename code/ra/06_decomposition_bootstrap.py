r"""
06_decomposition_bootstrap.py (runs inside the CBS Remote Access environment)

Decomposes the change in mean closure between 2011 and each later year (consecutive
pairs 2011-2012, ..., 2019-2020, and 2011-2021) into a part explained by the
demographic composition and an unexplained part, with Oaxaca-Blinder (single
variables, and with interactions) and DFL reweighting. Confidence intervals come
from 50 bootstrap samples of persons (seed 1); the functions are in utils.py.

Input
  data/panel_{date}.csv.gz    from 03_build_panel.py (read in utils.py)

Outputs (output_{date}/)
  decomposition_with_ci_50_realizations.csv    Fig. 2 (DFL), Fig. SI1 (OB)
  distribution_change.csv                      total variation distance (TVD) of the demographic
                                               distributions between two years (response to reviewers)

Every pair is decomposed on its own, and bootstrap_all restarts its random generator
(seed 1) on every call, so any subset of pairs gives the same numbers as the full loop.
"""
from utils import *
import pandas as pd
import numpy as np


ci_collect = []

for year_start, year_end in [*list(zip(range(2011,2021),range(2012,2022))),(2011,2021)]:
    print("Starting decomposition for ", year_start, year_end)
    # running the three different decompositions with bootstrapping
    boot = bootstrap_all(
        all_data,
        id_col="label",
        year1=year_start,
        year2=year_end,
        B=50
    )

    # getting confidence intervals from the bootstrapped values
    ci = pd.concat([boot.drop(columns="bootstrap").quantile([0.025,0.5,0.975]).T,boot.drop(columns="bootstrap").mean().T],axis=1)
    ci.columns = ["lower","median","upper","mean"]
    ci["variable"] = ci.index.map(lambda s: s.split("_")[-1])
    ci["method"] = ci.index.map(lambda s: "_".join(s.split("_")[:-1]))
    ci = ci.melt(id_vars = ["variable","method"],var_name="type")
    ci["year_start"] = year_start
    ci["year_end"] = year_end
    ci_collect.append(ci)

decomposition_w_ci = pd.concat(ci_collect,axis=0,ignore_index=True)
decomposition_w_ci.to_csv(OUT + "decomposition_with_ci_50_realizations.csv",index=False,header=True)


# Total variation distance between the demographic distributions of two years
def tv_distance(df, variable, year1, year2):
    p = df[df["year"]==year1][variable].value_counts(normalize=True,dropna=False)
    q = df[df["year"]==year2][variable].value_counts(normalize=True,dropna=False)
    categories = p.index.union(q.index)
    p = p.reindex(categories,fill_value=0)
    q = q.reindex(categories,fill_value=0)
    return 0.5*np.abs(p-q).sum()

tvd_results = []
for variable in ["age_group","gender","is_migrant","household_income_quartile","educ_level"]:
    # as run for the released file: the cumulative pair is 2011-2020
    for year_start, year_end in [*list(zip(range(2011,2021),range(2012,2022))),(2011,2020)]:
        tvd_results.append({"variable": variable, "year_start": year_start, "year_end": year_end,
                            "tvd": tv_distance(all_data, variable, year_start, year_end)})
pd.DataFrame(tvd_results).to_csv(OUT + "distribution_change.csv",header=True,index=False)
