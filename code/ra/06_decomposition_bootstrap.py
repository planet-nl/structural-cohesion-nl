from utils import *
import polars as pl
import statsmodels as sm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.stats.oaxaca import OaxacaBlinder
import statsmodels.formula.api as smf
import linearmodels
from linearmodels.panel import PanelOLS

from warnings import filterwarnings
filterwarnings('ignore')
import polars.selectors as cs
pd.set_option('display.max_rows',500)

ci_collect = []

for year_start, year_end in [*list(zip(range(2011,2020),range(2012,2021))),(2011,2021)]:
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
decomposition_w_ci.to_csv(OUT + "decomposition_with_ci_50_realizations.csv",index=False,header=True)  # RR2: dated output folder