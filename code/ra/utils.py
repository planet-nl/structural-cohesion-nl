r"""
utils.py (runs inside the CBS Remote Access environment)

Loads the panel for 06_decomposition_bootstrap.py and defines the Oaxaca-Blinder
and DiNardo-Fortin-Lemieux (DFL) decompositions of the change in mean closure
between two years, with a person-level bootstrap.

Explanatory variables of the decompositions (Fig. 2, Fig. SI1)
  single_vars       age group and household income quartile dummies, migrant status, gender
  interaction_vars  pairwise products of the single variables (OB with interactions)
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.oaxaca import OaxacaBlinder
import glob
import os
from datetime import date
from warnings import filterwarnings
filterwarnings('ignore')

OUT = f"output_{date.today():%Y_%m_%d}/"  # dated output folder
os.makedirs(OUT, exist_ok=True)


all_data_original = pd.read_csv(sorted(glob.glob("data/panel_*.csv.gz"))[-1],index_col=None,header=0)  # latest panel from 03_build_panel.py
all_data = all_data_original.copy()

# adding age_group and household income quartile dummies
all_data = pd.concat([
    all_data,
    pd.get_dummies(all_data["age_group"],drop_first=True).astype(float).rename(columns = {float(i):f"age_group_{int(i)}" for i in range(2,11)}),
    pd.get_dummies(all_data["household_income_quartile"],drop_first=True).astype(float).rename(columns = {float(i):f"household_income_quartile_{int(i)}" for i in range(2,11)})
]
,axis=1)

single_vars = [
    *[f"age_group_{i}" for i in range(2,11)],
    *[f"household_income_quartile_{i}" for i in range(2,5)],
    "is_migrant",
    "gender"
]

# all interaction terms
interaction_vars = []
for pair in [
    ("is_migrant","gender"),
    *[("is_migrant",f"age_group_{i}") for i in range(2,11)],*[("gender",f"age_group_{i}") for i in range(2,11)],
    *[("is_migrant",f"household_income_quartile_{i}") for i in range(2,5)],*[("gender",f"household_income_quartile_{i}") for i in range(2,5)],
    *[(f"age_group_{i}",f"household_income_quartile_{j}") for i,j in zip(range(2,11),range(2,5))]
    ]:
    pair_name = "_x_".join(pair)
    interaction_vars.append(pair_name)
    all_data[pair_name] = all_data[pair[0]]*all_data[pair[1]]

def bootstrap_all(
        df,
        id_col="label",
        year_col="year",
        year1=2011,
        year2=2021,
        B=100,
        seed=1
):
    rng = np.random.default_rng(seed)

    d = df[
        df[year_col].isin([year1,year2])
    ].copy()

    ids = df[id_col].unique()

    results = []

    for b in range(B):
        sampled_ids = rng.choice(
            ids,
            size=len(ids),
            replace=True
        )

        pieces = []

        # getting all observations for the person
        for boot_id, old_id in enumerate(sampled_ids):
            tmp = d[d[id_col]==old_id].copy()
            tmp["_boot_id"] = boot_id
            pieces.append(tmp)

        boot = pd.concat(pieces, ignore_index=True)

        # single var OB decomposition
        variable_list = single_vars
        label = "single_vars"     
        mask = ~boot[["excess_closure",*variable_list,"year"]].isna().any(axis=1)   
        subset = boot[mask][variable_list + ["year","excess_closure"]].copy()
        ob_single = run_ob(
            subset,
            year1,
            year2,
            variables=label
        )
        
        # single var DFL decomposition
        dfl_single = run_dfl(
            subset, 
            year1, 
            year2, 
            variables=label
        )

        # interaction var OB decompositions
        variable_list = single_vars + interaction_vars
        label = "single_vars + interaction_vars"    
        mask = ~boot[["excess_closure",*variable_list,"year"]].isna().any(axis=1)   
        subset = boot[mask][variable_list + ["year","excess_closure"]].copy()
        ob_interaction =  run_ob(
            subset,
            year1,
            year2,
            variables=label
        )

        results.append({
            "bootstrap" : b,

            "ob_single_explained" : ob_single["explained"],
            "ob_single_unexplained" : ob_single["unexplained"],
            "ob_single_gap" : ob_single["gap"],

            "ob_interaction_explained" : ob_interaction["explained"],
            "ob_interaction_unexplained" : ob_interaction["unexplained"],
            "ob_interaction_gap" : ob_interaction["gap"],

            "dfl_single_explained" : dfl_single["explained"],
            "dfl_single_unexplained" : dfl_single["unexplained"],
            "dfl_single_gap" : dfl_single["gap"],
        })


    return pd.DataFrame.from_dict(results)

def run_ob(d, year1, year2, variables):
     # taking year and subsequent year datapoints for twofold decomposition
    result = {}
    # parameters of the input sample, starting year, ending year, variables
    result["year_start"] = year1
    result["year_end"] = year2
    result["variables"] = variables

    # calculating later - earlier average change
    y = d.groupby("year")["excess_closure"].mean()
    # what average gap the model tries to explain
    result["delta_excess_closure"] = y[year2]-y[year1]

    # Blinder-Oaxaca decomposition
    ob_decomposition = OaxacaBlinder(
        endog = d["excess_closure"],
        exog = d[[c for c in d.columns if c!="excess_closure"]],
        bifurcate="year",
        hasconst = False
    )
    r = ob_decomposition.two_fold()
    
    # saving results of model
    result["unexplained"], result["explained"], result["gap"] = r.params


    # determining correct +/- signs (the decomposition does not know the temporal direction)
    s = result["delta_excess_closure"] / result["gap"]
    result["gap"]*=s
    result["explained"]*=s
    result["unexplained"]*=s
    # calculating explained / unexplained percentages
    result["explained_perc"] = result["explained"] / np.abs(result["delta_excess_closure"])
    result["unexplained_perc"] = result["unexplained"] / np.abs(result["delta_excess_closure"])
    # helper variable for plotting (year gap between start and end)
    result["year_gap"] = result["year_end"] - result["year_start"]

    return result

def run_dfl(d, year1, year2, variables):
    result = {}
    # parameters of the input sample, starting year, ending year, variables
    result["year_start"] = year1
    result["year_end"] = year2
    result["variables"] = variables

    d["late"] = (d["year"] == year2).astype(int)
    d["early"] = (d["year"] == year1).astype(int)

    X = d[[c for c in d.columns if c!="year" and c!="excess_closure" and c!="late" and c!="early"]]
    X = sm.add_constant(X)

    model = sm.Logit(d["late"],X).fit()
    d["p_late"] = model.predict(X)

    p_start = d[d["late"]==0]["p_late"].mean()
    p_end = d[d["late"]==1]["p_late"].mean()

    d["dfl_weight"] = 1
    mask_late = d["late"] == 1

    d.loc[mask_late,"dfl_weight"] = (
        (1-d.loc[mask_late]["p_late"])
        / d.loc[mask_late]["p_late"]
    )

    mean_start = d[~mask_late]["excess_closure"].mean()
    mean_late = d[mask_late]["excess_closure"].mean()
    mean_reweighted = np.average(
        d[mask_late]["excess_closure"],
        weights=d[mask_late]["dfl_weight"]
    )
    total_change = mean_late - mean_start
    explained = mean_late - mean_reweighted
    unexplained = mean_reweighted - mean_start

    result["gap"] = total_change
    result["explained"] = explained
    result["unexplained"] = unexplained
    result["delta_excess_closure"] = total_change

    # determining correct +/- signs (the decomposition does not know the temporal direction)
    s = result["delta_excess_closure"] / result["gap"]
    result["gap"]*=s
    result["explained"]*=s
    result["unexplained"]*=s
    # calculating explained / unexplained percentages
    result["explained_perc"] = result["explained"] / np.abs(result["delta_excess_closure"])
    result["unexplained_perc"] = result["unexplained"] / np.abs(result["delta_excess_closure"])
    # helper variable for plotting (year gap between start and end)
    result["year_gap"] = result["year_end"] - result["year_start"]

    return result
