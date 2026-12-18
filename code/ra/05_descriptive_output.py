r"""
05_descriptive_output.py (runs inside the CBS Remote Access environment)

Collects the descriptive statistics of the panel and the results of 01 and 04 into
the dated output folder that is submitted for the CBS output check. Everything in
it is aggregated (counts, means, standard deviations, quantiles, correlations).

Inputs
  data/global_properties_{date}.csv                 from 01_build_ego_networks.py
  data/sample_size.csv, data/panel_{date}.csv.gz    from 03_build_panel.py
  data/clustering_*.csv                             from 04_trajectory_clustering.py

Outputs (output_{date}/)
  global_properties.csv                 network sizes per layer and year (Fig. 1A-C, Table SI2)
  sample_sizes.csv                      sample and panel sizes per year (Table SI6)
  01_distributions.xlsx                 binned distributions of the model variables
  correlation_table.xlsx                correlations of the model variables (Fig. SI10)
  all_vars_count_mean_std.xlsx          yearly count, mean, std and quantiles (Fig. 1D-H, Tables SI3-SI5)
  num_years_in_sample.csv               number of years each person is observed (Fig. SI11)
  difference_table_closure_2011_2021.xlsx  closure by demographic group, 2011 and 2021 (Figs. SI12-SI13)
  clustering_closure_results.csv, clustering_degree_results.csv,
  clustering_degree_closure_pivot.csv   trajectory clusters (Fig. 3)

Next: 06_decomposition_bootstrap.py
"""

# %%


import pandas as pd
import numpy as np
import os
from shutil import copy
import glob
from datetime import date
from warnings import filterwarnings
filterwarnings('ignore')

layers = ["school","work","family","neighbor","household"]

output_folder = f"output_{date.today():%Y_%m_%d}"  # dated output folder

if not os.path.exists(output_folder):
    os.mkdir(output_folder)


# ## Global properties (Fig. 1A-C, Table SI2)
# 
# From `01_build_ego_networks.py`.

# %%


_ = copy(sorted(glob.glob("data/global_properties_20*.csv"))[-1],f"{output_folder}/global_properties.csv")  # latest run of 01_build_ego_networks.py


# ## Distributions from 50k sample for regression variables
# 
# From `03_build_panel.py`.

# %%


all_data = pd.read_csv(sorted(glob.glob("data/panel_*.csv.gz"))[-1])  # latest panel from 03_build_panel.py
# study period: levels 2011-2021, yearly changes 2011->2012 ... 2020->2021
all_data = all_data[all_data["year"] >= 2011]
changes = [c for c in all_data.columns
           if c.startswith(("delta_", "change_", "start_", "stop_", "exchange_", "share_move", "move_distance", "both_work"))
           or c.endswith("_lag")]
all_data.loc[all_data["year"] == 2011, changes] = np.nan  # the 2011 rows hold the 2010->2011 change


# %%


def get_yearly_distr(var,low=0,high=1,bw=0.01,bw_digits=2,is_categorical=True,replace_small=False):
    """
    This function creates output-friendly yearly distributions for categorical variables or for numerical values.

    Number of observations smaller than `low` and higher than `high` are also displayed, and then the 
    number of groups with <10 observations is stored in a column `#<10 GROUPS`.

    If this latter is 0, the distribution is safe for output.
    """

    if not is_categorical:
        # how many digits to include in the distribution column names
        format = f'{{:.{bw_digits:.0f}f}}'
        filtered_data = all_data[~pd.isnull(all_data[f"{var}"])].copy()
        filtered_data[f"{var}_trunc"] = ((filtered_data[var]+1e-10 - low)//bw).map(int)
        res = filtered_data[(filtered_data[var]<high)&(filtered_data[var]>low)].pivot_table(index="year",columns=f"{var}_trunc",values="label",aggfunc="count")
        res.columns = res.columns.map(lambda c: format.format(c*bw + low))
        del filtered_data[f"{var}_trunc"]
        # count number of people in the largest / smallest bin (below the value low and above the value high)
        res[str(res.columns[-1]) + "_+"] = res.index.map(all_data[all_data[var]>high].groupby("year")["label"].count()).fillna(0)
        res[str(res.columns[0]) + "_-"] = res.index.map(all_data[all_data[var]<low].groupby("year")["label"].count()).fillna(0)
    else:
        # with categorical data it's easy
        res = all_data.pivot_table(index="year",columns=var,values="label",aggfunc="count")
    # for which columns to check the <10 rules
    cols = res.columns
    # check for <10 values
    res["number of <10 >0 GROUPS"] = ((res[cols]<10)&(res[cols]>0)).sum(axis=1)
    res["num people in <10 >0 GROUPS"] = res[cols][(res[cols]<10)&(res[cols]>0)].sum(axis=1)
    res.fillna(0,inplace=True)
    if replace_small:
        for c in cols:
            res[c].mask(res[c]<10,0,inplace=True)
    res["number of NULL groups"] = (res[cols]<10).sum(axis=1)
    return res


# %%


# sample sizes (Table SI6)
sample_sizes = pd.concat([
    pd.read_csv("data/sample_size.csv",index_col=0).loc[2011:],
    (all_data[~all_data["delta_degree"].isnull()]
        .groupby("year")
        .count()[["label"]]
        .rename(columns={"label":"panel_sample_size"})
    ),
    (all_data
        .dropna(subset=["gender","age_group","is_migrant","educ_level","household_income_quartile"])
        .groupby("year")
        .count()[["label"]]
        .rename(columns={"label":"all_control_vars_panel_sample_size"})
    ),
    (all_data[(all_data["age"]>=13)&(~all_data["delta_degree"].isnull())]
        .groupby("year")
        .count()[["label"]]
        .rename(columns={"label":"panel_sample_size_>age=12"})
    )
],axis=1).fillna(0)
sample_sizes.to_csv(f"{output_folder}/sample_sizes.csv",header=True,index=True,index_label="year")


# %%


distribution_output_collection = []
# demographic variables
for var in ["gender","age_group","is_migrant","educ_level","household_income_quartile"]:
    distr = get_yearly_distr(var,is_categorical=True)
    distribution_output_collection.append(distr)
# other model variables
distr = get_yearly_distr("degree_total",0,480,10,0,is_categorical=False).fillna(0)
distribution_output_collection.append(distr)
distr = get_yearly_distr("num_layers")
distribution_output_collection.append(distr)
distr = get_yearly_distr("clustering_coefficient",0.1,1,0.05,2,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("excess_closure",0.025,0.975,0.025,3,is_categorical=False)  # bins end at 0.95: the last bin held fewer than 10 persons in 2012
distribution_output_collection.append(distr)
distr = get_yearly_distr("share_of_multiplex_ties",0,0.07,0.005,3,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("avg_d",0,50,1,0,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("avg_same_gemeente",0.05,1,0.05,2,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("delta_excess_closure_perc",-0.9,2.9,0.1,1,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("delta_degree_perc",-0.9,2,0.1,1,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("delta_avg_same_gemeente",-0.75,0.6,0.05,2,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("delta_num_layers",replace_small=True)
distribution_output_collection.append(distr)
distr = get_yearly_distr("delta_share_of_multiplex_ties",-0.03,0.03,0.005,3,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("delta_share_of_multiplex_ties",-0.005,0.005,0.001,3,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("share_move_gemeente_all_layers",0,0.5,0.05,2,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("log10_excess_closure",-2.8,0,0.1,1,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("stop_layer_count",replace_small=True)
distribution_output_collection.append(distr)
distr = get_yearly_distr("start_layer_count",replace_small=True)
distribution_output_collection.append(distr)
distr = get_yearly_distr("exchange_layer_count",replace_small=True)
distribution_output_collection.append(distr)
for layer in layers:
    distr = get_yearly_distr(f"stop_{layer}",replace_small=True)
    distribution_output_collection.append(distr)


# %%


# writing each distribution into a different sheet in the same excel file
with pd.ExcelWriter(f"{output_folder}/01_distributions.xlsx",mode="w") as p:
    for table in distribution_output_collection:
        sheet_name = table.columns.name
        if sheet_name[-6:]=="_trunc":
            sheet_name = sheet_name[:-6]
        table.to_excel(p,sheet_name = sheet_name,index_label=sheet_name)


# ## Correlation table (Fig. SI10)
# 

# %%


var_of_interest = [
    "delta_excess_closure_perc",
    'clustering_coefficient',
    'excess_closure',
    'degree_total', 'log10_excess_closure', 'delta_degree_perc',
    'num_layers' , "delta_num_layers",'stop_layer_count', 'start_layer_count',  'exchange_layer_count',
    *[f"start_{layer}" for layer in layers],
    *[f"stop_{layer}" for layer in layers],
    'change_gemeente', 
    'share_move_gemeente_all_layers',
    'avg_d', 
    'avg_same_gemeente', 
    'delta_avg_same_gemeente',
    'share_of_multiplex_ties',
    'delta_share_of_multiplex_ties'
]


# %%


all_data[var_of_interest].corr().to_excel(f"{output_folder}/correlation_table.xlsx")


# ## Averages (and standard deviations) per year (Fig. 1D-H, Tables SI3-SI5)

# %%


named_aggs = []
for f,n in zip(
    [
        lambda x: len(x[~np.isnan(x)])  if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.mean(x[~np.isnan(x)])  if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.std(x[~np.isnan(x)])  if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.median(x[~np.isnan(x)])  if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.quantile(x[~np.isnan(x)],0.10) if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.quantile(x[~np.isnan(x)],0.25) if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.quantile(x[~np.isnan(x)],0.75) if len(x[~np.isnan(x)])>0 else None,
        lambda x: np.quantile(x[~np.isnan(x)],0.90) if len(x[~np.isnan(x)])>0 else None
    ],
    [
        "count",
        "mean",
        "std",
        "median",
        "p10",
        "p25",
        "p75",
        "p90"
    ]
):
    named_aggs.append(pd.NamedAgg(n,f))


all_data_grouped = (all_data
    .groupby("year")[var_of_interest]
    .agg(named_aggs)
)

# quantiles of the layer counts, the multiplexity shares and relocation are not exported
# (too few distinct values); their counts, means and standard deviations are
problematic = \
    [c for c in all_data_grouped.columns if c[0].startswith("stop") and c[1] in ["median","p10","p25","p75","p90"]] +\
    [c for c in all_data_grouped.columns if c[0].startswith("start") and c[1] in ["median","p10","p25","p75","p90"]] +\
    [c for c in all_data_grouped.columns if c[0].startswith("exchange") and c[1] in ["median","p10","p25","p75","p90"]] +\
    [c for c in all_data_grouped.columns if (c[0].endswith("of_multiplex_ties") or c[0]=="change_gemeente") and c[1] in ["median","p10","p25","p75","p90"]]

all_data_grouped.drop(columns=problematic).to_excel(f"{output_folder}/all_vars_count_mean_std.xlsx")


# ## Number of years in sample (Fig. SI11)

# %%


num_years_in_sample = pd.DataFrame(all_data.groupby("label").count()[["year"]].value_counts().sort_index())
num_years_in_sample.reset_index(inplace=True)
num_years_in_sample.rename(columns={"year":"num_years_in_sample"},inplace=True)
num_years_in_sample.to_csv(f"{output_folder}/num_years_in_sample.csv",header=True,index=False)


# ## Closure by demographic group in 2011 and 2021 (Figs. SI12-SI13)

# %%


demographic_vars = [
    "age_group",
    "gender",
    "educ_level",
    "household_income_quartile",
    "is_migrant"
]

closure_vars = [
    "excess_closure",
    "log10_excess_closure",
    "clustering_coefficient"
]

with pd.ExcelWriter(f"{output_folder}/difference_table_closure_2011_2021.xlsx",mode="w") as p:
    for d in demographic_vars:
        table = \
            pd.concat([
            all_data[all_data["year"]==2011].groupby(d)[closure_vars].agg(["count","mean","std"]).rename(columns={c:f"{c}_2011" for c in closure_vars}),
            all_data[all_data["year"]==2021].groupby(d)[closure_vars].agg(["count","mean","std"]).rename(columns={c:f"{c}_2021" for c in closure_vars})
            ],
            axis=1)
        table.to_excel(p,sheet_name = table.index.name,index_label=table.index.name)


# ## Timeline clustering results (Fig. 3)

# %%


_ = copy("data/clustering_closure_results.csv",output_folder)
_ = copy("data/clustering_degree_results.csv",output_folder)
_ = copy("data/clustering_degree_closure_pivot.csv",output_folder)
