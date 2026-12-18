#!/usr/bin/env python
# coding: utf-8

# This notebook goes through all of the previous notebook's outputs (01-06), and collects the necessary pieces in correct format into an output folder.

# In[3]:


import pandas as pd
import numpy as np
import os
from shutil import copy
import glob                    # RR2: find the latest date-stamped files
from datetime import date      # RR2: dated output folder
import numpy as np
from warnings import filterwarnings
filterwarnings('ignore')

layers = ["school","work","family","neighbor","household"]

output_folder = f"output_{date.today():%Y_%m_%d}"  # RR2: dated output folder

if not os.path.exists(output_folder):
    os.mkdir(output_folder)


# ## Global properties (Figure 1, SI)
# 
# From the notebook `01_data_network_cloure_geo_prep.ipynb`.

# In[ ]:


_ = copy(sorted(glob.glob("data/global_properties_20*.csv"))[-1],f"{output_folder}/global_properties.csv")  # RR2: Table SI1 from code/01 (CPNN)


# ## Distributions from 50k sample for regression variables (SI)
# 
# From the `03_panel_database.ipynb`.

# In[5]:


all_data = pd.read_csv(sorted(glob.glob("data/all_data_lagvars_t_*.csv.gz"))[-1])  # RR2: panel from code/03
# with pd.option_context('display.max_rows',999):
#     display(all_data.head(2).T)


# In[44]:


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
        # display(filtered_data[[var,f"{var}_trunc"]].head())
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


# In[ ]:


# sample sizes
sample_sizes = pd.concat([
    pd.read_csv("data/sample_size.csv",index_col=0),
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
display(sample_sizes)
sample_sizes.to_csv(f"{output_folder}/sample_sizes.csv",header=True,index=False)  # RR2: fixed "}}" typo in the path


# In[46]:


distribution_output_collection = []
# demographic variables
for var in ["gender","age_group","is_migrant","educ_level","household_income_quartile"]:
    distr = get_yearly_distr(var,is_categorical=True)
    # display(distr)
    distribution_output_collection.append(distr)
# other model variables
distr = get_yearly_distr("degree_total",0,480,10,0,is_categorical=False).fillna(0)
distribution_output_collection.append(distr)
distr = get_yearly_distr("num_layers")
distribution_output_collection.append(distr)
distr = get_yearly_distr("clustering_coefficient",0.1,1,0.05,2,is_categorical=False)
distribution_output_collection.append(distr)
distr = get_yearly_distr("excess_closure",0.025,1,0.025,3,is_categorical=False)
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


# In[ ]:


# writing each distribution into a different sheet in the same excel file
with pd.ExcelWriter(f"{output_folder}/01_distributions.xlsx",mode="w") as p:
    for table in distribution_output_collection:
        sheet_name = table.columns.name
        if sheet_name[-6:]=="_trunc":
            sheet_name = sheet_name[:-6]
        table.to_excel(p,sheet_name = sheet_name,index_label=sheet_name)


# ## Correlation table (SI)
# 

# In[23]:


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


# In[24]:


all_data[var_of_interest].corr().to_excel(f"{output_folder}/correlation_table.xlsx")


# ## Averages (and standard deviations) per year (Figure 1)

# In[33]:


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

problematic = \
    [c for c in all_data_grouped.columns if c[0].startswith("stop") and c[1] in ["median","p10","p25","p75","p90"]] +\
    [c for c in all_data_grouped.columns if c[0].startswith("start") and c[1] in ["median","p10","p25","p75","p90"]] +\
    [c for c in all_data_grouped.columns if c[0].startswith("exchange") and c[1] in ["median","p10","p25","p75","p90"]] +\
    [c for c in all_data_grouped.columns if c[0].endswith("of_multiplex_ties") or c[0]=="change_gemeente" and c[1] in ["median","p10","p25","p75","p90"]]

all_data_grouped.drop(columns=problematic).to_excel(f"{output_folder}/all_vars_count_mean_std.xlsx")


# ## Number of years in sample

# In[17]:


num_years_in_sample = pd.DataFrame(all_data.groupby("label").count()[["year"]].value_counts().sort_index())
num_years_in_sample.reset_index(inplace=True)
num_years_in_sample.rename(columns={"year":"num_years_in_sample"},inplace=True)
num_years_in_sample.to_csv(f"{output_folder}/num_years_in_sample.csv",header=True,index=False)
display(num_years_in_sample)


# ## Shifts for different population groups in 10 years (Figure 1)

# In[ ]:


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


# ## Timeline clustering results (Figure 2)

# In[116]:


_ = copy("data/clustering_closure_results.csv",output_folder)  # RR2: dated output folder
_ = copy("data/clustering_degree_results.csv",output_folder)  # RR2
_ = copy("data/clustering_degree_closure_pivot.csv",output_folder)  # RR2


# ## Population vs individual contributions results (Figure 3)

# In[ ]:


_ = copy("data/population_vs_individual.csv",f"{output_folder}")
_ = copy("data/population_vs_individual_detailed_tables.xlsx",f"{output_folder}")


# ## Regression results (Table 1, SI)

# In[39]:


_ = copy("data/model_results_df.xlsx","output_control_2025_10_21/")


# ## Proportion of missing family links

# In[ ]:




