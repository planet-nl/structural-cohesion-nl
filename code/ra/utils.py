import polars as pl
import statsmodels as sm
import pandas as pd
import numpy as np
import linearmodels

import statsmodels.api as sm
import statsmodels.formula.api as smf
from warnings import filterwarnings
filterwarnings('ignore')
import polars.selectors as cs
pd.set_option('display.max_rows',500)

from statsmodels.stats.oaxaca import OaxacaBlinder
import glob                   # RR2: find the latest panel file
from datetime import date     # RR2: dated output folder
OUT = f"output_{date.today():%Y_%m_%d}/"  # RR2: dated output folder (used by 08 and 09)
import os; os.makedirs(OUT, exist_ok=True)  # RR2


all_data_original = pd.read_csv(sorted(glob.glob("data/all_data_lagvars_t_*.csv.gz"))[-1],index_col=None,header=0)  # RR2: panel from code/03
all_data = all_data_original.copy()
# all_data = all_data_original[all_data_original["year"]>2011].copy()
layers = ["school","work","family","neighbor","household"]

# trying to fill up the education level variable, but it's very problematic
def clean_education(row):
    if row["age"]<13 and np.isnan(row["educ_level"]):
        return 4 # 4 = too young to have this filled
    elif np.isnan(row["educ_level"]):
        return 5 # 5 = missing data
    else:
        return row["educ_level"]
    
# adding age_group dummies
# adding educ_level dummies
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

class Models:
    '''
    Small class logically grouping multiple OLS models. It stores the model strings, fit results,
    and has a small function to display the regression table colored according to p-values.
    '''
    def __init__(self, name, data):
        self.model_dict = {}
        self.name = name
        # for panel data, first index is entity and second index is time
        self.data = data.set_index(["label","year"])

        self.model_counter = 1
        self.rename = {
            "degree_total" : "degree [t-1]",
            "clustering_coefficient" : "clustering_coefficient",
            "log10_excess_closure" : "log10 closure [t-1]",
            "excess_closure" : "closure [t-1]",
            "num_layers" : "num layers [t-1]",
            "delta_num_layers" : "delta num layers [t-1,t]",
            "stop_layer_count" : "stop layers [t-1,t]",
            "start_layer_count" : "start layers [t-1,t]",
            "exchange_layer_count" : "exchange layers [t-1,t]",
            "change_gemeente" : "ego change gemeente [t-1,t]",
            "share_move_gemeente_all_layers" : "alter percentage change gemeente [t-1,t]",
            "move_distance" : "ego change location distance [t-1,t]",
            "delta_excess_closure_perc" : "delta excess closure % [t-1,t]",
            "delta_degree_perc" : "delta degree % [t-1,t]",
            "avg_d" : "alter average distance [t-1]",
            "delta_avg_d_perc" : "alter delta average distance percentage [t-1,t]",
            "avg_same_gemeente" : "alter percentage same gemeente [t-1]",
            "delta_avg_same_gemeente" : "alter delta percentage same gemeente [t-1,t]",
            "share_of_multiplex_ties" : "share of multiplex ties [t-1]",
            "delta_share_of_multiplex_ties" : "delta share of multiplex ties [t-1,t]",
            'C(num_layers)[T.1.0]' : "num_layers = 1",
            'C(num_layers)[T.2.0]' : "num_layers = 2",
            'C(num_layers)[T.3.0]' : "num_layers = 3",
            'C(num_layers)[T.4.0]' : "num_layers = 0",
            'C(num_layers)[T.5.0]' : "num_layers = 5",
            'C(age_group)[T.1.0]' : "age  4- 5",
            'C(age_group)[T.10.0]': "age 66-89",
            'C(age_group)[T.11.0]': "age 90-  ",
            'C(age_group)[T.2.0]' : "age  6-11",
            'C(age_group)[T.3.0]' : "age 12-13",
            'C(age_group)[T.4.0]' : "age 14-15",
            'C(age_group)[T.5.0]' : "age 16-17",
            'C(age_group)[T.6.0]' : "age 19-25",
            'C(age_group)[T.7.0]' : "age 26-39",
            'C(age_group)[T.8.0]' : "age 40-62",
            'C(age_group)[T.9.0]' : "age 63-66",
            'C(household_income_quartile)[T.2.0]': "income Q2",
            'C(household_income_quartile)[T.3.0]': "income Q3",
            'C(household_income_quartile)[T.4.0]': "income Q4",
            "is_migrant[T.1.0]" : "migrant",
            **{f"start_{layer}":f"start_{layer} [t-1,t]" for layer in layers},
            **{f"stop_{layer}":f"stop_{layer} [t-1,t]" for layer in layers}
        }

    def add_model(self,model_string):
        self.model_dict[f"model_{self.model_counter}"] = model_string + " + EntityEffects + TimeEffects"
        self.model_counter += 1

    def fit_all(self):
        self.n_entities = len(self.data.reset_index()["label"].unique())
        # print(self.model_dict)
        self.result_dict = {
            k : linearmodels.PanelOLS.from_formula(
                self.model_dict[k], 
                self.data, 
                check_rank=False,
                drop_absorbed=True
            ).fit(
                cov_type="clustered",
                cluster_entity=True,
            )
            for k in self.model_dict
        }


    def fit_nonsampled_work(self):
        self.n_entities = len(self.data[self.data["both_work_nonsampled"].map(bool)].reset_index()["label"].unique())
        self.result_dict = {
            k : linearmodels.PanelOLS.from_formula(
                self.model_dict[k], 
                self.data[self.data["both_work_nonsampled"].map(bool)],
                check_rank=False,
                drop_absorbed=True

            ).fit(
                cov_type="clustered", 
                cluster_entity=True,
            )
            for k in self.model_dict
        }
        self.name += "_nonsampled_work"


    def _get_result_df(self,res):
        summary_df = pd.DataFrame({
            'Coef.' : res.params,
            'Std. error' : res.std_errors,
            't-value' : res.tstats,
            'P>|t|' : res.pvalues,
            "[0.025" : res.conf_int()['lower'],
            "0.975]" : res.conf_int()['upper'],
            "time_info" : res.time_info,
            "entity_info" : res.entity_info
        })

        return summary_df

    def display_output(self, display_table=False):
        dfs = []
        r2s = []
        numobs = []
        for m,r in self.result_dict.items():
            t = self._get_result_df(r)
            r2s.append(r.rsquared_within)
            numobs.append(r.nobs)
            t["model"] = m
            dfs.append(t)

        coefs = pd.concat(dfs).reset_index().pivot_table(index="index",columns="model",values="Coef.")
        pval = pd.concat(dfs).reset_index().pivot_table(index="index",columns="model",values="P>|t|")
        ci_lower =  pd.concat(dfs).reset_index().pivot_table(index="index",columns="model",values="[0.025")
        ci_upper =  pd.concat(dfs).reset_index().pivot_table(index="index",columns="model",values="0.975]")
        std_err = pd.concat(dfs).reset_index().pivot_table(index="index",columns="model",values="Std. error")

        def color_cell(val):
            if val < 0.001:
                return "color : red"
            elif val < 0.01:
                return "color : orange"
            elif val < 0.1:
                return "color : yellow"
            else:
                return None

        var_of_interest = [
            'delta_degree_perc','degree_total', 'log10_excess_closure', 'clustering_coefficient',
            'delta_num_layers', 'num_layers' ,'stop_layer_count', 'start_layer_count',  'exchange_layer_count',
            *[f"start_{layer}" for layer in layers],
            *[f"stop_{layer}" for layer in layers],
            'change_gemeente', 
            'share_move_gemeente_all_layers',
            'avg_d', 
            'avg_same_gemeente', 
            'delta_avg_same_gemeente',
            'share_of_multiplex_ties',
            'delta_share_of_multiplex_ties',
            *[f"degree_{l}" for l in layers],
            *[f"delta_degree_{l}" for l in layers]
        ]

        controls = [
        ]

        model_order = list(self.model_dict.keys())

        var_of_interest = [v for v in var_of_interest if v in coefs.index]
        coeff_df = coefs.loc[[*var_of_interest,*controls]][model_order]
        coeff_df.rename(self.rename,axis=0,inplace=True)
        coeff_df.loc["r2"] = r2s
        coeff_df.loc["N"] = numobs
        coeff_df.loc["N_entities"] = self.n_entities
        if display_table:
            display(coeff_df.style.apply(lambda x: pval.loc[[*var_of_interest,*controls]][model_order].rename(self.rename,axis=0).map(color_cell),axis=None).format('{:.3f}',na_rep=''))

        coeff_df = coeff_df.melt(ignore_index=False).rename(columns={"value":"coeff"}).reset_index().set_index(["index","model"])

        pval_df = pval.loc[[*var_of_interest,*controls]][model_order]
        pval_df.rename(self.rename,axis=0,inplace=True)
        pval_df = pval_df.melt(ignore_index=False).rename(columns={"value":"pval"}).reset_index().set_index(["index","model"])

        ci_lower_df = ci_lower.loc[[*var_of_interest,*controls]][model_order]
        ci_lower_df.rename(self.rename,axis=0,inplace=True)
        ci_lower_df = ci_lower_df.melt(ignore_index=False).rename(columns={"value":"ci_lower"}).reset_index().set_index(["index","model"])

        ci_upper_df = ci_upper.loc[[*var_of_interest,*controls]][model_order]
        ci_upper_df.rename(self.rename,axis=0,inplace=True)
        ci_upper_df = ci_upper_df.melt(ignore_index=False).rename(columns={"value":"ci_upper"}).reset_index().set_index(["index","model"])

        # std_err_df = std_err.loc[[*var_of_interest,*controls]][model_order]
        # std_err_df.rename(self.rename,axis=0,inplace=True)
        # std_err_df.melt(ignore_index=False).rename(columns={"value":"ci_upper"}).reset_index().set_index(["index","model"])

        model_result_df  = coeff_df.join(pval_df).join(ci_lower_df).join(ci_upper_df).reset_index()
        model_result_df["table"] = self.name
        model_result_df["dependent_variable"] = self.model_dict[list(self.model_dict.keys())[0]].split("~")[0].strip(" ")

        return model_result_df


dependent_var = "delta_excess_closure_perc"
structural_vars = "delta_degree_perc + degree_total + log10_excess_closure + num_layers + delta_num_layers"
layer_change_vars = ["stop_layer_count","start_layer_count","exchange_layer_count"]
demographic_vars = [
    "C(age_group)",
    "C(household_income_quartile)",
    "is_migrant",
    "C(educ_level)"
]
ego_internal_migration_vars = "change_gemeente"
# move distance
alter_internal_migration_vars = "share_move_gemeente_all_layers"
additional_vars = ["avg_same_gemeente","delta_avg_same_gemeente"]
multiplex_vars = "share_of_multiplex_ties + delta_share_of_multiplex_ties"



def generate_output_collection(
        collection_name = "custom_regression",
        input_data =  all_data,
        dependent_var = "delta_excess_closure_perc",
        structural_vars = "delta_degree_perc + degree_total + log10_excess_closure + num_layers + delta_num_layers",
        control_vars = ""
):

    models_output = Models(collection_name, data = input_data)

    model_strings = [
        f"{dependent_var} ~ {structural_vars}",
        f"{dependent_var} ~ {structural_vars} + {multiplex_vars}",
        f"{dependent_var} ~ {structural_vars} + {ego_internal_migration_vars} + {alter_internal_migration_vars}",
        f"{dependent_var} ~ {structural_vars} + {' + '.join(additional_vars)}",
        f"{dependent_var} ~ {structural_vars} + {ego_internal_migration_vars} + {alter_internal_migration_vars} + {' + '.join(additional_vars)} + {multiplex_vars}"
    ]

    for s in model_strings:
        models_output.add_model(s + control_vars)

    return models_output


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
            "ob_singe_unexplained" : ob_single["unexplained"],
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
