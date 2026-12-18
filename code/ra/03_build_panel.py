r"""
03_build_panel.py (runs inside the CBS Remote Access environment)

Builds the person-year panel of the 50k sample, 2010-2021: demographics, degree by
layer, number of layers, share of multiplex ties, clustering and excess closure,
spatial dispersion, and the year-to-year changes (layers started, stopped or
exchanged, relocation of the ego and of alters, changes in degree and closure).

Inputs
  data/sample_50k.csv, data/egonetworks_{year}_undirected.npz,
  data/excess_closure_{date}.csv, data/clustering_coefficient_{date}.csv,
  data/longitudinal_geo_egocentric_sample_50k.csv       from 01_build_ego_networks.py
  data/location_change_{year}_last_year.csv.gz           from 02_relocations.py
  G:\DataStorage\CPNN\edges_5layers\{year}\              node ids, active flags, layer codes
                                                        (doi:10.34894/Z3V5RS)
  G:\DataStorage\CPNN\node_attributes\{year}\nodes.csv.gz
                                                        gender, birth year, migrant generation,
                                                        missing parents (doi:10.34894/UAISZB)
  H:\Data Storage\Detailed\ODISSEI_portal_C\yearly_node_files\nodes_start_2009_end_2023_year_{year}.csv.gz
                                                        education, household income percentile
                                                        (doi:10.34894/UAISZB)

Outputs (data/)
  sample_size.csv                                       active persons of the sample per year
  panel_{date}.csv.gz                                   one row per active person-year: levels of
                                                        year t, levels of year t-1 (suffix _lag),
                                                        and changes from t-1 to t

Next: 04_trajectory_clustering.py
"""

# %%


import pandas as pd
import numpy as np

from scipy.sparse import load_npz

import polars as pl
from copy import deepcopy
import polars.selectors as cs
from scipy.sparse import csr_matrix
from time import time
from warnings import filterwarnings
filterwarnings("ignore")
import glob
from datetime import date

CPNN_NETWORKS = "G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\"  # 5-layer undirected network per year (doi:10.34894/Z3V5RS)
CPNN_NODE_ATTRIBUTES = "G:\\DataStorage\\CPNN\\node_attributes\\{year}\\nodes.csv.gz"  # node attributes per year (doi:10.34894/UAISZB)
RUN_DATE = f"{date.today():%Y_%m_%d}"  # date stamp of the panel file


# # 1 Data preparation

# %%


layer_names =  ["school","work","household","family","neighbor"]


# ## 1.1 Loading sample and egonetworks [t]

# read the ids of the 50k sample
# add ids (positions in large adjacency matrix)
# replicate the 50k lines for all years so that other data can be joined
sample_50k = pl.read_csv("data/sample_50k.csv",columns=["label"],has_header=True)
sample_50k_list = []
for year in range(2010,2022):
    nodes = pl.read_csv(CPNN_NETWORKS.format(year=year) + "nodes.csv.gz",columns=["label","id","active"])
    sample_50k_list.append(
        sample_50k\
            .with_columns(
                pl.lit(year).alias("year")
            )\
            .join(
                nodes,
                left_on="label",
                right_on="label"
            )
    )
all_data = pl.concat(
    sample_50k_list
)


# saving sample size (active people within the 50k sample)
(all_data
    .filter(pl.col("active"))
    .group_by(pl.col("year"))
    .agg(pl.col("label").len().alias("sample_size"))
    .sort(pl.col("year"))
    .write_csv("data/sample_size.csv")
)


# loading egonetworks of 50k sample for each year
# layer codes of the 5-layer network
egonetworks = {}
for year in range(2010,2022):
    egonetworks[year] = load_npz(f"data/egonetworks_{year}_undirected.npz")
# loading layer dict
layer_to_binary = pd.read_csv(CPNN_NETWORKS.format(year=2010) + "layers.csv").set_index("label")["binary"].to_dict()
# decimal representing all layers (with the sampled neighbors and institutional households excluded)
total_binnum = 0
for k,v in layer_to_binary.items():
    total_binnum+=v


# ## 1.2 Socio-demographics, indegree, ec [t]

# adding missing_mother, missing_father, gender, birth year, education level, education weights, migrant generation and household_income_percentile from latest metadata
ad_per_year = []
for year in range(2010,2022):
    print(year, end=", ")
    nodes = pl.read_csv(
        CPNN_NODE_ATTRIBUTES.format(year=year),  # missing_mother / missing_father from the parent-child links
        columns=["label","missing_mother","missing_father","gender","birth_year","migrant_generation"]
    ).with_columns(pl.col("label").cast(pl.Int64))
    temp = all_data.filter(pl.col("year")==year).join(nodes,how="left",on="label")
    education = pl.read_csv(f"H:\\Data Storage\\Detailed\\ODISSEI_portal_C\\yearly_node_files\\nodes_start_2009_end_2023_year_{year}.csv.gz",columns=["label","educ_level","educ_weight"]).with_columns(pl.col("label").cast(pl.Int64))
    temp = temp.join(education,how="left",on="label")
    if year >2010:
        income = pl.read_csv(f"H:\\Data Storage\\Detailed\\ODISSEI_portal_C\\yearly_node_files\\nodes_start_2009_end_2023_year_{year}.csv.gz",columns=["label","household_income_percentile"]).with_columns(pl.col("label").cast(pl.Int64),pl.col("household_income_percentile").cast(pl.Float64))
        temp = temp.join(income,how="left",on="label")
    
    if "household_income_percentile" not in temp.columns:
        temp = temp.with_columns(pl.lit(None).cast(pl.Float64).alias("household_income_percentile"))
    ad_per_year.append(temp)


# %%


all_data = pl.concat([ad_per_year[i].select(*[pl.col(c) for c in ad_per_year[0].columns]) for i in range(len(ad_per_year))])


# %%


all_data = all_data.to_pandas()


# %%


all_data["missing_parent"] = all_data["missing_mother"] + all_data["missing_father"]
print("Missing parent per year")
print(all_data[(pd.isnull(all_data["missing_parent"])|np.isnan(all_data["missing_parent"]))&all_data["active"]].groupby("year")["label"].count())


# %%


bins = [0,4,12,18,25,35,45,55,65,80,140]
# to account for the fact that the given year is 1st Jan, and that babies born on 1st Jan should have age 0
all_data["age"] =all_data["year"] - all_data["birth_year"] - 1
print(np.sum(all_data["age"]==-1))
all_data["age_group"] = all_data["age"].map(lambda x: np.digitize(x,bins))
all_data.loc[all_data["age_group"]>10,"age_group"] = None
all_data.loc[all_data["age_group"]<1,"age_group"] = None

print(all_data["age_group"].value_counts().sort_index())
print(all_data[(pd.isnull(all_data["age_group"])|np.isnan(all_data["age_group"]))&all_data["active"]].groupby("year")["label"].count())


# %%


bins = [0,26,51,76,101]
all_data["household_income_quartile"] = all_data["household_income_percentile"].map(lambda x: np.digitize(x,bins))
all_data.loc[all_data["household_income_quartile"]>4,"household_income_quartile"] = None
all_data.loc[all_data["household_income_quartile"]<1,"household_income_quartile"] = None

print(all_data["household_income_quartile"].value_counts().sort_index())
print(all_data[(pd.isnull(all_data["household_income_quartile"])|np.isnan(all_data["household_income_quartile"]))&all_data["active"]].groupby("year")["label"].count())


# %%


all_data = pl.DataFrame(all_data).with_columns(
        (pl.col("migrant_generation") == 1).cast(pl.Int8).alias("is_migrant")
).to_pandas()

print(all_data["migrant_generation"].value_counts().sort_index())
print(all_data[(pd.isnull(all_data["migrant_generation"])|np.isnan(all_data["migrant_generation"]))&all_data["active"]].groupby("year")["label"].count())


# %%


all_data["gender"]-=1
print(all_data["gender"].value_counts().sort_index())
print(all_data[(pd.isnull(all_data["gender"])|np.isnan(all_data["gender"]))&all_data["active"]].groupby("year")["label"].count())


# ## 1.3 Degree, multiplexity [t]

# %%


sample_50k = sample_50k.to_pandas()


# %%


def count_multiplexity(decimal):
    """
    Given an edge represented by a decimal integer,
    calculates the number of layers in the edge.
    """
    count = 0
    for layer, binnum in layer_to_binary.items():
        count += int((decimal & binnum) > 0)
    return count


# %%


res = []

for year in range(2010,2022):
    # loading egonetwork
    network = deepcopy(egonetworks[year])
    network_data = network.data
    # calculate degree by layer
    for layer,binnum in layer_to_binary.items():
        # filter network to given layer
        network.data = np.array((network_data & binnum) > 0, dtype="int")
        # degree in given layer
        total = np.array(network.sum(axis=1).T)[0]
        
        temp = sample_50k.copy() # getting all labels
        temp["year"] = year
        temp["degree"] = total
        temp["layer"] = layer

        res.append(temp)

    # number of alters, again, buurtgenoten and institutional housemates excluded
    network.data = np.array((network_data & total_binnum) > 0, dtype="int")
    total = np.array(network.sum(axis=1).T)[0]
    temp = sample_50k.copy()
    temp["year"] = year
    temp["degree"] = total
    temp["layer"] = "number_of_alters"
    res.append(temp)

    # number of multiplex edges - those with more than 2 edgetypes
    # again, buurtgenoten and institutional housemates excluded
    multiplexity_dict = {}
    # for each binary value, map to multiplexity, number of different layers an edge is part of
    for elem in np.unique(network_data & total_binnum):
        multiplexity_dict[elem] = count_multiplexity(elem)
    # create adjacency matrix by replacing binary with number of different layers if it's >1 (=multiplex tie)
    network.data = np.array([int(multiplexity_dict.get(n)>1) for n in network_data & total_binnum])
    total = np.array(network.sum(axis=1).T)[0]
    temp = sample_50k.copy()
    temp["year"] = year
    temp["degree"] = total
    temp["layer"] = "multiplex_ties"
    res.append(temp)

    
    # number of multiplex edges, family+household type excluded - those with more than 2 edgetypes
    # again, buurtgenoten and institutional housemates excluded
    network.data = np.array([int(multiplexity_dict.get(n)>1) for n in network_data & total_binnum])
    total = np.array(network.sum(axis=1).T)[0]
    # count number of FH overlaps
    network.data = np.array(((network_data & layer_to_binary["family"]) >0) & ((network_data & layer_to_binary["household"])>0), dtype="int")
    # subtract number of FH overlaps from previous total
    total = total - np.array(network.sum(axis=1).T)[0]
    temp = sample_50k.copy()
    temp["year"] = year
    temp["degree"] = total
    temp["layer"] = "multiplex_ties_wo_FH"
    res.append(temp)

# arranging the above calculations into a long dataframe
degree_df = pd.concat(res)\
    .pivot_table(
        index=["label","year"],
        columns="layer",
        values="degree"
    ).rename(
        columns={l:f"degree_{l}" for l in layer_to_binary}
    )
degree_df["degree_total"] = degree_df[[f"degree_{l}" for l in layer_to_binary]].sum(axis=1)
degree_df["work_sampled"] = (degree_df["degree_work"] >= 100).map(int)
degree_df.reset_index(inplace=True)
degree_df = pl.DataFrame(degree_df,schema={c:pl.Int32 if c!="label" else pl.Int64 for c in degree_df.columns})\
    .with_columns(
            pl.sum_horizontal((pl.col(f"degree_{layer}")>0).cast(pl.Int8) for layer in layer_names).alias("num_layers"),
            (pl.col("multiplex_ties_wo_FH") / pl.col("number_of_alters")).alias("share_of_multiplex_ties")
    )\
    .with_columns(pl.col("share_of_multiplex_ties").fill_nan(0).fill_null(0))


# %%


all_data = pl.DataFrame(all_data).join(degree_df,how="left",on=["label","year"])


# ## 1.3 Excess closure recalculated [t]

# %%


excess_closure = pl.read_csv(sorted(glob.glob("data/excess_closure_20*.csv"))[-1]).melt(id_vars="label",variable_name="year",value_name="excess_closure").with_columns(pl.col("year").cast(pl.Int64))  # latest run of 01_build_ego_networks.py
clustering_coefficient = pl.read_csv(sorted(glob.glob("data/clustering_coefficient_20*.csv"))[-1]).melt(id_vars="label",variable_name="year",value_name="clustering_coefficient").with_columns(pl.col("year").cast(pl.Int64))  # latest run of 01_build_ego_networks.py


# %%


all_data = pl.DataFrame(all_data).join(excess_closure,on=["label","year"],how="left").join(clustering_coefficient,on=["label","year"],how="left")


# %%


all_data = all_data.to_pandas()
all_data["log10_excess_closure"] = np.log10(all_data["excess_closure"])
all_data.loc[(np.isinf(all_data["log10_excess_closure"]))|(all_data["log10_excess_closure"]==np.nan),"log10_excess_closure"] = None


# ## 1.4 Geographical dispersion [t]

# %%


location_data = pl.read_csv("data/longitudinal_geo_egocentric_sample_50k.csv")\
    .filter(pl.col("edgetype")=="total")\
    .select(pl.exclude("edgetype","count"))\
    .rename({"source":"label"})

all_data = pl.DataFrame(all_data).join(location_data,how="left",on=["year","label"])


# ## 1.5 Layer start, stop, exchange [t-1, t], helper dataframe

# %%


all_data = all_data.to_pandas()

# calculations for active / passive rewiring strategies
alter_changes = []

for year in range(2011,2022):
    # new network
    network_new = deepcopy(egonetworks[year])
    network_new_data = network_new.data
    # old network
    network_old = deepcopy(egonetworks[year-1])
    network_old_data = network_old.data

    # only including people active in both years (so that it makes sense to compare)
    active_old = all_data[(all_data["year"]==(year-1))]["active"].values
    active_new = all_data[(all_data["year"]==(year))]["active"].values

    for layer,binnum in layer_to_binary.items():
        # layerwise egonetworks
        network_new.data = np.array((network_new_data & binnum) > 0, dtype="int")
        network_old.data = np.array((network_old_data & binnum) > 0, dtype="int")

        # is there a difference in the alters?
        difference = 2*network_new - network_old
        
        # the 50k sample
        total_old = np.array(network_old.sum(axis=1).T)[0]
        total_new = np.array(network_new.sum(axis=1).T)[0]
        gain = np.array((difference == 2).sum(axis=1).T)[0]
        loss = np.array((difference == -1).sum(axis=1).T)[0]
        same = np.array((difference == 1).sum(axis=1).T)[0]

        # only store any changes if the person was active both the year and the year before
        for count, name in zip([gain, loss, same, total_old, total_new],["gain", "loss", "same", "total_old", "total_new"]):
            alter_changes.extend([(year,p,c,name, layer) for p,c in zip(sample_50k["label"][active_old&active_new],count[active_old&active_new])])

    # full egonetworks
    network_new.data = np.array((network_new_data & total_binnum) > 0, dtype="int")
    network_old.data = np.array((network_old_data & total_binnum) > 0, dtype="int")

    # is there a difference in the alters?
    difference = 2*network_new - network_old
    
    # the 50k sample
    total_old = np.array(network_old.sum(axis=1).T)[0]
    total_new = np.array(network_new.sum(axis=1).T)[0]
    gain = np.array((difference == 2).sum(axis=1).T)[0]
    loss = np.array((difference == -1).sum(axis=1).T)[0]
    same = np.array((difference == 1).sum(axis=1).T)[0]

    # only including people active in both years (so that it makes sense to compare)
    active_old = all_data[(all_data["year"]==(year-1))]["active"].values
    active_new = all_data[(all_data["year"]==(year))]["active"].values

    # only store any changes if the person was active both the year and the year before
    for count, name in zip([gain, loss, same, total_old, total_new],["gain", "loss", "same", "total_old", "total_new"]):
        alter_changes.extend([(year,p,c,name, "total") for p,c in zip(sample_50k["label"][active_old&active_new],count[active_old&active_new])])

alter_changes = pd.DataFrame(alter_changes,columns=["year","label","count","change_type","layer"])

all_data = pl.DataFrame(all_data)


# ## 1.6 Egos moving house, move distance [t-1,t]

# uniting the yearly data of whether people moved the last year
# only have move_distance > 0 if the change is not due to relabelling
move_house = []
for year in range(2011,2022):
    df = pl.read_csv(f"data/location_change_{year}_last_year.csv.gz")
    l = pl.DataFrame(dict(label=sample_50k["label"].values))
    move_house.append(
        df\
            .join(l,on="label")\
            .filter(pl.col("active")&pl.col("active_old"))\
            .with_columns(
                pl.lit(year).alias("year"),
                *[(pl.col(f"change_{level}")*pl.col("change_address_id")).alias(f"change_{level}") for level in ["gemeente","wijk","buurt"]],
                (pl.col("move_distance")*pl.col("change_address_id")).fill_null(0).alias("move_distance")
            )\
            .select(
                pl.col("label"),
                pl.col("year"),
                *[pl.col(f"change_{level}") for level in ["gemeente","wijk","buurt"]],
                pl.col("move_distance")
            )\
            .select(
                pl.exclude(["active","active_old"])
            )
    )
move_house = pl.concat(move_house)
print(move_house.shape)
print(move_house.head())


# ## 1.6 Alter / layer changes combined with house moves

# only include neighborhood changes if people moved house, otherwise, it's a sampling change
# add false column layer="neighbor" to be able to join later on
temp = []
for year in range(2011,2022):
    df = pl.read_csv(f"data/location_change_{year}_last_year.csv.gz",columns=["label","change_address_id","change_gemeente"]).drop_nulls()
    l = pl.DataFrame(dict(label=sample_50k["label"].values))
    temp.append(df.join(l,on="label").with_columns(
        pl.col("change_address_id").cast(pl.Boolean).alias("change_address_id"),
        pl.col("change_gemeente").cast(pl.Boolean).alias("change_gemeente"),
        pl.lit(year).alias("year"),
        pl.lit("neighbor").alias("layer")
        ).filter(pl.col("change_address_id")|pl.col("change_gemeente"))
    )
temp = pl.concat(temp)

# create a transformed dataframe out of the above data
alter_changes_label = alter_changes.pivot_table(index=["year","label","layer"],columns="change_type",values="count")
alter_changes_label["change_label"] = ''
# activate a new layer - no connections the previous year, some connections the next year
m = (alter_changes_label["total_old"] == 0) & (alter_changes_label["gain"] > 0)
alter_changes_label.loc[m,"change_label"] = "start"
# stop an existing layer - some connections the previous year, no connections the next year
m = (alter_changes_label["loss"] > 0) & (alter_changes_label["total_new"] == 0)
alter_changes_label.loc[m,"change_label"] = "stop"
# exchange an existing layer - some connections both years, but less than 20% overlap between the two years
m = (alter_changes_label["total_old"] > 0) & (alter_changes_label["same"] < 0.2) & (alter_changes_label["total_new"] >0)
alter_changes_label.loc[m,"change_label"] = "exchange"

alter_changes_label = alter_changes_label[alter_changes_label["change_label"]!=""]
alter_changes_label = alter_changes_label.reset_index()

m1 = alter_changes_label["layer"]=="neighbor"

# for every layer except for the neighbor, create dataframe
acl1 = alter_changes_label[~m1]
acl1 = pl.DataFrame({c:acl1[c].values for c in acl1.columns})
# for the neighbor layer, apply the filtering based on whether there was an actual address change
acl2 = alter_changes_label[m1]
acl2 = pl.DataFrame({c:acl2[c].values for c in acl2.columns})
acl2 = acl2\
.join(
    temp\
        .filter(pl.col("change_address_id"))\
        .with_columns(
            pl.col("year").cast(pl.Int64)
        ),
    on=["label","year","layer"])\
.select(
    pl.exclude(["change_address_id","change_gemeente"])
)

alter_changes_label = pl.concat([acl1,acl2])


# %%


alter_changes_label_pivot = alter_changes_label.pivot(index=["label","year","layer"],on=["change_label"],values="gain",aggregate_function=pl.len()).fill_null(0)


# %%


alter_changes_label_pivot = alter_changes_label_pivot.pivot(index=["label","year"],on="layer")\
            .fill_null(0)\
            .with_columns(
                pl.sum_horizontal(cs.starts_with(f"{change_type}_")).alias(f"{change_type}_layer_count") for change_type in ["stop","start","exchange"]
            )


# ## 1.7 Alters moving house/buurt/wijk/gemeente [t-1,t]

# calculations for active / passive rewiring strategies
header = ["alter_move_house", "alter_move_buurt", "alter_move_wijk", "alter_move_gemeente"]

# storage for yearly dataframes, to be concatenated later
alter_moves = []

for year in range(2011,2022):
    tic = time()
    # storage for layerwise results within this year, to be concatenated later
    layer_df = []
    print("===========================\n YEAR: ",year)
    print("===========================",year)
    print("\tLAYER:  all layers")

    # full egonetwork of 50k sample, excluding buurt neighbors
    network = load_npz(fr"data\egonetworks_{year}_undirected.npz")
    # storing full binary matrix elements for futher use
    network_data  = network.data

    # loading data on whether people moved house / gemeente etc. the previous year
    temp_move_house = pl.read_csv(f"data/location_change_{year}_last_year.csv.gz",columns=["id","change_address_id","change_buurt","change_wijk","change_gemeente"]).drop_nulls()
    temp_move_house = pl.DataFrame({"id":range(network.shape[1])}).join(temp_move_house,how="left",on="id").fill_null(0)
    # create matrix from move data to prepare matrix dot product with egonetworks
    temp_move_house = csr_matrix(temp_move_house.select(pl.exclude("id")))

    # we could do this only for the 50k sample!
    # selecting meaningful edges
    network.data = network_data & total_binnum
    # counting number of alters moving, creating dataframe from results
    alter_move_house = pl.DataFrame(np.array(csr_matrix(network > 0,dtype="int").dot(temp_move_house).todense()))\
        .rename(dict({"column_"+str(k):v for k,v in enumerate(header)}))\
        .with_columns(pl.lit(year).alias("year"),pl.lit("all_layers").alias("layer"))
    # adding identifiers
    alter_move_house.insert_column(0,pl.Series("label",sample_50k["label"].values))
    # adding dataframe to list of results
    layer_df.append(alter_move_house)

    # repeating per layer
    for layer,binnum in layer_to_binary.items():
        print("\tLAYER: ",layer)
        # filtering to layerwise egonetworks
        network.data = np.array((network_data & binnum) > 0, dtype="int")
        # counting number of alters moving in selected layer, creating dataframe from results
        alter_move_house = pl.DataFrame(np.array(csr_matrix(network > 0,dtype="int").dot(temp_move_house).todense()))\
            .rename(dict({"column_"+str(k):v for k,v in enumerate(header)}))\
            .with_columns(pl.lit(year).alias("year"),pl.lit(layer).alias("layer"))
        alter_move_house.insert_column(0,pl.Series("label",sample_50k["label"].values))
        # adding dataframe to list of results
        layer_df.append(alter_move_house)
    
    # concatenating layerwise results
    layer_df = pl.concat(layer_df)
    # appending to storage
    alter_moves.append(layer_df)
    toc = time()
    print(f"\tFinished in {toc-tic:.2f}s.")
    tic = toc

# concatenating yearly results
alter_moves = pl.concat(alter_moves)


# ## 1.8 Degree and excess closure changes [t-1,t]

# %%


selection = ["label","year","degree_total","excess_closure","clustering_coefficient","num_layers","active",
             "work_sampled","share_of_multiplex_ties",*[f"degree_{l}" for l in layer_names]]

"""
Calculating changes in degree and excess closure in
    - absolute terms
    - relative terms
replacing infs with missing values when the old value was 0.
"""

temp = pl.DataFrame(all_data)\
    .select(pl.col("label","year","active","excess_closure","clustering_coefficient",
                   "degree_total","work_sampled","share_of_multiplex_ties","num_layers",*[f"degree_{l}" for l in layer_names]))\
    .select(pl.col(selection))

change_egonetwork = temp\
    .join(
        temp\
            .with_columns(pl.col("year")+1)
        ,on=["label","year"],suffix="_old")\
    .filter(pl.col("active")&pl.col("active_old"))\
    .select(~cs.starts_with("active"))\
    .with_columns(
        (pl.col("degree_total") - pl.col("degree_total_old")).alias("delta_degree"),
        *[(pl.col(f"degree_{l}") - pl.col(f"degree_{l}_old")).alias(f"delta_degree_{l}") for l in layer_names],
        (pl.col("clustering_coefficient") - pl.col("clustering_coefficient_old")).alias("delta_clustering_coefficient"),
        (pl.col("excess_closure") - pl.col("excess_closure_old")).alias("delta_excess_closure"),
        (pl.col("num_layers") - pl.col("num_layers_old")).alias("delta_num_layers")
    )\
    .with_columns(
        (pl.col("delta_degree")/pl.col("degree_total_old")).replace([np.inf,-np.inf],None).alias("delta_degree_perc"),
        (pl.col("delta_clustering_coefficient")/pl.col("clustering_coefficient_old")).replace([np.inf,-np.inf],None).alias("delta_clustering_coefficient_perc"),
        (pl.col("delta_excess_closure")/pl.col("excess_closure_old")).replace([np.inf,-np.inf],None).alias("delta_excess_closure_perc"),
        (pl.col("share_of_multiplex_ties") - pl.col("share_of_multiplex_ties_old")).replace([np.inf,-np.inf],None).alias("delta_share_of_multiplex_ties"),
        ((pl.col("work_sampled")+pl.col("work_sampled_old"))==0).cast(pl.Int8).alias("both_work_nonsampled")
    )\
    .select(
        (~cs.starts_with("degree"))&(~cs.starts_with("clustering"))&(~cs.starts_with("excess"))&(~cs.starts_with("work")&~cs.starts_with("share")&~cs.starts_with("num"))
    )\
    .filter((pl.col("year")>2010))


print(change_egonetwork.shape)


# ## 1.10 Change in geographical dispersion [t-1,t]

# %%


change_location_data = location_data\
    .join(
        location_data\
            .with_columns(pl.col("year")+1)
        ,on=["label","year"],suffix="_old")\
    .select(~cs.starts_with("active"))\
    .with_columns(
        *[(pl.col(c) - pl.col(f"{c}_old")).alias(f"delta_{c}") for c in location_data.columns if c not in ["label","year"]],
        *[((pl.col(c) - pl.col(f"{c}_old"))/pl.col(f"{c}_old")).alias(f"delta_{c}_perc") for c in location_data.columns if c not in ["label","year"]]
    )\
    .select(cs.contains("delta")|cs.contains("year")|cs.contains("label"))


# # 2 Joining change variables

# static data has already been joined together
# now we add +1 to year so that static [t-1] is paired to changes [t-1,t], which are stored at [t] in each of the change dataframes
all_data = all_data\
    .join(
        alter_moves\
            .filter(pl.col("layer")=="all_layers")\
            .rename({c:c+"_all_layers" for c in alter_moves.columns if "alter" in c})\
            .select(pl.exclude("layer")),
        on=["label","year"],
        how="left"
    )\
    .join(
        alter_changes_label_pivot,
        how="left",
        on=["label","year"]
    )\
    .with_columns(
        (pl.col("alter_move_gemeente_all_layers") / pl.col("degree_total")).alias("share_move_gemeente_all_layers"),
        *[
            pl.when(pl.col("active")&pl.col(c).is_null()).then(0).otherwise(pl.col(c)).alias(c) for c in alter_changes_label_pivot.columns
        ]
    )\
    .select(
        ~cs.starts_with("alter_")
    )\
    .select(
        pl.exclude(
            'household_income',
            'household_income_percentile',
            'individual_income_gross',
            'individual_income_percentile',
            'socioeconomic_situation',
            'id',
            "index",
            "migrant_generation",
            "birth_year",
            "start_total",
            "stop_total",
            "exchange_total"
        )
    )


# %%


all_data = all_data\
.join(
        move_house,
        on=["label","year"],
        how="left"
    )


# %%


all_data = all_data.join(
        change_egonetwork,
        on=["label","year"],
        how="left"
    )
all_data = all_data.join(
        change_location_data,
        on=["label","year"],
        how="left"
    )
all_data = all_data\
    .with_columns(
        (1-pl.col("avg_same_gemeente")).alias("avg_different_gemeente"),
        -pl.col("delta_avg_same_gemeente").alias("delta_avg_different_gemeente"),
    )\
    .filter(pl.col("active"))\
    .select(pl.exclude("active"))


# # 3 Level variables of the previous year [t-1]
# 
# Each row holds the levels of year t and the changes from t-1 to t. The regressions
# relate the changes to the levels at the start of the interval, so the levels of
# year t-1 are added to the row of year t with the suffix `_lag`. They are missing
# if the person was not active in t-1.

# %%


LEVEL_VARIABLES = ["degree_total", "excess_closure", "log10_excess_closure",
                   "num_layers", "share_of_multiplex_ties", "avg_same_gemeente"]
previous_year = all_data\
    .select(pl.col("label", "year", *LEVEL_VARIABLES))\
    .with_columns(pl.col("year") + 1)\
    .rename({c: f"{c}_lag" for c in LEVEL_VARIABLES})
all_data = all_data.join(previous_year, on=["label", "year"], how="left")


# # 4 Save

# %%


all_data.write_csv(f"data\\panel_{RUN_DATE}.csv",include_header=True)


# %%


get_ipython().system(f'gzip -f data/panel_{RUN_DATE}.csv')
