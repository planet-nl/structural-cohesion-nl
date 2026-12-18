#!/usr/bin/env python
# coding: utf-8

# ## Loading libraries

# In[3]:


import polars as pl
import polars.selectors as cs

import pandas as pd
import numpy as np
import geopandas as gpd

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from copy import deepcopy
from ast import literal_eval

import gc
from time import time
import json
import glob                                   # RR2: find the latest date-stamped file
from datetime import date                     # RR2: date stamp for files written to data/

CPNN_NETWORKS = "G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\"  # RR2: 5-layer networks, by-partnership kin excluded
RUN_DATE = f"{date.today():%Y_%m_%d}"                                     # RR2


from mlnlib.mln import MultiLayerNetwork
from scipy.sparse.csgraph import connected_components
from scipy.sparse import save_npz, csr_matrix, load_npz
from sklearn.cluster import KMeans

from warnings import filterwarnings
filterwarnings("ignore")


# ## Preparing layer dataframes and helper variables
# 
# Preparing layer dataframe for aggregation by 5 big edgetypes (family, school, household, neighbor, work). The original network has very detailed edge types.
# 
# 1. We load the detailed layer CSV data.
# 2. Group by `group` and sum up binary representation.
# 3. Omit sampled buurt neighbors from neighbor group binary representation.
# 4. Excluding institutional household ties from household group binary representation.
# 5. Omit by-partnership family members from family group binary representation.
# 
# Input (created by hand a long time ago): 
# * `"H:\\shared_data\\2010\\V2\\layers.csv"`

# In[4]:


# RR2: layer codes of the CPNN 5-layer networks (by-partnership kin, sampled neighbours and
# institutional households are already excluded there, so nothing is subtracted)
layer_to_binary = pd.read_csv(CPNN_NETWORKS.format(year=2010) + "layers.csv").set_index("label")["binary"].to_dict()

# decimal representing all layers together (with the sampled neighbors, institutional households, and by-partnership family ties excluded)
total_binnum = 0
for k,v in layer_to_binary.items():
    total_binnum+=v
print(json.dumps(layer_to_binary,indent=4))


# In[ ]:


# RR2: the ego networks of different years are compared column by column (code/03, code/04),
# so every person must have the same node id in every year: check this on the CPNN node lists
reference = pl.read_csv(CPNN_NETWORKS.format(year=2010) + "nodes.csv.gz", columns=["label", "id"])
for year in range(2011, 2022):
    nodes = pl.read_csv(CPNN_NETWORKS.format(year=year) + "nodes.csv.gz", columns=["label", "id"])
    same = nodes.join(reference, on="label", how="inner", suffix="_2010")
    print(year, "nodes:", nodes.height, "| same ids as in 2010:", (same["id"] == same["id_2010"]).all(),
          "| all 2010 persons listed:", same.height == reference.height)
sample_labels = set(pd.read_csv("data/sample_50k.csv", index_col=0)["label"])
print("sample persons missing from the 2010 node list:", len(sample_labels - set(reference["label"].to_list())))
# expected: True / True / 0 for every year; if not, stop here (the year-to-year comparisons need fixed ids)


# We create the new layer CSV for our grouped networks that we are going to save.
# 1. We take a template.
# 2. We make sure the layers have the correct name.
# 
# Input (created by hand):
# * `"H:\\shared_data\\2011\\V2_grouped_undirected_2025_07_07\\layers.csv"`
# 
# Basically this is in the input file:
# ```
# label,layer,binary
# household,1,1
# school,2,2
# neighbor,3,4
# colleauge,4,8
# family,5,16
# ```

# In[5]:


layer_to_new_binary = pd.read_csv("H:\\shared_data\\2011\\V2_grouped_undirected_2025_07_07\\layers.csv")
layer_to_new_binary = layer_to_new_binary.set_index("label")["binary"].to_dict()
layer_to_new_binary["work"] = layer_to_new_binary["colleauge"]
del layer_to_new_binary["colleauge"]
print(json.dumps(layer_to_new_binary,indent=4))


# ## Converting raw networks to grouped undirected
# 
# 1. Creating and saving grouped and symmetrized networks for the above layer definitions, and 
# 2. saving global information on the networks yearly.
# 
# Inputs:
#  * `"H:\shared_data\{year}\V2"` directed and detailed networks between 2010 and 2021
#  * `"H:\\shared_data\\2011\\V2_grouped_undirected_2025_07_07\\layers.csv"` one sample undirected grouped layer csv, see above
#   
# Outputs:
#   * `f"H:\\shared_data\\{year}\\V2_grouped_undirected_2025_07_07\\"` undirected and grouped (5-layer) networks between 2010 and 2021
#   * `"H:\\ebyi\\longitudinal_anatomy\\global_properties_2025_08_28.csv"`
#       * per year 
#       * number of nodes
#       * number of directed edges (multiplex edges counted once)
#       * number of directed edges per layer
#       * number of undirected edges (multiplex edges counted once)
#       * number of undirected edges per layer

# In[ ]:


# RR2: SKIP THIS CELL - the CPNN networks are already grouped into 5 layers and undirected
# calculating layerwise degree and number of nodes for networks for all years between 2010 and 2021
collect_measure = []

for year in range(2010,2022):
    # loading directed network
    print(f"Loading network {year}...")
    tic = time()
    popnet = MultiLayerNetwork(
        load_from_library = True,
        library_path = f"H:\shared_data\{year}\V2",
        use_polars = True,
        usecols = ["label","id","active"]
    )
    # year
    measure = {"year": year}
    # number of nodes
    measure["nodes_total"] = popnet.nodes["active"].sum()
    # number of directed edges in all layers
    measure["edges_total_directed"] = popnet.A.nnz
    toc = time()
    tic = toc
    print("Symmetrizing network in all layers...")
    A = csr_matrix((popnet.N,popnet.N),dtype="int64")
    popnet_AT = popnet.A.T
    for layer,bin in layer_to_binary.items():
        print(f"Layer {layer}")
        temp = popnet.A.copy()
        temp.data = temp.data & bin
        temp.eliminate_zeros()
        # number of directed edges in specific layer
        measure[f"edges_{layer}_directed"] = temp.nnz
        print(f"{layer}_directed_edges",temp.nnz)
        temp2 = popnet_AT.copy()
        temp2.data = temp2.data &bin
        temp2.eliminate_zeros()
        temp = csr_matrix((temp + temp2)>0,dtype="int64")*layer_to_new_binary.get(layer)
        temp.eliminate_zeros()
        # number of symmetrized edges in specific layer
        measure[f"edges_{layer}_symmetrized"] = temp.nnz
        print(f"{layer}_undirected_edges",temp.nnz)
        del temp2
        A+=temp
        del temp
    toc = time()
    del popnet_AT
    gc.collect()
    print(f"New edgelist created in {toc-tic:.1f}s")
    tic = toc
    # total number of symmetrized edges in all layers
    measure["edges_total_symmetrized"] = A.nnz
    print(json.dumps(measure,indent=4))
    collect_measure.append(measure)

    popnet.A = A
    popnet.layers = pd.read_csv("H:\\shared_data\\2011\\V2_grouped_undirected_2025_07_07\\layers.csv")
    popnet.layers[popnet.layers["label"]=="colleauge"]["label"] = "work"
    print(popnet.layers)

    popnet.save(f"H:\\shared_data\\{year}\\V2_grouped_undirected_2025_07_07\\")
    
df = pd.DataFrame(collect_measure)
df.to_csv("H:\\ebyi\\longitudinal_anatomy\\global_properties_2025_08_28.csv",index=False,header=True)


# ## Recalculating global properties table

# In[8]:


collect_measure = []

for year in range(2010,2022):
    # loading directed network
    print(f"Loading network {year}...")
    tic = time()
    popnet = MultiLayerNetwork(
        load_from_library = True,
        library_path = CPNN_NETWORKS.format(year=year),  # RR2: CPNN networks
        use_polars = True,
        usecols = ["label","id","active"]
    )
    # year
    measure = {"year": year}
    # number of nodes
    measure["nodes_total"] = popnet.nodes["active"].sum()
    # RR2: the ego networks assume undirected networks: check symmetry on 10,000 random nodes
    check_ids = np.random.default_rng(0).choice(popnet.N, 10000, replace=False)
    rows_out, rows_in = popnet.A[check_ids, :], popnet.A[:, check_ids].T.tocsr()
    print("symmetric on 10,000 nodes:", (rows_out != rows_in).nnz == 0)
    for layer,bin in layer_to_binary.items():
        print(f"Layer {layer}, binary {bin}")
        temp = popnet.A.copy()
        temp.data = temp.data & bin
        temp.eliminate_zeros()
        print(f"{layer}_undirected_edges",temp.nnz)
        measure[f"edges_{layer}_symmetrized"] = temp.nnz  # RR2: stored for Table SI1 (both directions)
        del temp
    toc = time()
    gc.collect()
    print(f"New edgelist created in {toc-tic:.1f}s")
    tic = toc
    # total number of symmetrized edges in all layers
    measure["edges_total_symmetrized"] = popnet.A.nnz
    print(json.dumps(measure,indent=4))
    collect_measure.append(measure)

df = pd.DataFrame(collect_measure)
df.to_csv(f"data/global_properties_{RUN_DATE}.csv",index=False,header=True)  # RR2: Table SI1 from the CPNN networks


# ## Ego network extraction and closure calculation
# 
# 1. Getting an 50k sample (using Emilia's random identifiers) 
# 2. saving their egonetworks for faster work later, and 
# 3. calculating excess closure and clustering coefficient for these 50k people.
# 
# Inputs:
#  *  `H:\\shared_data\\{year}\\V2_grouped_undirected_2025_07_07\\"` undirected grouped networks between 2010 and 2021
#  *  `"data/sample_50k.csv"` Emilia's 50k sample - identifiers of people
#   
# Outputs:
#  * `data\\egonetworks_{year}_undirected.npz"` undirected grouped ego networks of 50k sample between 2010 and 2021
#  * `data\\excess_closure.csv"` excess closure and clustering coefficient calculated from undirected grouped full network for the 50k sample

# In[ ]:


sample_50k = pd.read_csv("data/sample_50k.csv",index_col=0, header=0)

exc_cl = []
output = open(f"data/excess_closure_raw_{RUN_DATE}.csv","w")  # RR2: relative path, date stamp
output.close()
for year in range(2010,2022):
    print(f"YEAR {year}")
    print(f"\tLoading network in year {year}...")
    tic = time()
    popnet = MultiLayerNetwork(
        load_from_library = True,
        library_path = CPNN_NETWORKS.format(year=year),  # RR2: CPNN networks
        use_polars = True,
        usecols = ["label","id","active"]
    )
    toc = time()
    print(f"\tLoaded in {toc-tic:.1f}s.")
    tic = toc
    print(f"\tCalculating excess closure...")
    temp = popnet.get_excess_closure(selected_nodes = sample_50k["label"].tolist())
    output = open(f"data/excess_closure_raw_{RUN_DATE}.csv","a")  # RR2
    output.write(json.dumps(temp))
    output.write("\n")
    output.close()
    exc_cl.append(temp)
    toc = time()
    print(f"\tCalculated in {toc-tic:.1f}s.")
    tic = toc
    print("\tGetting and saving ego networks...")
    id = popnet.to_id(sample_50k["label"].tolist())
    ego_network = popnet.A[id,:]
    save_npz(f"data/egonetworks_{year}_undirected.npz",ego_network)  # RR2: relative path (old files archived first)
    print(f"\tSaved in {toc-tic:.1f}s.")


# Converting the above raw file (JSON format values) to dataframe.
# 
# Input:
#  * `"data/excess_closure_raw_2025_09_19.csv"` previous file
# 
# Outputs:
#  * `"data/excess_closure_2025_09_19.csv"`
#  * `"data/clustering_coefficient_2025_09_19.csv"`

# In[ ]:


exc_cl = [json.loads(l.strip("\n")) for l in open(sorted(glob.glob("data/excess_closure_raw_*.csv"))[-1]).readlines()]  # RR2: latest run
excess_closure = pd.DataFrame([e["excess_closure"] for e in exc_cl]).T
clustering_coefficient =  pd.DataFrame([e["clustering_coefficient"] for e in exc_cl]).T
excess_closure.columns = range(2010,2022)
clustering_coefficient.columns = range(2010,2022)

excess_closure = excess_closure.reset_index().rename(columns={"index":"label"})
clustering_coefficient = clustering_coefficient.reset_index().rename(columns={"index":"label"})

excess_closure.to_csv(f"data/excess_closure_{RUN_DATE}.csv",index=False,header=True)  # RR2: date stamp
clustering_coefficient.to_csv(f"data/clustering_coefficient_{RUN_DATE}.csv",index=False,header=True)  # RR2


# ## Calculating spatial variables for ego networks
# 

# Calculating and saving edge-level spatial information for the 50k sample.
# 1. Loading 50k sample and adding `id` (column position in ego network matrix, position in full adjacency matrix) and `ego_network_id` (row position in ego network matrix) columns
# 2. Loading ego networks between years 2010 and 2022
# 3. Calculating edge-level spatial data for each ego network edge where both ego and alter are active in given year
#     * source (ego)
#     * target (alter)
#     * edgetype (multiplex edges are listed twice)
#     * d (distance in km)
#     * same_gemeente (bool, are ego and alter in the same gemeente)
#     * same_wijk
#     * same_buurt
#     * lt_1km (bool, is d smaller than 1 km)
#     * lt_2km
#     * lt_5km
#     * lt_10km
#     * lt_50km 
# 
# Inputs:
#  * `"data/sample_50k.csv"`
#  * `"H://shared_data//2010//V2//nodes.csv.gz"` just to get `id` next to label in the sample dataframe
#  * `"data/egonetworks_{year}_undirected.npz"` grouped undirected ego betworks between 2010 and 2022
#  * `"H:\\shared_data\\nodelists\\location_{year}.csv.gz"` gemeente, wijk, and buurt of each node between 2010 and 2022
#  * `"H:\ebyi/longitudinal_geo/data/{year}/{gemeente|wijk|buurt}.shp"` cleaned shapefiles from a different folder (their preparation is not part of this project), originally sourced from `K:\Utilities\Tools\GISHulpbestanden\Gemeentewijkbuurt\{year}` files
#  * `f"H://shared_data//{year}//V2_grouped_undirected_2025_07_07//nodes.csv.gz"` to determine active people in a given year between 2010 and 2022
#  * `f"H://shared_data//{year}//V2_grouped_undirected_2025_07_07//layers.csv"` to contruct a helper MLN object (some methods are used), could be a fixed grouped undirected layer file, here we read it again and again for each year
# 
# Outputs:
#  * `f"data/sample_edgelist_w_geo_{year}.csv"` yearly edge-level spatial dataframes

# In[ ]:


sample_50k = pd.read_csv("data/sample_50k.csv",index_col=0, header=0)
mapping = pl.read_csv("H://shared_data//2010//V2//nodes.csv.gz",columns=["label","id"])
sample_50k = pl.DataFrame(sample_50k).join(mapping,how="left",on="label").with_row_index(name="ego_network_id")
display(sample_50k.head())


# In[ ]:


# loading egonetworks of 50k sample for each year
ego_networks = {}
for year in range(2010,2022):
    ego_networks[year] = load_npz(f"data/egonetworks_{year}_undirected.npz")


# In[ ]:


def get_geodata(year):
    # year = 2011
    print(f"================== YEAR {year} =======================")
        
    print("Loading geodata...")
    nodes_geo = pl.read_csv(
        f"H:\\shared_data\\nodelists\\location_{year}.csv.gz",
    )

    # loading data corresponding to different administrative divisions for given year
    gemeente = gpd.read_file(f"H:\ebyi/longitudinal_geo/data/{year}/gemeente.shp")
    wijk = gpd.read_file(f"H:\ebyi/longitudinal_geo/data/{year}/wijk.shp")
    buurt = gpd.read_file(f"H:\ebyi/longitudinal_geo/data/{year}/buurt.shp")

    # getting buurt->xy coordinate mapping
    buurt_x = buurt.set_index("label").centroid.map(lambda p: p.coords[0][0])
    buurt_y = buurt.set_index("label").centroid.map(lambda p: p.coords[0][1])

    # cleaning geographical labels of node dataframe
    def clean_label(elem,agg_var):
        if agg_var == "gemeente_code":
            length = 4
            prefix = "GM"
        elif agg_var == "wijk_code":
            length = 6
            prefix = "WK"
        elif agg_var == "buurt_code":
            length = 8
            prefix = "BU"

        try:
            elem = float(elem)
        except:
            return elem
        elem = str(int(elem)).zfill(length)
        return prefix + elem

    # cleaning geolabels in node data
    for level in ["gemeente","wijk","buurt"]:
        print(level)
        nodes_geo = nodes_geo.with_columns(
            pl.col(f"{level}_code")\
                .map_elements(lambda l : clean_label(l,agg_var=f"{level}_code"), return_dtype=pl.String)\
                .alias(f"{level}_code")
        )
        
    # adding xy coords to people
    nodes_geo = nodes_geo.with_columns(
        x = pl.col("buurt_code").replace(buurt_x.to_dict(),return_dtype=pl.Float64),
        y = pl.col("buurt_code").replace(buurt_y.to_dict(),return_dtype=pl.Float64)
    )
    print("Done.")
    print(nodes_geo[["label","gemeente_code","wijk_code","buurt_code","x","y"]].head())

    print("Getting edgelist...")
    # neighbors of selected people in given year
    # loading the ego network data of the 50k sample for a given year
    print("Loading ego network...")
    A = ego_networks[year]
    print("Loading active nodes, functions, and layers...")
    nodes = pl.read_csv(CPNN_NETWORKS.format(year=year) + "nodes.csv.gz",columns=["label","id","active"])  # RR2
    popnet = MultiLayerNetwork(
        nodes = nodes,
        edges = csr_matrix((nodes.shape[0],nodes.shape[0])),
        layers = pd.read_csv(CPNN_NETWORKS.format(year=year) + "layers.csv")  # RR2
    )
    del nodes
    # two helper variables for edgelist creation
    # mapping sample indices to node labels
    convert_row_index = dict(zip(sample_50k["ego_network_id"],sample_50k["label"]))
    # mapping possible binary linktypes to human readable edgetype lists
    et = np.unique(A.data)

    convert_edgetype = dict(zip(list(map(int,et)),list(map(lambda b: popnet.convert_layer_binary_to_list(b,output_type="label"),et))))
    # creating edge dataframe
    edgelist = pl.DataFrame(
            np.array([*A.nonzero(),A.data]).T, 
            schema = {
                "source":pl.UInt64,
                "target":pl.UInt64,
                "edgetype":pl.UInt64}
        )\
        .with_columns(
            # source, target, edgetype from matrix, replacing matrix indices with labels, binary edgetype with list of human readable 
            source=pl.col("source").replace(convert_row_index,return_dtype=pl.UInt64),
            target=pl.col("target").replace(popnet._map_id_to_label,return_dtype=pl.UInt64),
            edgetype=pl.col("edgetype").replace_strict(convert_edgetype,return_dtype=pl.List(pl.String))
        )\
        .explode(
            # replicating rows for multiplex edges
            "edgetype"
        )\
        .join(
            popnet.nodes.select(pl.col("label"),pl.col("active")),
            left_on="source",
            right_on="label",
        )\
        .join(
            # adding source properties from nodelist
            nodes_geo,left_on="source",right_on="label",how="left",suffix="_source"
        )\
        .rename(
            lambda c: c + "_source" if c not in ["source","target","edgetype"] else c
        )\
        .join(
            popnet.nodes.select(pl.col("label"),pl.col("active")),
            left_on="target",
            right_on="label",
            suffix="_target"
        )\
        .join(
            # adding target properties from nodelist
            nodes_geo,left_on="target",right_on="label",how="left",suffix="_target"
        )\
        .rename(
            lambda c: c + "_target" if c not in ["source","target","edgetype"] and "_source" not in c else c
        )\
        .filter(
            # only leaving edges where both source and target are active
            pl.col("active_source") & pl.col("active_target")
        )\
        .drop(
            # removing some unnecessary columns
            ["active_source","active_target"]
        )\
        .with_columns(
            # calculating distance over the edges
            d = np.sqrt((pl.col("x_target")-pl.col("x_source"))**2 + (pl.col("y_target")-pl.col("y_source"))**2)/1000
        )\
        .with_columns(
            # checking whether alter is in the same geo division
            (pl.col(f"{level}_code_source") == pl.col(f"{level}_code_target")).alias(f"same_{level}").cast(pl.Float64) for level in ["gemeente","wijk","buurt"]
        )\
        .with_columns(
            # catgeorizing the distance into a few bins
            (pl.col("d")< cutoff).alias(f"lt_{cutoff}km").cast(pl.Float64) for cutoff in [1,2,5,10,50]
        )
    print("Done.")
    print(edgelist.head())
    print("Saving dataframe...")
    edgelist.write_csv(f"data/sample_edgelist_w_geo_{year}.csv")
    print("Done.")

for year in range(2010,2022):
    get_geodata(year)


# In[ ]:


get_ipython().system('for f in data/sample_edgelist_w_geo* do; gzip $f; done')


# Calculating ego-level spatial variables based on the above edge-level files for each year between 2010 and 2022.
# 
# ```
# # % neighbors in same (gemeente / wijk / buurt | layer)
# # d(neighbors|layer)
# # d(neighbors)
# # % neighbors in 1km / 5km / 10km / 25km / 50km
# ```
# 
# Inputs:
#  * `f"data/sample_edgelist_w_geo_{year}.csv"`
# 
# Output:
#  * `H:\\ebyi\\longitudinal_geo\\longitudinal_geo_egocentric_sample_50k.csv"`

# In[ ]:


edgelist_grouped_list = []
for year in range(2010,2022):
    edgelist = pl.read_csv(f"data/sample_edgelist_w_geo_{year}.csv.gz")
    edgelist = edgelist.with_columns(
        # catgeorizing the distance into a few bins
        (pl.col("d")< cutoff).alias(f"lt_{cutoff}km").cast(pl.Float64) for cutoff in [*range(1,11),50]
    )

    edgelist_grouped = pl.concat([
        edgelist.group_by(
            ["source","edgetype"]
        ).agg(
            [*[pl.col(c).mean().alias(f"avg_{c}") for c in ["d","same_gemeente","same_wijk","same_buurt",*[f"lt_{d}km" for d in range(1,11)],"lt_50km"]],
            pl.col("target").count().alias("count")]
        ),
        edgelist.group_by("source")\
        .agg(
            [*[pl.col(c).mean().alias(f"avg_{c}") for c in ["d","same_gemeente","same_wijk","same_buurt",*[f"lt_{d}km" for d in range(1,11)],"lt_50km"]],
            pl.col("target").count().alias("count")]
        )\
        .with_columns(pl.lit("total").alias("edgetype"))
    ],how="align").with_columns(pl.lit(year).alias("year"))

    edgelist_grouped_list.append(edgelist_grouped)

edgelist_grouped = pl.concat(edgelist_grouped_list, how="align")

edgelist_grouped.write_csv("data/longitudinal_geo_egocentric_sample_50k.csv")

