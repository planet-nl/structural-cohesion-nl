r"""
01_build_ego_networks.py (runs inside the CBS Remote Access environment)

Draws the 50k sample, extracts the yearly ego networks of the sample from the
5-layer population network (2010-2021), and computes clustering, excess closure,
network sizes and spatial variables.

Inputs
  G:\DataStorage\CPNN\edges_5layers\{year}\           5-layer undirected network
                                                     (doi:10.34894/Z3V5RS)
  H:\shared_data\2010\V2\nodes.csv.gz                2010 node list (label -> id)
  H:\shared_data\nodelists\location_{year}.csv.gz    municipality, district, neighborhood
  H:\ebyi\longitudinal_geo\data\{year}\*.shp         area boundaries (prepared elsewhere)

Outputs (data/, date-stamped)
  sample_50k.csv                                     labels of the sampled persons
  global_properties_{date}.csv                       nodes and edges per layer (Fig. 1A-C, Table SI2)
  egonetworks_{year}_undirected.npz                  ego networks of the sample
  excess_closure_{date}.csv, clustering_coefficient_{date}.csv
  sample_edgelist_w_geo_{year}.csv.gz                edge-level distances and same-area flags
  longitudinal_geo_egocentric_sample_50k.csv         ego-level spatial variables

Next: 02_relocations.py
"""

# ## Loading libraries

# %%


import polars as pl

import pandas as pd
import numpy as np
import geopandas as gpd

import gc
from time import time
import json
import os
import glob
from datetime import date

CPNN_NETWORKS = "G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\"  # 5-layer undirected network per year (doi:10.34894/Z3V5RS)
RUN_DATE = f"{date.today():%Y_%m_%d}"  # date stamp of the files written to data/


from mlnlib.mln import MultiLayerNetwork
from scipy.sparse import save_npz, csr_matrix, load_npz

from warnings import filterwarnings
filterwarnings("ignore")


# ## Sample of 50,000 persons
# 
# The sample used in the paper was drawn in earlier work: 50,000 labels chosen at random
# from all nodes of the node list, active or not. The cell below repeats this draw; it
# does not overwrite an existing sample file.

# %%


SAMPLE_FILE = "data/sample_50k.csv"
if not os.path.exists(SAMPLE_FILE):
    all_labels = pl.read_csv(CPNN_NETWORKS.format(year=2010) + "nodes.csv.gz", columns=["label"])["label"]
    pd.DataFrame({"label": all_labels.sample(n=50_000, seed=0)}).to_csv(SAMPLE_FILE)


# ## Preparing layer dataframes and helper variables
# 
# The 5-layer network (family, school, household, neighbor, work) is already grouped and
# undirected; we only read its layer codes.

# %%


# layer codes of the 5-layer network: by-partnership family ties, sampled neighbors and
# institutional household members are already excluded, so nothing is subtracted
layer_to_binary = pd.read_csv(CPNN_NETWORKS.format(year=2010) + "layers.csv").set_index("label")["binary"].to_dict()

# decimal representing all layers together (with the sampled neighbors, institutional households, and by-partnership family ties excluded)
total_binnum = 0
for k,v in layer_to_binary.items():
    total_binnum+=v
print(json.dumps(layer_to_binary,indent=4))


# %%


# the ego networks of different years are compared column by column (03_build_panel.py, 04_trajectory_clustering.py),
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


# ## Recalculating global properties table

# %%


collect_measure = []

for year in range(2010,2022):
    # loading directed network
    print(f"Loading network {year}...")
    tic = time()
    popnet = MultiLayerNetwork(
        load_from_library = True,
        library_path = CPNN_NETWORKS.format(year=year),
        use_polars = True,
        usecols = ["label","id","active"]
    )
    # year
    measure = {"year": year}
    # number of nodes
    measure["nodes_total"] = popnet.nodes["active"].sum()
    # the ego networks assume undirected networks: check symmetry on 10,000 random nodes
    check_ids = np.random.default_rng(0).choice(popnet.N, 10000, replace=False)
    rows_out, rows_in = popnet.A[check_ids, :], popnet.A[:, check_ids].T.tocsr()
    print("symmetric on 10,000 nodes:", (rows_out != rows_in).nnz == 0)
    for layer,bin in layer_to_binary.items():
        print(f"Layer {layer}, binary {bin}")
        temp = popnet.A.copy()
        temp.data = temp.data & bin
        temp.eliminate_zeros()
        print(f"{layer}_undirected_edges",temp.nnz)
        measure[f"edges_{layer}_symmetrized"] = temp.nnz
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
df.to_csv(f"data/global_properties_{RUN_DATE}.csv",index=False,header=True)


# ## Ego network extraction and closure calculation
# 
# 1. Taking the 50k sample (see above),
# 2. saving their egonetworks for faster work later, and 
# 3. calculating excess closure and clustering coefficient for these 50k people.
# 
# Inputs:
#  *  `"G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\"` 5-layer undirected networks between 2010 and 2021
#  *  `"data/sample_50k.csv"` labels of the 50,000 sampled persons
#   
# Outputs:
#  * `"data/egonetworks_{year}_undirected.npz"` undirected grouped ego networks of 50k sample between 2010 and 2021
#  * `"data/excess_closure_raw_{date}.csv"` excess closure and clustering coefficient calculated from the full network for the 50k sample

# %%


sample_50k = pd.read_csv("data/sample_50k.csv",index_col=0, header=0)

exc_cl = []
output = open(f"data/excess_closure_raw_{RUN_DATE}.csv","w")
output.close()
for year in range(2010,2022):
    print(f"YEAR {year}")
    print(f"\tLoading network in year {year}...")
    tic = time()
    popnet = MultiLayerNetwork(
        load_from_library = True,
        library_path = CPNN_NETWORKS.format(year=year),
        use_polars = True,
        usecols = ["label","id","active"]
    )
    toc = time()
    print(f"\tLoaded in {toc-tic:.1f}s.")
    tic = toc
    print(f"\tCalculating excess closure...")
    # the edge files store the layer bits as uint8: widen the type, or the triangle counts
    # in the matrix products of get_excess_closure overflow
    popnet.A = popnet.A.astype(np.int64)
    temp = popnet.get_excess_closure(selected_nodes = sample_50k["label"].tolist())
    output = open(f"data/excess_closure_raw_{RUN_DATE}.csv","a")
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
    save_npz(f"data/egonetworks_{year}_undirected.npz",ego_network)
    print(f"\tSaved in {toc-tic:.1f}s.")


# Converting the above raw file (JSON format values) to dataframe.
# 
# Input:
#  * `"data/excess_closure_raw_{date}.csv"` previous file
# 
# Outputs:
#  * `"data/excess_closure_{date}.csv"`
#  * `"data/clustering_coefficient_{date}.csv"`

# %%


exc_cl = [json.loads(l.strip("\n")) for l in open(sorted(glob.glob("data/excess_closure_raw_*.csv"))[-1]).readlines()]
excess_closure = pd.DataFrame([e["excess_closure"] for e in exc_cl]).T
clustering_coefficient =  pd.DataFrame([e["clustering_coefficient"] for e in exc_cl]).T
excess_closure.columns = range(2010,2022)
clustering_coefficient.columns = range(2010,2022)

excess_closure = excess_closure.reset_index().rename(columns={"index":"label"})
clustering_coefficient = clustering_coefficient.reset_index().rename(columns={"index":"label"})

excess_closure.to_csv(f"data/excess_closure_{RUN_DATE}.csv",index=False,header=True)
clustering_coefficient.to_csv(f"data/clustering_coefficient_{RUN_DATE}.csv",index=False,header=True)


# ## Calculating spatial variables for ego networks
# 

# Calculating and saving edge-level spatial information for the 50k sample.
# 1. Loading 50k sample and adding `id` (column position in ego network matrix, position in full adjacency matrix) and `ego_network_id` (row position in ego network matrix) columns
# 2. Loading ego networks between years 2010 and 2021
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
#  * `"data/egonetworks_{year}_undirected.npz"` grouped undirected ego betworks between 2010 and 2021
#  * `"H:\\shared_data\\nodelists\\location_{year}.csv.gz"` gemeente, wijk, and buurt of each node between 2010 and 2021
#  * `"H:\ebyi/longitudinal_geo/data/{year}/{gemeente|wijk|buurt}.shp"` cleaned shapefiles from a different folder (their preparation is not part of this project), originally sourced from `K:\Utilities\Tools\GISHulpbestanden\Gemeentewijkbuurt\{year}` files
#  * `"G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\nodes.csv.gz"` to determine active people in a given year between 2010 and 2021
#  * `"G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\layers.csv"` to construct a helper MLN object (some methods are used)
# 
# Outputs:
#  * `f"data/sample_edgelist_w_geo_{year}.csv"` yearly edge-level spatial dataframes

# %%


sample_50k = pd.read_csv("data/sample_50k.csv",index_col=0, header=0)
mapping = pl.read_csv("H://shared_data//2010//V2//nodes.csv.gz",columns=["label","id"])
sample_50k = pl.DataFrame(sample_50k).join(mapping,how="left",on="label").with_row_index(name="ego_network_id")


# %%


# loading egonetworks of 50k sample for each year
ego_networks = {}
for year in range(2010,2022):
    ego_networks[year] = load_npz(f"data/egonetworks_{year}_undirected.npz")


# %%


def get_geodata(year):
    # year = 2011
    print(f"================== YEAR {year} =======================")
        
    print("Loading geodata...")
    nodes_geo = pl.read_csv(
        f"H:\\shared_data\\nodelists\\location_{year}.csv.gz",
    )

    # loading data corresponding to different administrative divisions for given year
    gemeente = gpd.read_file(f"H:\\ebyi/longitudinal_geo/data/{year}/gemeente.shp")
    wijk = gpd.read_file(f"H:\\ebyi/longitudinal_geo/data/{year}/wijk.shp")
    buurt = gpd.read_file(f"H:\\ebyi/longitudinal_geo/data/{year}/buurt.shp")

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
    nodes = pl.read_csv(CPNN_NETWORKS.format(year=year) + "nodes.csv.gz",columns=["label","id","active"])
    popnet = MultiLayerNetwork(
        nodes = nodes,
        edges = csr_matrix((nodes.shape[0],nodes.shape[0])),
        layers = pd.read_csv(CPNN_NETWORKS.format(year=year) + "layers.csv")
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


# %%


get_ipython().system('for f in data/sample_edgelist_w_geo*.csv; do gzip $f; done')


# Calculating ego-level spatial variables based on the above edge-level files for each year between 2010 and 2021.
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
#  * `"data/longitudinal_geo_egocentric_sample_50k.csv"`

# %%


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

