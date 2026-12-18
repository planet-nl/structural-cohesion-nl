#!/usr/bin/env python
# coding: utf-8

# In[1]:


import polars as pl
import polars.selectors as sel
import pandas as pd
from time import time
import os

from mlnlib.mln import MultiLayerNetwork


# This notebook calculates for each year between 2010 and 2021 whether the gemeente, wijk, and buurt codes are different from that of last year, and whether the address object is different. Buurt codes can differ because of relabeling, but if we add the variable of changed/unchanged address, we'll know whether it's a real move. It also includes the buurt centroid distance in km of the move if there was one.
# 
# Inputs:
#  * `"G:\\Bevolking\\GBAADRESOBJECTBUS\\geconverteerde data\\GBAADRESOBJECT2023BUSV1.csv"` latest address database for all years
#  * `f"H:\\shared_data\\{year}\\V2\\nodes.csv.gz"` node dataframe for each year between 2010 and 2022
# 
# Outputs:
#  * `data/location_change_{year}_last_year.csv.gz"`
#     * `change_gemeente ┆ change_wijk ┆ change_buurt ┆ change_address_id ┆ move_distance`

# In[2]:


# reading all registered addresses
print(f"Reading all addresses from...")
nodes_address = pl.read_csv("G:\\Bevolking\\GBAADRESOBJECTBUS\\geconverteerde data\\GBAADRESOBJECT2023BUSV1.csv",separator=";")
print(f"Done. Total number of records is {nodes_address.shape[0]}.")
print(nodes_address.head())


# In[3]:


# settings for reading node datafiles
columns_to_read = ["id","label","active","gemeente_code","wijk_code","buurt_code"]
read_csv_kwargs = dict(
    columns=columns_to_read
)


# In[4]:


def get_node_df(year):
    """
    Get the node dataframe of all inhabitants in a certain year prepared for the networks, and add their address object
    from the adress objectbus file as well as their buurt centroids for later distance calculations.
    """
    tic = time()
    start_time = tic
    print("Reading node dataframe...")
    network_node_df = pl.read_csv(f"H:\\shared_data\\{year}\\V2\\nodes.csv.gz",**read_csv_kwargs)
    # RR2: node ids and active flags of the CPNN network (= the ego-network columns), matched by label;
    # the V2 node file still provides the gemeente/wijk/buurt codes (2009 keeps the V2 ids if CPNN has no 2009)
    cpnn_nodes_file = f"G:\\DataStorage\\CPNN\\edges_5layers\\{year}\\nodes.csv.gz"
    if os.path.exists(cpnn_nodes_file):
        cpnn_nodes = pl.read_csv(cpnn_nodes_file, columns=["label", "id", "active"])
        network_node_df = network_node_df.drop(["id", "active"]).join(cpnn_nodes, on="label", how="inner")
    toc = time()
    print(f"Done in {toc-tic:.1f}s.")

    # addresses on jan 1
    print("Selecting people's addresses on jan 1...")
    tic = time()
    nodes_address_subset = nodes_address.filter(
        (pl.col('GBADATUMEINDEADRESHOUDING').cast(pl.String) >= f"{year}0101") &
        (pl.col('GBADATUMAANVANGADRESHOUDING').cast(pl.String) <= f"{year}0101")
    ).select(
        pl.col("RINPERSOON"),
        pl.col("SOORTOBJECTNUMMER"),
        pl.col("RINOBJECTNUMMER")
    )
    toc = time()
    print(f"Done in {toc-tic:.1f}s.")

    print("Joining address data to node dataframe...")
    tic = time()
    network_node_df = network_node_df.join(nodes_address_subset,left_on="label",right_on="RINPERSOON",how="left")
    toc = time()
    end_time = toc
    print(f"Done in {toc-tic:.1f}s.")

    print("Reading buurt_centroids and joining them...")
    location_metadata = pl.read_csv(f"H:\\shared_data\\nodelists\\buurt_metadata_{year}.csv.gz")\
        .select(pl.col(["buurt_code","buurt_centroid_x","buurt_centroid_y"]))
    network_node_df = network_node_df.join(location_metadata,on="buurt_code",how="left")
    print("Done.")

    print(f"TOTAL TIME {end_time-start_time:.1f}s.")

    return network_node_df


# In[5]:


for year in range(2010,2022):
    print("========================================================")
    print(f"YEAR {year}")
    print("========================================================")
    if year == 2010:
        # in the first year, initialize the node dataframe
        network_old_node_df = get_node_df(year-1)
    else:
        # else, just assign the previously next year to the old note dataframe
        network_old_node_df = network_new_node_df

    # get the current year's dataframe
    network_new_node_df = get_node_df(year)

    # compare this year's and the previous year's gemeente, wijk, and buurt ids
    # compare this year's and the previous year's address objects
    # the ids can change even is the address is the same bc of the changes in the administrative division
    # calculate the distance of the move
    # RR2: match the two years by label only (ids may come from different node lists)
    compare = network_new_node_df.join(network_old_node_df.drop("id"),on="label",how="left",suffix="_old")\
        .with_columns(
        *[
            *[(pl.col(f"{level}_code") != pl.col(f"{level}_code_old")).cast(pl.Int8).alias(f"change_{level}") for level in ["gemeente","wijk","buurt"]],
            (((pl.col("buurt_centroid_x") - pl.col("buurt_centroid_x_old"))**2 + (pl.col("buurt_centroid_y")-pl.col("buurt_centroid_y_old"))**2).sqrt()/1000).alias("move_distance")
        ],
        ( (pl.col("RINOBJECTNUMMER")==pl.col("RINOBJECTNUMMER_old"))&(pl.col("SOORTOBJECTNUMMER")==pl.col("SOORTOBJECTNUMMER_old")) ).not_()\
        .cast(pl.Int8).alias("change_address_id")
    )

    selection  =  [pl.col(c) for c in ["id","label","active","active_old","change_gemeente","change_wijk","change_buurt","change_address_id","move_distance"]]

    with pl.Config(tbl_cols = -1):
        print(compare.select(*selection).head())
        print(compare.select(*selection).filter(pl.col("active")).count())

    # select the newly created columns and save them
    print("Writing file...")
    tic = time()
    compare.select(*selection).write_csv(f"data/location_change_{year}_last_year.csv")
    toc = time()
    print(f"Done in {toc-tic:.1f}s.")
    print("Zipping file...")
    os.system(f"gzip -f data/location_change_{year}_last_year.csv")
    toc = time()
    print(f"Done in {toc-tic:.1f}s.")


# In[2]:


# population each year who changed one of the administrative units (if administrative units are just redrawn it does not matter!)
res = {}
for year in range(2010,2022):
    move_data = pl.read_csv(f'data/location_change_{year}_last_year.csv.gz')
    res[year] = move_data\
        .filter(pl.col("active"))\
        .with_columns(
            pl.col(f"change_{level}")*pl.col("change_address_id").alias(f"change_{level}") for level in ["gemeente","wijk","buurt"]\
        )\
    .   select(
            pl.col("active"),
            *[pl.col(f"change_{level}") for level in ["gemeente","wijk","buurt"]]
        )\
        .sum()
    
res = pd.DataFrame.from_dict(res,orient="index",columns=res[2010].columns)
for c in res:
    res[c] = res[c].map(lambda l: l[0])
    res[f"perc_{c}"] = res[c] / res["active"]*100


# In[3]:


res = res[["active",*[f"perc_change_{level}"  for level in ["gemeente","wijk","buurt"]]]].reset_index().rename(columns={"index":"year"})
res


# In[4]:


res.to_csv("output_control_2025_05_13/relocation_percentages.csv",index=False,header=True)


# In[42]:


# plotting the total shares
import matplotlib.pyplot as plt

for level in ["gemeente","wijk","buurt"]:
    plt.plot(res["year"],res[f"change_{level}"]/res["active"],label=level)
plt.legend()
plt.ylabel("Share of population who moved")
plt.xlabel("Year")


# I don't use this part, but this aggregates the number of moves across multiple years.

# In[61]:


# calculating whether people moved between given years
start_year = 2011
end_year = 2021

base_data = pl.read_csv(f'data/location_change_{start_year}_last_year.csv.gz',columns=["id","label"])

for year in range(start_year+1,end_year+1):
    print(year, end=", ")
    move_data = pl.read_csv(f'data/location_change_{year}_last_year.csv.gz').with_columns(pl.col(f"change_{level}")*pl.col("change_address_id").alias(f"change_{level}") for level in ["gemeente","wijk","buurt"])
    base_data = base_data.join(move_data,on=["id","label"],suffix=f"_{year}")

move = base_data.with_columns(
    (pl.sum_horizontal(sel.contains("gemeente")) > 1).cast(pl.Int8).alias(f"move")
).select(
    pl.col(c) for c in ["id","label","move"]
)

print("Number of total moves:",move[f"move"].sum())
print("Writing...")
move.write_csv(f"move_gemeente_{start_year}_{end_year}.csv")
print("Done.")

