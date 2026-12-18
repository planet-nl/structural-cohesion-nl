#!/usr/bin/env python
# coding: utf-8

# In this notebook, we look at a 50k sample of people, and investigate how their egonetworks change over time.
# 
# ### Egonetwork timeline evolution
# 
# First, we calculate the degree and the clustering coefficient + excess closure for each year, then have a look at the timeline of these metrics.
# We normalize the metrics so that 2010 is the baseline, and subsequent years are measured with the relative change compared to 2010, then cluster the timeline shapes with k-means clustering.
# 
# The second largest group is that of stable relative degree and decreasing relative excess closure.
# 
# We plot the composition of the egos (age, migration background, income) who belong to this selected group.

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
plt.rcParams["font.size"] = 20
import matplotlib.ticker as mtick

from sklearn.cluster import KMeans
from scipy.sparse import load_npz

import polars as pl
from copy import deepcopy
import glob  # RR2: find the latest panel file


# In[2]:


random_seed = 2


# In[3]:


all_data = pd.read_csv(sorted(glob.glob("data/all_data_lagvars_t_*.csv.gz"))[-1])  # RR2: panel from code/03 (CPNN networks)
all_data.head()


# ## Clustering excess closure

# In[4]:


# timeline of people for whom we have data for all years
full_data = all_data.pivot_table(index="label",columns="year",values="excess_closure").dropna()
mask = np.ones(full_data.shape[0]).astype(bool)

for c in full_data.columns:
    mask &= (full_data[c]>0) & (full_data[c]<1)
full_data=full_data[mask]

sample_size=full_data.shape[0]
timelines_sample = full_data.sample(sample_size)
X = timelines_sample.values

# divide by initial EC and subtract 1 to cluster percentages
X = X/np.outer(X[:,0],np.ones((X.shape[1],1)))-np.ones(np.shape(X))


# In[5]:


# finding the optimal number of clusters
from sklearn.metrics import davies_bouldin_score as eval_metric

k_range = range(1,15)
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k,random_state=random_seed)
    cluster_labels = kmeans.fit_predict(X)
    # silhouette_avg = eval_metric(X,cluster_labels)
    if k==1:
        norm = kmeans.inertia_
    silhouette_scores.append(kmeans.inertia_ / norm)

plt.plot(k_range[1:],np.diff(silhouette_scores),'bo-')
print("Which is the number of clusters, which if we increase by 1, the WCCS decreases by less than 1%?")
k_optimal = k_range[np.where(pd.Series(np.diff(silhouette_scores))>-0.01)[0][0]]
print(k_optimal)
plt.hlines(-0.01,2,15,'r')


# In[6]:


# clustering changes
est = KMeans(n_clusters=k_optimal,random_state=random_seed)
est.fit(X)
# relabel to have largest cluster as 0
relabel = dict(zip(pd.Series(est.labels_).value_counts().index,range(len(est.labels_))))
csize_original = pd.Series(est.labels_).value_counts().to_dict()
csize = {relabel[k]:v for k,v in csize_original.items()}

fig,ax=plt.subplots(1,1,figsize=(10,7))
clust_res = []
for i,row in enumerate(est.cluster_centers_):
    if csize.get(relabel[i])>= 10:
        plt.plot(timelines_sample.columns,row,label=f"C{relabel[i]}, #={csize.get(relabel[i])}",lw=csize.get(relabel[i])/sample_size*30)
    clust_res.append(
        {
            "year" : timelines_sample.columns,
            "cluster_center" : row,
            "cluster_label" : [f"C{relabel[i]}"]*len(row),
            "number_of_people" : [csize.get(relabel[i])]*len(row)
        }
    )
plt.legend(ncol=3,fontsize=10)
plt.ylim(-1,4)

relative_EC_cluster_labels = dict(zip(timelines_sample.index,[relabel[i] for i in est.labels_]))



# In[7]:


closure_clustering_results = pd.concat([pd.DataFrame(c) for c in clust_res]).pivot_table(index=["cluster_label","number_of_people"],columns="year",values="cluster_center").reset_index()
print(closure_clustering_results["number_of_people"].sum())
closure_clustering_results.query("number_of_people>10").to_csv("data/clustering_closure_results.csv",index=False,header=True)  # RR2: uncommented


# ## Clustering degree timelines

# In[8]:


# timeline of people for whom we have data for all years
full_data = all_data.pivot_table(index="label",columns="year",values="degree_total").dropna()
print(full_data.shape)
mask = np.ones(full_data.shape[0]).astype(bool)
for c in full_data.columns:
    mask &= full_data[c]>0
full_data=full_data[mask]
print(full_data.shape)

sample_size=full_data.shape[0]
timelines_sample = full_data.sample(sample_size)
X = timelines_sample.values

# divide by initial degree and subtract 1 to cluster percentages
X = X/np.outer(X[:,0],np.ones((X.shape[1],1)))-np.ones(np.shape(X))


# In[9]:


from sklearn.metrics import davies_bouldin_score as eval_metric

k_range = range(1,15)
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k,random_state=random_seed)
    cluster_labels = kmeans.fit_predict(X)
    # silhouette_avg = eval_metric(X,cluster_labels)
    if k==1:
        norm = kmeans.inertia_
    silhouette_scores.append(kmeans.inertia_ / norm)

plt.plot(k_range[1:],np.diff(silhouette_scores),'bo-')
print("Which is the number of clusters, which if we increase by 1, the WCCS decreases by less than 1%?")
k_optimal = k_range[np.where(pd.Series(np.diff(silhouette_scores))>-0.01)[0][0]]
print(k_optimal)
plt.hlines(-0.01,2,15,'r')


# In[10]:


# clustering changes
est = KMeans(n_clusters=k_optimal,random_state=random_seed)
est.fit(X)
# relabel to have largest cluster as 0
relabel = dict(zip(pd.Series(est.labels_).value_counts().index,range(len(est.labels_))))
csize_original = pd.Series(est.labels_).value_counts().to_dict()
csize = {relabel[k]:v for k,v in csize_original.items()}

fig,ax=plt.subplots(1,1,figsize=(10,7))
degree_res = []
for i,row in enumerate(est.cluster_centers_):
    if csize.get(relabel[i])>= 10:
        plt.plot(timelines_sample.columns,row,label=f"C{relabel[i]}, #={csize.get(relabel[i])}",lw=csize.get(relabel[i])/sample_size*30)
    degree_res.append(
        {
            "year" : timelines_sample.columns,
            "cluster_center" : row,
            "cluster_label" : [f"C{relabel[i]}"]*len(row),
            "number_of_people" : [csize.get(relabel[i])]*len(row)
        }
    )
plt.legend(ncol=3,fontsize=10)

relative_degree_cluster_labels = dict(zip(timelines_sample.index,[relabel[i] for i in est.labels_]))


# In[11]:


degree_clustering_results = pd.concat([pd.DataFrame(c) for c in degree_res]).pivot_table(index=["cluster_label","number_of_people"],columns="year",values="cluster_center").reset_index()
print(degree_clustering_results["number_of_people"].sum())
degree_clustering_results.query("number_of_people>10").to_csv("data/clustering_degree_results.csv",index=False,header=True)  # RR2: uncommented


# ## Combination of degree and closure timeline clusteringss

# In[12]:


from matplotlib.colors import LogNorm


# In[13]:


cluster_labels = pd.DataFrame([relative_EC_cluster_labels,relative_degree_cluster_labels]).T.dropna()
cluster_labels.columns = ["EC","degree"]


# In[15]:


cluster_labels.to_csv("data/cluster_labels_2026_09_06.csv")


# In[17]:


p = pd.DataFrame(cluster_labels.reset_index().groupby(["EC","degree"])["index"].count().where(lambda x: x>10,0)).reset_index().pivot_table(index="degree",columns="EC",values="index").fillna(0)
p.index = p.index.map(lambda i: f"dC{i:.0f}")
p.columns = p.columns.map(lambda i: f"cC{i:.0f}")
# del p["cC7"], p["cC8"]
display((p==0).sum(axis=0))
display((p==0).sum(axis=1))
display(p)
p.to_csv("data/clustering_degree_closure_pivot.csv",index=True,header=True)  # RR2: uncommented


# In[18]:


# combining cluster labels and counting how many people fall into the cluster label combinations
# most people are in the "stable degree" / "decreasing EC" group

cluster_matrix = cluster_labels.reset_index().pivot_table(index="degree",columns="EC",values="index",aggfunc="count").fillna(0) / len(cluster_labels.index)
a = plt.imshow(cluster_matrix,norm=LogNorm(vmin=0.001))
plt.xlabel("EC cluster label")
plt.ylabel("Degree cluster label")
plt.colorbar(a)


# In[42]:


selected_population = cluster_labels.query("EC==0").query("degree==0").index


# In[43]:


cluster_labels


# In[44]:


bins = [0,18,40,65,140]
all_data["age_group_large"] = all_data["age"].map(lambda x: np.digitize(x,bins))


# In[45]:


cols = ["age_group_large","household_income_quartile","is_migrant"]
titles = dict(zip(cols,["Age", "Household income", "Is migrant"]))
population_data = all_data[(all_data["year"]==2011)].set_index("label")[cols].dropna()
sample_data = all_data[(all_data["year"]==2011)].set_index("label").loc[selected_population][cols].dropna()

legend_keys = {
    "age_group_large": {
        1:r" 0$-$18",
        2:r"19$-$40",
        3:r"41$-$65",
        4:r"66$-$"
    },
    "household_income_quartile":{
        1.0:"Q1",
        2.0:"Q2",
        3.0:"Q3",
        4.0:"Q4"
    },
    "is_migrant":{
        0.0:"Native",
        1.0:"Migrant",
    }
}

fig,axs = plt.subplots(3,1,figsize=(12,10))
for i,c in enumerate(cols):
    d1 = population_data[c].value_counts() / population_data.shape[0]
    d2 = sample_data[c].value_counts() / sample_data.shape[0]
    d = pd.DataFrame([d1,d2],index=["Population","Selected group"]).T.sort_index().T
    d.columns = d.columns.map(legend_keys[c])
    num_groups = len(d.columns)
    colors = plt.cm.Blues(np.linspace(0.3,0.8,num_groups)[::-1])
    ax = axs[i]
    d.loc[::-1].plot.barh(stacked=True,ax=ax,legend=False,color=colors)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Share of population")
    ax.set_title(titles.get(c))
    ax.legend(loc="upper left",bbox_to_anchor=(1,1),frameon=False)
fig.subplots_adjust(hspace=3)
fig.tight_layout()
fig.savefig("output_control_2025_10/clustering_selected_group_composition.png",dpi=300,bbox_inches="tight")

print(population_data.shape)
print(sample_data.shape)


# In[46]:


p


# In[22]:


p/p.sum(axis=0)


# In[24]:


sample_data["is_migrant"].value_counts()


# ## Layer changes

# In[25]:


colors = plt.get_cmap('Blues')(np.linspace(0.2,0.7,3))


# In[28]:


diff = all_data[(all_data["year"]==2011)].set_index("label").join(all_data[(all_data["year"]==2021)].set_index("label"),lsuffix="_2011",rsuffix="_2021")
diff["excess_closure_diff"] = diff["excess_closure_2021"] - diff["excess_closure_2011"]


# In[34]:


sample_50k = pd.read_csv("data/sample_50k.csv",index_col=0, header=0)
mapping = pl.read_csv("H://shared_data//2010//V2//nodes.csv.gz",columns=["label","id"])
sample_50k = pl.DataFrame(sample_50k).join(mapping,how="left",on="label").with_row_index(name="ego_network_id")
display(sample_50k.head())
sample_50k = sample_50k.to_pandas()


# In[30]:


import json


# In[32]:


layer_to_binary = pd.read_csv("G:\\DataStorage\\CPNN\\edges_5layers\\2011\\layers.csv")  # RR2: CPNN layer codes
layer_to_binary = layer_to_binary.set_index("label")["binary"].to_dict()  # RR2: old "colleauge" renaming removed
print(json.dumps(layer_to_binary,indent=4))


# In[31]:


# loading egonetworks of 50k sample for each year
ego_networks = {}
for year in range(2010,2022):
    ego_networks[year] = load_npz(f"data/egonetworks_{year}_undirected.npz")


# In[35]:


selected_population_50k_index = sample_50k.set_index("label").loc[selected_population]["ego_network_id"].tolist()
# calculations for active / passive rewiring strategies
alter_changes = []
alter_changes_00_cluster = []
for layer,binnum in layer_to_binary.items():
    for year in range(2011,2022):
        network_new = deepcopy(ego_networks[year])
        network_old = deepcopy(ego_networks[year-1])

        network_new.data = np.array((network_new.data & binnum) > 0, dtype="int")
        network_old.data = np.array((network_old.data & binnum) > 0, dtype="int")

        network_new.eliminate_zeros()
        network_old.eliminate_zeros()

        difference = 2*network_new - network_old
        
        # the 50k sample
        total = np.array(network_old.sum(axis=1).T)[0]
        gain = np.array((difference == 2).sum(axis=1).T)[0]
        loss = np.array((difference == -1).sum(axis=1).T)[0]
        same = np.array((difference == 1).sum(axis=1).T)[0]

        # the 00 cluster
        total_00 = np.array(network_old[selected_population_50k_index,:].sum(axis=1).T)[0]
        gain_00 = np.array((difference[selected_population_50k_index,:] == 2).sum(axis=1).T)[0]
        loss_00 = np.array((difference[selected_population_50k_index,:] == -1).sum(axis=1).T)[0]
        same_00 = np.array((difference[selected_population_50k_index,:] == 1).sum(axis=1).T)[0]

        for count, name in zip([gain, loss, same, total],["gain", "loss", "same", "total", "layer"]):
            alter_changes.extend([(year,p,c,name, layer) for p,c in zip(sample_50k,count)])
        for count, name in zip([gain_00, loss_00, same_00, total_00],["gain", "loss", "same", "total", "layer"]):
            alter_changes_00_cluster.extend([(year,p,c,name, layer) for p,c in zip(selected_population,count)])

alter_changes = pd.DataFrame(alter_changes,columns=["year","label","count","change_type","layer"])
alter_changes.head()
alter_changes_00_cluster = pd.DataFrame(alter_changes_00_cluster,columns=["year","label","count","change_type","layer"])


# In[36]:


change = {}
for ct in ["gain", "loss", "same", "total"]:
    change[ct] = {}
    for layer in layer_to_binary:
        change[ct][layer] = alter_changes.query(f"change_type=='{ct}'").query(f"layer=='{layer}'").pivot_table(index="label",columns="year",values="count")


# In[37]:


change_00 = {}
for ct in ["gain", "loss", "same", "total"]:
    change_00[ct] = {}
    for layer in layer_to_binary:
        change_00[ct][layer] = alter_changes_00_cluster.query(f"change_type=='{ct}'").query(f"layer=='{layer}'").pivot_table(index="label",columns="year",values="count")


# In[38]:


change_agg = []
change_percent = deepcopy(change)
for ct in ["gain", "loss", "same"]:
    for layer in layer_to_binary:
        percent = change[ct][layer] / change["total"][layer]
        # no alters no gain
        mask = (change[ct][layer] == 0) & (change["total"][layer]==0)
        percent[mask] = np.nan
        # no alters to some alters will be nan
        mask = (change[ct][layer] > 0) & (change["total"][layer]==0)
        percent[mask] = np.nan
        # if work layer is sampled, omit
        if layer == "work":
            mask =  (change["total"][layer]==100)
            percent[mask] = np.nan
        # print(ct, layer, pd.isna(percent).sum())
        change_percent[ct][layer] = percent
        temp = percent.mean().to_dict()
        change_agg.extend([[ct,layer,year,m] for year, m in temp.items()])
change_agg = pd.DataFrame(change_agg,columns = ["change_type","layer","year","mean_percent"])


# In[39]:


change_00_agg = []
change_00_percent = deepcopy(change_00)
for ct in ["gain", "loss", "same"]:
    for layer in layer_to_binary:
        percent = change_00[ct][layer] / change_00["total"][layer]
        # no alters no gain
        mask = (change_00[ct][layer] == 0) & (change_00["total"][layer]==0)
        percent[mask] = np.nan
        # no alters to some alters will be nan
        mask = (change_00[ct][layer] > 0) & (change_00["total"][layer]==0)
        percent[mask] = np.nan
        # if work layer is sampled, omit
        if layer == "work":
            mask =  (change_00["total"][layer]==100)
            percent[mask] = np.nan
        # print(ct, layer, pd.isna(percent).sum())
        change_00_percent[ct][layer] = percent
        temp = percent.mean().to_dict()
        change_00_agg.extend([[ct,layer,year,m] for year, m in temp.items()])
change_00_agg = pd.DataFrame(change_00_agg,columns = ["change_type","layer","year","mean_percent"])


# In[40]:


fig,axs = plt.subplots(1,3,figsize=(20,7))

for ct,ax in zip(["gain","loss","same"],axs):
    change_agg.query(f"change_type=='{ct}'").pivot_table(index="layer",columns="year",values="mean_percent").T.plot(ax=ax,color=['b','r','k','g','m'])
    change_00_agg.query(f"change_type=='{ct}'").pivot_table(index="layer",columns="year",values="mean_percent").T.plot(ax=ax,style='--',color=['b','r','k','g','m'],legend=False)
    ax.set_title(ct)


# In[41]:


fig,axs = plt.subplots(5,3,figsize=(20,12))

for i,ct in enumerate(["gain","loss","same"]):
    for j,layer in enumerate(layer_to_binary.keys()):
        y,x = np.histogram(change_00_percent[ct][layer][2021],range=(0,1.4),bins=15,density=True)
        axs[j,i].plot(x[1:],y,label="50k")
        y,x = np.histogram(change_percent[ct][layer][2021],range=(0,1.4),bins=15,density=True)
        axs[j,i].plot(x[1:],y,label="00")
        # axs[j,i].set_ylim(0,25000)
        if j==0:
            axs[j,i].set_title(ct)
        if i==0:
            axs[j,i].set_ylabel(layer)
        if i==2 and j==0:
            axs[j,i].legend(ncol=2,frameon=False)
        axs[j,i].set_ylim(0,10)

