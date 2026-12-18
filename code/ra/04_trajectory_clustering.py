r"""
04_trajectory_clustering.py (runs inside the CBS Remote Access environment)

Clusters the trajectories of excess closure and of degree of the residents observed
in every year of 2011-2021 with k-means. Trajectories are relative to the first year; the number
of clusters is the smallest k for which one more cluster lowers the normalized
inertia by less than 1%. Persons with excess closure of 0 or 1 in any year are left
out of the closure clustering, and persons with degree 0 out of the degree clustering.

Input
  data/panel_{date}.csv.gz                     panel from 03_build_panel.py

Outputs (data/), used for Fig. 3
  clustering_closure_results.csv               average closure trajectory and size per cluster
  clustering_degree_results.csv                average degree trajectory and size per cluster
  clustering_degree_closure_pivot.csv          number of persons per degree and closure cluster

Next: 05_descriptive_output.py
"""

# %%


import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
import glob


# %%


random_seed = 2


# %%


all_data = pd.read_csv(sorted(glob.glob("data/panel_*.csv.gz"))[-1])  # latest panel from 03_build_panel.py
all_data = all_data[all_data["year"] >= 2011]  # study period 2011-2021: trajectories relative to 2011


# ## Clustering excess closure

# %%


# timeline of people for whom we have data for all years
full_data = all_data.pivot_table(index="label",columns="year",values="excess_closure").dropna()
mask = np.ones(full_data.shape[0]).astype(bool)

for c in full_data.columns:
    mask &= (full_data[c]>0) & (full_data[c]<1)
full_data=full_data[mask]

sample_size=full_data.shape[0]
timelines_sample = full_data.sample(sample_size, random_state=random_seed)  # seeded shuffle: KMeans init depends on row order
X = timelines_sample.values

# divide by initial EC and subtract 1 to cluster percentages
X = X/np.outer(X[:,0],np.ones((X.shape[1],1)))-np.ones(np.shape(X))


# %%


# finding the optimal number of clusters
k_range = range(1,15)
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k,random_state=random_seed)
    cluster_labels = kmeans.fit_predict(X)
    if k==1:
        norm = kmeans.inertia_
    silhouette_scores.append(kmeans.inertia_ / norm)

print("Which is the number of clusters, which if we increase by 1, the WCCS decreases by less than 1%?")
k_optimal = k_range[np.where(pd.Series(np.diff(silhouette_scores))>-0.01)[0][0]]
print(k_optimal)


# %%


# clustering changes
est = KMeans(n_clusters=k_optimal,random_state=random_seed)
est.fit(X)
# relabel to have largest cluster as 0
relabel = dict(zip(pd.Series(est.labels_).value_counts().index,range(len(est.labels_))))
csize_original = pd.Series(est.labels_).value_counts().to_dict()
csize = {relabel[k]:v for k,v in csize_original.items()}

clust_res = []
for i,row in enumerate(est.cluster_centers_):
    clust_res.append(
        {
            "year" : timelines_sample.columns,
            "cluster_center" : row,
            "cluster_label" : [f"C{relabel[i]}"]*len(row),
            "number_of_people" : [csize.get(relabel[i])]*len(row)
        }
    )

relative_EC_cluster_labels = dict(zip(timelines_sample.index,[relabel[i] for i in est.labels_]))


# %%


closure_clustering_results = pd.concat([pd.DataFrame(c) for c in clust_res]).pivot_table(index=["cluster_label","number_of_people"],columns="year",values="cluster_center").reset_index()
print(closure_clustering_results["number_of_people"].sum())
closure_clustering_results.query("number_of_people>10").to_csv("data/clustering_closure_results.csv",index=False,header=True)


# ## Clustering degree timelines

# %%


# timeline of people for whom we have data for all years
full_data = all_data.pivot_table(index="label",columns="year",values="degree_total").dropna()
print(full_data.shape)
mask = np.ones(full_data.shape[0]).astype(bool)
for c in full_data.columns:
    mask &= full_data[c]>0
full_data=full_data[mask]
print(full_data.shape)

sample_size=full_data.shape[0]
timelines_sample = full_data.sample(sample_size, random_state=random_seed)  # seeded shuffle: KMeans init depends on row order
X = timelines_sample.values

# divide by initial degree and subtract 1 to cluster percentages
X = X/np.outer(X[:,0],np.ones((X.shape[1],1)))-np.ones(np.shape(X))


# %%


k_range = range(1,15)
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k,random_state=random_seed)
    cluster_labels = kmeans.fit_predict(X)
    if k==1:
        norm = kmeans.inertia_
    silhouette_scores.append(kmeans.inertia_ / norm)

print("Which is the number of clusters, which if we increase by 1, the WCCS decreases by less than 1%?")
k_optimal = k_range[np.where(pd.Series(np.diff(silhouette_scores))>-0.01)[0][0]]
print(k_optimal)


# %%


# clustering changes
est = KMeans(n_clusters=k_optimal,random_state=random_seed)
est.fit(X)
# relabel to have largest cluster as 0
relabel = dict(zip(pd.Series(est.labels_).value_counts().index,range(len(est.labels_))))
csize_original = pd.Series(est.labels_).value_counts().to_dict()
csize = {relabel[k]:v for k,v in csize_original.items()}

degree_res = []
for i,row in enumerate(est.cluster_centers_):
    degree_res.append(
        {
            "year" : timelines_sample.columns,
            "cluster_center" : row,
            "cluster_label" : [f"C{relabel[i]}"]*len(row),
            "number_of_people" : [csize.get(relabel[i])]*len(row)
        }
    )

relative_degree_cluster_labels = dict(zip(timelines_sample.index,[relabel[i] for i in est.labels_]))


# %%


degree_clustering_results = pd.concat([pd.DataFrame(c) for c in degree_res]).pivot_table(index=["cluster_label","number_of_people"],columns="year",values="cluster_center").reset_index()
print(degree_clustering_results["number_of_people"].sum())
degree_clustering_results.query("number_of_people>10").to_csv("data/clustering_degree_results.csv",index=False,header=True)


# ## Combination of degree and closure timeline clusterings

# %%


cluster_labels = pd.DataFrame([relative_EC_cluster_labels,relative_degree_cluster_labels]).T.dropna()
cluster_labels.columns = ["EC","degree"]


# %%


p = pd.DataFrame(cluster_labels.reset_index().groupby(["EC","degree"])["index"].count().where(lambda x: x>10,0)).reset_index().pivot_table(index="degree",columns="EC",values="index").fillna(0)
p.index = p.index.map(lambda i: f"dC{i:.0f}")
p.columns = p.columns.map(lambda i: f"cC{i:.0f}")
p.to_csv("data/clustering_degree_closure_pivot.csv",index=True,header=True)
