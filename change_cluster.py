# from matplotlib import pyplot as plt
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer
from data_preprocessing import load_data
from sklearn.metrics import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    silhouette_score
)
from sklearn.datasets import make_blobs
# from matplotlib import plt

scaled_data, original_data = load_data()

# 엘보우 방법을 통해 최적의 클러스터 개수 찾기
inertia = [] # 오차(Inertia) 값을 저장할 리스트
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia (WCSS)')
plt.xticks(k_range)
plt.grid()
plt.show() 

def change_nclusters(num):
    kmeans = KMeans(n_clusters=num, random_state=42)
    kmeans.fit(scaled_data)
    y_clust = kmeans.labels_

    print("### Clustering Performance Metrics (Unsupervised) ###")
    print("-" * 40)
    print(f"1. Inertia (WCSS): {kmeans.inertia_:.4f}")
    sil_score = silhouette_score(scaled_data, y_clust, metric='euclidean')
    print(f"2. Silhouette Score: {sil_score:.4f}")
    print("-" * 40)
    only_kmeans_inertia = f"{kmeans.inertia_:.4f}"
    only_kmeans_sulhouette = f"{sil_score:.4f}"
    return [only_kmeans_inertia, only_kmeans_sulhouette]

change_nclusters(2)