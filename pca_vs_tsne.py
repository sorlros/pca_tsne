import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import seaborn as sns

# 1. Data Loading and Sampling (Consistent with previous analysis)
df = pd.read_csv('train.csv')
np.random.seed(42)
df_sample = df.sample(n=1000, random_state=42)

# 2. Extract and Encode 'activity' (True Labels)
true_labels_obj = df_sample['activity']
le = LabelEncoder()
true_labels_numeric = le.fit_transform(true_labels_obj)
activity_names = le.classes_ # Get the actual activity names

# 3. Prepare Features (without 'rn' and 'activity')
data_features = df_sample.drop(['rn', 'activity'], axis=1)

# 4. Standardization
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_features)

# 5. PCA (2D) for Visualization
pca = PCA(n_components=2, random_state=42)
pca_result = pca.fit_transform(data_scaled)

# 6. K-Means Clustering (k=2) on PCA results
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
# Clustering is performed on the 2D PCA results
kmeans_labels = kmeans.fit_predict(pca_result) 

# 7. Clustering Performance Comparison (ARI)
# Compare K-Means labels (unsupervised) with True Activity labels (supervised)
ari_score = adjusted_rand_score(true_labels_numeric, kmeans_labels)

# 8. Visualization - Swapping left and right plots
plt.figure(figsize=(15, 6))

# **Plot 1 (New Left): PCA 2D, Colored by True Activity Labels (Ground Truth)**
plt.subplot(1, 2, 1) # Position 1 (Left)
scatter1 = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=true_labels_numeric, cmap='Set1', alpha=0.6, s=15)
plt.title(f'PCA 2D Projection (Features Only)\nColored by True Activity Labels\nARI Score: {ari_score:.4f}')
plt.xlabel('PC 1')
plt.ylabel('PC 2')

# Create custom colorbar for activity names
cbar = plt.colorbar(scatter1, ticks=np.arange(len(activity_names)))
cbar.set_label('True Activity Label')
cbar.ax.set_yticklabels(activity_names, rotation=45, ha='right')


# **Plot 2 (New Right): PCA 2D, Colored by K-Means Clusters (Unsupervised Result)**
plt.subplot(1, 2, 2) # Position 2 (Right)
scatter2 = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=kmeans_labels, cmap='viridis', alpha=0.6, s=15)
plt.title(f'PCA 2D Projection (Features Only)\nColored by K-Means Clusters (k=2)')
plt.xlabel('PC 1')
plt.ylabel('PC 2')
plt.colorbar(scatter2, label='K-Means Cluster')


plt.tight_layout()
plt.savefig('pca_kmeans_vs_true_activity_swapped.png')

print("그래프의 좌우가 바뀌어 'pca_kmeans_vs_true_activity_swapped.png'로 저장되었습니다.")