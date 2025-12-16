from matplotlib import pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from data_preprocessing import load_data
from principal_component_analysis import change_nclusters

# 1. 데이터 로드
scaled_data, original_data = load_data()

# 2. PCA: 10차원으로 축소 (정보 손실 최소화)
pca = PCA(n_components=10)
principal_components = pca.fit_transform(scaled_data)

# 컬럼명 생성 (PC1 ~ PC10)
cols = [f"PC{i+1}" for i in range(10)]
df_pca = pd.DataFrame(data=principal_components, columns=cols)

print(f"누적 설명 분산 비율 (10차원): {pca.explained_variance_ratio_.sum():.4f}")
# 예: 0.85xx (85% 설명)

# 3. K-Means: 10차원 데이터로 학습
optimal_k = 2
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
cluster_labels = kmeans.fit_predict(df_pca)

# 평가 지표
inertia_value = kmeans.inertia_
print(f"Inertia (Inertia): {inertia_value:.4f}")

sil_score = silhouette_score(df_pca, cluster_labels)
print(f"Silhouette Score: {sil_score:.4f}")
# 4. 결과 저장 및 분석
# (1) 해석용: 원본 데이터에 라벨 추가 (정답과 비교를 위해 필수)
original_data["cluster_pca_kmeans"] = cluster_labels 

# (2) 시각화용: PCA 데이터에 라벨 추가
df_pca['Cluster'] = cluster_labels

# 5. 분석 결과 출력 (Crosstab)
print(f"클러스터링 레이블 분포:\n{original_data['cluster_pca_kmeans'].value_counts()}")

comparison = pd.crosstab(original_data['activity'], original_data['cluster_pca_kmeans'])
print("\n--- 클러스터와 실제 행동 간의 관계 (Crosstab) ---")
print(comparison)

# 6. 시각화 (Graphing)
# 10차원 데이터지만, 그림은 PC1(X축)과 PC2(Y축)만 사용해서 그립니다.
plt.figure(figsize=(10, 7))
colors = ['#1f77b4', '#ff7f0e'] # 파란색, 주황색

for i in range(optimal_k):
    subset = df_pca[df_pca['Cluster'] == i]
    plt.scatter(
        x=subset['PC1'], # PC1 컬럼 사용
        y=subset['PC2'], # PC2 컬럼 사용
        c=colors[i],
        label=f'Cluster {i}',
        alpha=0.6, edgecolor='k', linewidth=0.5
    )

# 중심점 시각화
# 중심점도 10차원(PC1~PC10) 좌표를 가지고 있으므로, 앞의 2개(0, 1 인덱스)만 슬라이싱해서 그립니다.
cluster_centers = kmeans.cluster_centers_

plt.scatter(
    x=cluster_centers[:, 0], # PC1 축의 중심 좌표
    y=cluster_centers[:, 1], # PC2 축의 중심 좌표
    s=300,                   # 마커 크기 더 키움
    c='red', marker='X', label='Centroids', 
    edgecolor='black', linewidth=2
)

# 그래프 꾸미기
# 설명력(%)은 PCA 객체에서 가져옵니다.
pc1_ratio = pca.explained_variance_ratio_[0] * 100
pc2_ratio = pca.explained_variance_ratio_[1] * 100

plt.title(f'K-Means Results (K={optimal_k}) using 10 PCs (Visualized in 2D)', fontsize=14)
plt.xlabel(f'Principal Component 1 ({pc1_ratio:.1f}%)', fontsize=12)
plt.ylabel(f'Principal Component 2 ({pc2_ratio:.1f}%)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--')

plt.show()

