import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    silhouette_score
)
from data_preprocessing import load_data

# --- 설정값 ---
# PCA 차원 수 리스트 (다양한 차원에서 테스트)
PCA_COMPONENTS_LIST = [2, 5, 10, 20, 50, 100, 200, 300]

def run_comprehensive_evaluation():
    # 1. 데이터 로드
    scaled_data, original_data = load_data()
    
    # 정답 레이블 가져오기
    y_true = original_data['activity']
    
    # 실제 정답 클래스 개수 확인 (보통 HAR 데이터는 6개)
    n_classes = len(np.unique(y_true))
    print(f"Detected Number of True Classes: {n_classes}")
    
    # K-Means의 K 설정
    # 비교를 위해 K를 '실제 클래스 개수'와 맞출지, 아니면 '2개'로 고정할지 선택해야 합니다.
    # 여기서는 지표의 정확한 비교를 위해 실제 클래스 개수로 설정합니다.
    # (원하신다면 이 값을 2로 변경하셔도 됩니다.)
    K_TO_USE = n_classes 
    # K_TO_USE = 2 

    results = []

    print(f"Starting analysis with K={K_TO_USE}...")

    # 2. PCA 차원 수 변화시키며 루프 실행
    for n_comp in PCA_COMPONENTS_LIST:
        print(f"Processing PCA n_components={n_comp}...")
        
        # (1) PCA 적용
        pca = PCA(n_components=n_comp)
        pca_data = pca.fit_transform(scaled_data)
        
        # (2) K-Means 실행
        kmeans = KMeans(n_clusters=K_TO_USE, random_state=42, n_init='auto')
        y_clust = kmeans.fit_predict(pca_data)
        
        # (3) 지표 계산
        # A. Unsupervised Metrics (정답 불필요)
        inertia = kmeans.inertia_
        silhouette = silhouette_score(pca_data, y_clust, metric='euclidean')
        
        # B. Supervised Metrics (정답 필요)
        homo = homogeneity_score(y_true, y_clust)
        comp = completeness_score(y_true, y_clust)
        v_meas = v_measure_score(y_true, y_clust)
        ari = adjusted_rand_score(y_true, y_clust)
        ami = adjusted_mutual_info_score(y_true, y_clust)
        
        # 결과 저장
        results.append({
            'n_components': n_comp,
            'Inertia': inertia,
            'Silhouette': silhouette,
            'Homogeneity': homo,
            'Completeness': comp,
            'V-Measure': v_meas,
            'ARI': ari,
            'AMI': ami
        })

    # 3. 데이터프레임 변환
    df_res = pd.DataFrame(results)
    
    # 4. 시각화 (3개의 그래프로 나누어 표현)
    fig, axes = plt.subplots(3, 1, figsize=(12, 18), sharex=False)

    # X축 눈금 설정용
    x_pos = np.arange(len(PCA_COMPONENTS_LIST))

    # --- 그래프 1: Supervised Metrics (정답 비교) ---
    # 이 지표들은 모두 0~1 사이 값을 가집니다.
    metrics_supervised = ['Homogeneity', 'Completeness', 'V-Measure', 'ARI', 'AMI']
    
    for metric in metrics_supervised:
        axes[0].plot(x_pos, df_res[metric], marker='o', label=metric, linewidth=2)
    
    axes[0].set_title(f'Supervised Clustering Metrics (Comparing with True Labels, K={K_TO_USE})', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Score (0.0 - 1.0)')
    axes[0].set_ylim(0, 1.0)
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.7)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(PCA_COMPONENTS_LIST)

    # --- 그래프 2: Silhouette Score (군집 간 분리도) ---
    axes[1].plot(x_pos, df_res['Silhouette'], marker='s', color='purple', linewidth=2, label='Silhouette Score')
    
    axes[1].set_title('Silhouette Score (Higher is better)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Score (-1.0 - 1.0)')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.7)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(PCA_COMPONENTS_LIST)
    
    # 값 표시
    for i, v in enumerate(df_res['Silhouette']):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha='center', color='purple', fontweight='bold')

    # --- 그래프 3: Inertia (응집도) ---
    axes[2].plot(x_pos, df_res['Inertia'], marker='x', color='red', linewidth=2, label='Inertia')
    
    axes[2].set_title('Inertia (Lower is tighter, but depends on dimension)', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Inertia Value')
    axes[2].set_xlabel('Number of PCA Components')
    axes[2].legend()
    axes[2].grid(True, linestyle='--', alpha=0.7)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(PCA_COMPONENTS_LIST)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_comprehensive_evaluation()