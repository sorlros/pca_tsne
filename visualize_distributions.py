import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from data_preprocessing import load_data

# --- 설정값 ---
# 비교하고 싶은 PCA 차원 수 (앞서 그래프에서 성능이 좋았던 값 선택, 예: 10 or 50)
TARGET_DIM = 50 
FIXED_K = 2

def compare_prediction_vs_truth():
    # 1. 데이터 로드
    scaled_data, original_data = load_data()
    y_true = original_data['activity'] # 정답 레이블
    
    # 2. PCA 적용
    pca = PCA(n_components=TARGET_DIM)
    pca_data = pca.fit_transform(scaled_data)
    
    # 3. K-Means 실행
    kmeans = KMeans(n_clusters=FIXED_K, random_state=42, n_init='auto')
    y_pred = kmeans.fit_predict(pca_data)
    
    # 4. 시각화를 위한 데이터프레임 생성
    # 그림은 항상 PC1, PC2 (2차원) 위에서 그립니다.
    df_viz = pd.DataFrame({
        'PC1': pca_data[:, 0],
        'PC2': pca_data[:, 1],
        'Prediction': y_pred,       # 예측값 (0, 1)
        'Truth': y_true             # 실제값 (Walking, Sitting...)
    })

    # 5. 그래프 그리기 (Side-by-Side 비교)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # --- (왼쪽) K-Means 예측 결과 ---
    sns.scatterplot(
        data=df_viz, x='PC1', y='PC2', 
        hue='Prediction',      # 색상 기준: 예측 라벨
        palette=['#1f77b4', '#ff7f0e'], # 파랑, 주황
        alpha=0.6, s=15, ax=axes[0]
    )
    axes[0].set_title(f'K-Means Prediction (K={FIXED_K})\n(Data: PCA {TARGET_DIM} Dims)', fontsize=15, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.3)

    # --- (오른쪽) 실제 정답 (Ground Truth) ---
    # 실제 행동은 6가지이므로 색상이 6개로 나옵니다.
    sns.scatterplot(
        data=df_viz, x='PC1', y='PC2', 
        hue='Truth',           # 색상 기준: 실제 정답
        palette='tab10',       # 다양한 색상 팔레트
        alpha=0.6, s=15, ax=axes[1]
    )
    axes[1].set_title('Ground Truth (Actual Activities)', fontsize=15, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.3)
    
    # 범례 위치 조정 (그래프 밖으로 뺄 수도 있음)
    axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    compare_prediction_vs_truth()