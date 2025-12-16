import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.discriminant_analysis import StandardScaler
from sklearn.metrics import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    silhouette_score
)

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
# pd.set_option('display.width', None)

def load_data():
    data = pd.read_csv("train.csv")

    new_data = data.drop(columns=["activity", "rn"])

    scaler = StandardScaler()
    new_data_scaled = scaler.fit_transform(new_data)
    print(new_data.info())
    # print(new_data.describe().loc['std'])
    return new_data_scaled, data

load_data()
