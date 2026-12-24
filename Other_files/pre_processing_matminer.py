import pandas as pd
import numpy as np

from pymatgen.core import Composition

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import VarianceThreshold

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


df = pd.read_csv("../data/df_matminer.csv").drop(columns=['Unnamed: 0', "composition"])

y = df['critical_temp']
X = df.drop(columns=['critical_temp'])

def get_chemical_system(formula: str) -> str:
    comp = Composition(formula)
    elements = sorted([str(el) for el in comp.elements])
    return "-".join(elements)

df["group"] = df["material"].apply(get_chemical_system)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["group"]))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

X_train = X_train.drop(columns=['material'])
X_test = X_test.drop(columns=['material'])


LIMIT = 0.001

minmax = MinMaxScaler()
X_train_01 = minmax.fit_transform(X_train)

vt = VarianceThreshold(threshold=LIMIT)
vt.fit(X_train_01)

cols_to_keep = X_train.columns[vt.get_support()]
X_train = X_train[cols_to_keep]


METHOD = "pearson"
THRESHOLD = 0.95

corr_matrix = X_train.corr(method=METHOD).abs()
upper_tri = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

cols_to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > THRESHOLD)]
X_train = X_train.drop(columns=cols_to_drop)

def vif_selection(df_features, limiar_vif=10):
    """Make feature selection by VIF.

    Args:
      df_features: DataFrame that contains the features.
      limiar_vif: VIF threshold value. Positive number. Usually 5 or 10.

    Returns:
      DataFrame with the selected features (without the constant column).
    """

    df = df_features.copy()

    while True:
        df_ = sm.add_constant(df)  # necess�rio para o VIF do statsmodels

        vif = pd.Series(
            [variance_inflation_factor(df_.values, i) for i in range(df_.shape[1])],
            index=df_.columns,
        ).drop("const")  # ignora o VIF da constante

        if vif.max() < limiar_vif:
            break

        df = df.drop(columns=[vif.idxmax()])

    return df


df_vif = vif_selection(X_train)
df_vif.to_csv("df_vif.csv", index=False)
