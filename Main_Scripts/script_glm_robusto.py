"""
Clustering_GLM: GLM por cluster com validação cruzada.

Compatível com a interface usada no script de otimização:
    model = Clustering_GLM(clusterer, distribution)
    model.fit(X, y)
    predictions = model.predict(X_test)
    scores = cross_validation(X, y, clusterer, distribution, n_splits=5)

Principais decisões:
- Padronização ajustada somente no conjunto de treino de cada fold.
- Intercepto explícito.
- Atribuição de novas observações ao centroide mais próximo. Isso também
  funciona com AffinityPropagation, que não implementa predict().
- GLMs regularizados (ridge) para reduzir instabilidade/singularidade.
- Clusters pequenos ou cujo GLM não possa ser ajustado usam o GLM global
  como fallback; a tentativa não é silenciosamente descartada.
- Validação explícita de dados e previsões não finitas.
"""

from copy import deepcopy
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import root_mean_squared_error, pairwise_distances_argmin
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 1203
DEFAULT_ALPHA = 0.01


class Clustering_GLM(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        clusterer,
        distribution,
        alpha=DEFAULT_ALPHA,
        min_cluster_size=None,
        verbose=False,
    ):
        self.clusterer = clusterer
        self.distribution = distribution
        self.alpha = alpha
        self.min_cluster_size = min_cluster_size
        self.verbose = verbose

    @staticmethod
    def _as_dataframe(X, columns=None):
        if isinstance(X, pd.DataFrame):
            result = X.copy()
        else:
            array = np.asarray(X)
            if array.ndim != 2:
                raise ValueError("X precisa ser uma matriz bidimensional.")
            if columns is None:
                columns = [f"x{i}" for i in range(array.shape[1])]
            result = pd.DataFrame(array, columns=columns)

        if columns is not None:
            result = result.loc[:, list(columns)]
        return result

    @staticmethod
    def _as_series(y, index):
        if isinstance(y, pd.Series):
            return y.reset_index(drop=True).astype(float)
        return pd.Series(np.asarray(y, dtype=float).reshape(-1), index=range(len(index)))

    def _validate_xy(self, X, y):
        if X.shape[0] != len(y):
            raise ValueError(
                f"X e y têm quantidades diferentes de linhas: {X.shape[0]} e {len(y)}."
            )
        if X.shape[0] < 2:
            raise ValueError("São necessárias pelo menos duas observações.")
        if X.shape[1] == 0:
            raise ValueError("X não possui features.")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("X contém NaN ou infinito.")
        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError("y contém NaN ou infinito.")

        family_name = self.distribution.__class__.__name__.lower()
        if ("gamma" in family_name or "inversegaussian" in family_name) and (y <= 0).any():
            raise ValueError(
                f"A família {family_name} exige valores estritamente positivos em y."
            )

    def _fit_glm(self, X, y):
        """Ajusta GLM ridge, sem penalizar o intercepto."""
        X_design = sm.add_constant(X, has_constant="add")
        family = deepcopy(self.distribution)
        glm = sm.GLM(y, X_design, family=family)

        # alpha=0 no intercepto; penalização ridge nas features.
        alpha_vector = np.full(X_design.shape[1], float(self.alpha))
        alpha_vector[0] = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = glm.fit_regularized(
                method="elastic_net",
                alpha=alpha_vector,
                L1_wt=0.0,
                maxiter=1000,
                cnvrg_tol=1e-8,
            )

        params = np.asarray(result.params, dtype=float)
        if not np.isfinite(params).all():
            raise ValueError("O GLM produziu coeficientes não finitos.")
        return result

    def fit(self, X, y):
        X = self._as_dataframe(X)
        y = self._as_series(y, X.index)
        X = X.reset_index(drop=True)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self._validate_xy(X, y)

        self.scaler_X_ = StandardScaler()
        X_scaled_array = self.scaler_X_.fit_transform(X)
        X_scaled = pd.DataFrame(
            X_scaled_array,
            columns=X.columns,
            index=X.index,
        )

        self.X_ = X_scaled
        self.y_ = y

        # O GLM global é o fallback para clusters pequenos ou instáveis.
        self.global_model_ = self._fit_glm(X_scaled, y)

        self.clusterer_ = clone(self.clusterer)
        labels = np.asarray(self.clusterer_.fit_predict(X_scaled), dtype=int)
        if labels.shape[0] != len(X_scaled):
            raise ValueError("O clusterer retornou quantidade incorreta de rótulos.")

        self.cluster_labels_ = labels
        self.valid_clusters_ = np.asarray(
            [label for label in np.unique(labels) if label != -1],
            dtype=int,
        )

        if len(self.valid_clusters_) == 0:
            raise ValueError(
                "O algoritmo não produziu clusters válidos (todos os rótulos são -1)."
            )

        self.cluster_centers_ = []
        self.models_ = {}
        self.cluster_sizes_ = {}
        self.fallback_clusters_ = []

        minimum = self.min_cluster_size
        if minimum is None:
            # Evita tentar estimar 72 coeficientes em clusters muito pequenos.
            minimum = max(30, X_scaled.shape[1] + 2)

        for cluster in self.valid_clusters_:
            mask = labels == cluster
            X_cluster = X_scaled.loc[mask]
            y_cluster = y.loc[mask]
            self.cluster_sizes_[int(cluster)] = int(mask.sum())

            # Centroide calculado no espaço padronizado.
            self.cluster_centers_.append(X_cluster.mean(axis=0).to_numpy())

            if len(X_cluster) < minimum:
                self.models_[int(cluster)] = self.global_model_
                self.fallback_clusters_.append(int(cluster))
                if self.verbose:
                    print(
                        f"Cluster {cluster}: {len(X_cluster)} amostras; "
                        "usando GLM global (cluster pequeno)."
                    )
                continue

            try:
                self.models_[int(cluster)] = self._fit_glm(X_cluster, y_cluster)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                self.models_[int(cluster)] = self.global_model_
                self.fallback_clusters_.append(int(cluster))
                if self.verbose:
                    print(
                        f"Cluster {cluster}: falha no GLM local ({exc}); "
                        "usando GLM global."
                    )

        self.cluster_centers_ = np.vstack(self.cluster_centers_)
        self._center_labels_ = self.valid_clusters_.copy()

        if self.verbose:
            print(
                f"Clusters: {len(self.valid_clusters_)} | "
                f"fallbacks: {len(self.fallback_clusters_)} | "
                f"menor cluster: {min(self.cluster_sizes_.values())}"
            )

        return self

    def _assign_clusters(self, X_scaled):
        # Solução uniforme para todos os algoritmos. É especialmente
        # importante porque AffinityPropagation não possui predict().
        nearest = pairwise_distances_argmin(
            X_scaled,
            self.cluster_centers_,
            metric="euclidean",
        )
        return self._center_labels_[nearest]

    def predict(self, X):
        if not hasattr(self, "global_model_"):
            raise RuntimeError("O modelo precisa ser ajustado antes de predict().")

        X = self._as_dataframe(X, columns=self.feature_names_in_)
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("X de previsão contém NaN ou infinito.")

        X_scaled_array = self.scaler_X_.transform(X)
        X_scaled = pd.DataFrame(
            X_scaled_array,
            columns=self.feature_names_in_,
            index=X.index,
        )

        labels = self._assign_clusters(X_scaled)
        predictions = np.empty(len(X_scaled), dtype=float)

        for cluster in np.unique(labels):
            positions = np.flatnonzero(labels == cluster)
            model = self.models_.get(int(cluster), self.global_model_)
            X_part = X_scaled.iloc[positions]
            X_design = sm.add_constant(X_part, has_constant="add")
            pred = np.asarray(model.predict(X_design), dtype=float).reshape(-1)
            predictions[positions] = pred

        # Proteção final: não deixa NaN/inf chegar silenciosamente ao RMSE.
        invalid = ~np.isfinite(predictions)
        if invalid.any():
            fallback = np.asarray(
                self.global_model_.predict(
                    sm.add_constant(X_scaled.iloc[np.flatnonzero(invalid)],
                                    has_constant="add")
                ),
                dtype=float,
            ).reshape(-1)
            predictions[invalid] = fallback

        if not np.isfinite(predictions).all():
            raise ValueError("O modelo produziu previsões NaN ou infinitas.")

        return predictions


def cross_validation(
    X,
    y,
    clusterer,
    distribution,
    random_seed=RANDOM_SEED,
    n_splits=5,
    alpha=DEFAULT_ALPHA,
    min_cluster_size=None,
    verbose=False,
):
    """Validação cruzada; cada fold ajusta scaler, clustering e GLMs do zero."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X))
    X = X.reset_index(drop=True)

    if isinstance(y, pd.Series):
        y = y.reset_index(drop=True).astype(float)
    else:
        y = pd.Series(np.asarray(y, dtype=float).reshape(-1))

    if len(X) != len(y):
        raise ValueError(f"X e y incompatíveis: {len(X)} != {len(y)}.")
    if n_splits < 2 or n_splits > len(X):
        raise ValueError("n_splits deve estar entre 2 e o número de observações.")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    scores = {}

    for fold, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        model = Clustering_GLM(
            clusterer=clone(clusterer),
            distribution=deepcopy(distribution),
            alpha=alpha,
            min_cluster_size=min_cluster_size,
            verbose=verbose,
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        rmse = root_mean_squared_error(y_test, predictions)
        if not np.isfinite(rmse):
            raise ValueError(f"RMSE não finito no fold {fold}: {rmse}")

        scores[fold - 1] = float(rmse)

        if verbose:
            print(
                f"Fold {fold}/{n_splits}: RMSE={rmse:.6f}; "
                f"clusters={len(model.valid_clusters_)}; "
                f"fallbacks={len(model.fallback_clusters_)}"
            )

    fold_values = list(scores.values())
    scores["Mean"] = float(np.mean(fold_values))
    scores["Median"] = float(np.median(fold_values))
    return scores
