import sys

sys.path.append(
    r"C:\Users\julia24002\OneDrive - ILUM ESCOLA DE CIÊNCIA\Iniciação Científica\IC---Interpretable-models-for-Tc-prediction\Main_Scripts"
)


import os
import pickle
import gc

import time
import pandas as pd
import numpy as np
import optuna
import statsmodels.api as sm
from optuna import create_study
from sklearn.cluster import (
    AffinityPropagation,
    Birch,
    BisectingKMeans,
    KMeans,
    MeanShift,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.genmod.families.links import (
    Identity,
    InversePower,
    InverseSquared,
    Log,
)

from pymatgen.core import Composition

from script_gam import Clustering_GAM, train_validation

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

now = time.localtime()
data = time.strftime("%d_%m_%Y_%H_%M_%S", now)

TEST_SIZE = 0.1
NUM_FOLDS = 5
N_TRIALS = 100


def create_instance(trial):
    """Create a instance of Clustering_GLM"""

    clusterer_type = trial.suggest_categorical(
        "clusterer",
        ["kmeans", "affinity_propagation", "mean_shift", "bisecting_kmeans", "birch"],
    )

    if clusterer_type == "kmeans":
        n_clusters = trial.suggest_int("n_clusters", 1, 15)
        clusterer = KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            random_state=1203,
        )

    elif clusterer_type == "affinity_propagation":
        damping = trial.suggest_float("damping", 0.5, 1.0)
        # affinity = trial.suggest_categorical("affinity", ["euclidean", "precomputed"])
        clusterer = AffinityPropagation(damping=damping)

    elif clusterer_type == "mean_shift":
        bandwidth = trial.suggest_float("bandwidth", 0.8, 0.9)
        clusterer = MeanShift(bandwidth=bandwidth)

    elif clusterer_type == "bisecting_kmeans":
        n_clusters = trial.suggest_int("n_clusters_bkmeans", 1, 15)
        bisecting_strategy = trial.suggest_categorical(
            "bisecting_strategy", ["biggest_inertia", "largest_cluster"]
        )
        clusterer = BisectingKMeans(
            n_clusters=n_clusters, bisecting_strategy=bisecting_strategy
        )

    elif clusterer_type == "birch":
        n_clusters = trial.suggest_int("n_clusters_birch", 1, 15)
        branching_factor = trial.suggest_int("branching_factor", 50, 1000)
        threshold = trial.suggest_float("threshold", 0.1, 1)
        clusterer = Birch(
            n_clusters=n_clusters,
            branching_factor=branching_factor,
            threshold=threshold,
        )

    distribution_name = trial.suggest_categorical(
        "distribution", ["gamma", "normal", "inv_gauss"]
    )

    if distribution_name == "gamma":
        link_name = "log"

    elif distribution_name == "normal":
        link_name = trial.suggest_categorical(
            "link_gaussian", ["identity", "log"]
        )

    elif distribution_name == "inv_gauss":
        link_name = trial.suggest_categorical(
            "link_inverse_gaussian", ["log", "inverse_squared"]
        )
    
    lam = trial.suggest_float("lam", 1e-2, 1e2, log=True)
    n_splines = trial.suggest_int("n_splines", 5, 25)
    
    return Clustering_GAM(clusterer=clusterer, 
                          distribution=distribution_name, 
                          link = link_name,
                          lam = lam,
                          n_splines= n_splines)

def make_objective(X_train, y_train):
    """Calculates the objective function"""

    def objective(trial):
        model = create_instance(trial)

        try:
            score = train_validation(
                    X=X_train,
                    y=y_train,
                    clusterer=model.clusterer,
                    distribution_name=model.distribution,  
                    link_name=model.link,                   
                    lam=model.lam,
                    n_splines=model.n_splines,
                )

        except ValueError:  # , FloatingPointError):
            raise optuna.exceptions.TrialPruned()
            
        finally:
            del model
            gc.collect

        return score

    return objective


def optimization(X_train, y_train):
    """Make the Optuna study"""

    clusters_study = create_study(
        direction="minimize",
        study_name=f"optimization_clusters_gam_matminer_teste{data}",
        storage=f"sqlite:///optimization_clusters_gam_matminer_teste{data}.db",
        load_if_exists=True,
    )

    objective_fn = make_objective(X_train, y_train)
    clusters_study.optimize(objective_fn, n_trials=N_TRIALS, n_jobs=1, gc_after_trial=True)

    best_trial = clusters_study.best_trial

    parameters_best_trial = best_trial.params
    return parameters_best_trial


if __name__ == "__main__":
    df_vif = pd.read_csv("df_vif.csv")

    df = pd.read_csv("data/df_matminer.csv").drop(
        columns=["Unnamed: 0", "composition"],
        errors="ignore",
    )

    def get_chemical_system(formula: str) -> str:
        comp = Composition(formula)
        elements = sorted(str(el) for el in comp.elements)
        return "-".join(elements)

    df["group"] = df["material"].apply(get_chemical_system)

    y = df["critical_temp"].astype(float)

    X_all = df.drop(
        columns=[
            "critical_temp",
            "material",
            "group",
        ],
        errors="ignore",
    )

    selected_features = df_vif.columns.tolist()

    missing_features = [
        column
        for column in selected_features
        if column not in X_all.columns
    ]

    if missing_features:
        raise ValueError(
            "Features present in df_vif.csv, but absent from "
            f"df_matminer.csv: {missing_features}"
        )

    X_selected = X_all.loc[:, selected_features].copy()

    non_numeric = X_selected.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    if non_numeric:
        raise TypeError(
            f"Non numerical features found: {non_numeric}"
        )

    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, test_idx = next(
        gss.split(
            X_selected,
            y,
            groups=df["group"],
        )
    )

    X_train = (
        X_selected.iloc[train_idx]
        .reset_index(drop=True)
        .astype(float)
    )

    y_train = (
        y.iloc[train_idx]
        .reset_index(drop=True)
        .clip(lower=1e-6)
        .astype(float)
    )

    print("Complete dataset:", len(df), flush=True)
    print("X_train:", X_train.shape, flush=True)
    print("y_train:", y_train.shape, flush=True)
    print(
        "Quantity of selected features:",
        X_train.shape[1],
        flush=True,
    )

    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train and y_train incompatible: "
            f"{len(X_train)} != {len(y_train)}"
        )

    if not np.isfinite(X_train.to_numpy()).all():
        invalid_columns = X_train.columns[
            ~np.isfinite(X_train.to_numpy()).all(axis=0)
        ].tolist()

        raise ValueError(
            f"NaN or infinity in features: {invalid_columns}"
        )

    if not np.isfinite(y_train.to_numpy()).all():
        raise ValueError("y_train contains NaN or infinito.")

    result = optimization(X_train, y_train)

