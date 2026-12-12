"""Clustering des actions : K-Means (profils), K-Medoids et CAH (co-mouvements).

Deux représentations des actions :

* **profil** : vecteur d'indicateurs (rendement, volatilité, beta…) standardisés
  -> K-Means, qui travaille dans un espace euclidien ;
* **co-mouvement** : distance de corrélation d_ij = √(2 (1 − ρ_ij)) entre rendements
  quotidiens (Mantegna, 1999). C'est une vraie distance : 0 si ρ = 1, √2 si ρ = 0,
  2 si ρ = −1. Seule une matrice de distances est disponible (pas de coordonnées) :
  on utilise K-Medoids et la CAH.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def correlation_distance(returns: pd.DataFrame) -> pd.DataFrame:
    rho = returns.corr().clip(-1, 1)
    return np.sqrt(2 * (1 - rho))


def standardize(X: pd.DataFrame) -> pd.DataFrame:
    """Centrage-réduction (z-score) : chaque variable pèse autant dans la distance."""
    return (X - X.mean()) / X.std(ddof=0)


# --------------------------------------------------------------------------- #
# K-Means (variables)
# --------------------------------------------------------------------------- #
def kmeans(X: pd.DataFrame, k: int, random_state: int = 0):
    """K-Means (scikit-learn, init k-means++, 20 relances) sur variables standardisées.

    Retourne (labels, centres exprimés dans les unités d'origine, inertie).
    """
    from sklearn.cluster import KMeans

    Z = standardize(X)
    model = KMeans(n_clusters=k, n_init=20, random_state=random_state).fit(Z)
    centers = pd.DataFrame(model.cluster_centers_, columns=X.columns) * X.std(ddof=0) + X.mean()
    return model.labels_, centers, float(model.inertia_)


# --------------------------------------------------------------------------- #
# K-Medoids (matrice de distances) — implémentation maison
# --------------------------------------------------------------------------- #
@dataclass
class KMedoidsResult:
    labels: np.ndarray
    medoids: np.ndarray          # indices des actions médoïdes
    cost: float                  # somme des distances au médoïde
    n_iter: int
    history: list[np.ndarray] = field(default_factory=list)


def _init_plusplus(D: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-medoids++ : chaque nouveau médoïde est tiré avec une probabilité ∝ D²."""
    n = D.shape[0]
    medoids = [int(rng.integers(n))]
    for _ in range(1, k):
        d2 = D[:, medoids].min(axis=1) ** 2
        medoids.append(int(rng.choice(n, p=d2 / d2.sum())) if d2.sum() > 0
                       else int(rng.choice(np.setdiff1d(np.arange(n), medoids))))
    return np.array(medoids)


def _kmedoids_once(D: np.ndarray, k: int, rng: np.random.Generator, max_iter: int) -> KMedoidsResult:
    medoids = _init_plusplus(D, k, rng)
    history = [medoids.copy()]
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        labels = D[:, medoids].argmin(axis=1)               # 1. affectation au médoïde le plus proche
        new = medoids.copy()
        for c in range(k):                                  # 2. nouveau médoïde = membre central
            members = np.flatnonzero(labels == c)
            if members.size:
                new[c] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
        history.append(new.copy())
        if np.array_equal(np.sort(new), np.sort(medoids)):  # 3. arrêt si plus de changement
            break
        medoids = new
    labels = D[:, medoids].argmin(axis=1)
    cost = float(D[np.arange(len(D)), medoids[labels]].sum())
    return KMedoidsResult(labels, medoids, cost, n_iter, history)


def kmedoids(D, k: int, n_init: int = 10, max_iter: int = 100, random_state: int | None = 0) -> KMedoidsResult:
    """K-Medoids : `n_init` relances, on garde la solution de coût minimal."""
    D = np.asarray(D, dtype=float)
    if not 1 <= k <= len(D):
        raise ValueError("k doit être entre 1 et le nombre d'actions")
    rng = np.random.default_rng(random_state)
    return min((_kmedoids_once(D, k, rng, max_iter) for _ in range(n_init)), key=lambda r: r.cost)


# --------------------------------------------------------------------------- #
# CAH
# --------------------------------------------------------------------------- #
def hierarchical_linkage(D, method: str = "average") -> np.ndarray:
    return linkage(squareform(np.asarray(D, dtype=float), checks=False), method=method)


def hierarchical(D, k: int, method: str = "average") -> np.ndarray:
    return fcluster(hierarchical_linkage(D, method), t=k, criterion="maxclust") - 1


# --------------------------------------------------------------------------- #
# Évaluation, projection, description
# --------------------------------------------------------------------------- #
def purity(labels_true, labels_pred) -> float:
    df = pd.DataFrame({"t": np.asarray(labels_true), "p": np.asarray(labels_pred)})
    return float(df.groupby("p")["t"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df))


def evaluate(labels_true, labels_pred, X=None, D=None) -> dict[str, float]:
    """Silhouette (sur X ou sur la matrice D) + pureté, ARI, NMI vs secteurs GICS."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

    n = len(set(labels_pred))
    if (X is not None or D is not None) and 1 < n < len(labels_pred):
        sil = (silhouette_score(np.asarray(D), labels_pred, metric="precomputed") if D is not None
               else silhouette_score(np.asarray(X), labels_pred))
    else:
        sil = float("nan")
    return {
        "silhouette": float(sil),
        "pureté": purity(labels_true, labels_pred),
        "ARI": float(adjusted_rand_score(labels_true, labels_pred)),
        "NMI": float(normalized_mutual_info_score(labels_true, labels_pred)),
    }


def pca_2d(X) -> tuple[np.ndarray, np.ndarray]:
    """ACP sur variables standardisées : coordonnées 2D + part de variance expliquée."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2).fit(standardize(X))
    return pca.transform(standardize(X)), pca.explained_variance_ratio_


def classical_mds(D, n_components: int = 2) -> np.ndarray:
    """MDS classique (Torgerson) : coordonnées 2D qui respectent au mieux les distances."""
    D = np.asarray(D, dtype=float)
    n = len(D)
    J = np.eye(n) - 1 / n
    B = -0.5 * J @ (D ** 2) @ J
    val, vec = np.linalg.eigh(B)
    order = np.argsort(val)[::-1][:n_components]
    return vec[:, order] * np.sqrt(np.maximum(val[order], 0))


def composition(labels, sectors) -> pd.DataFrame:
    """Table de contingence cluster × secteur (nombre d'actions)."""
    return pd.crosstab(pd.Series(np.asarray(labels), name="cluster"),
                       pd.Series(np.asarray(sectors), name="secteur"))
