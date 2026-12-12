# Résultats expérimentaux — SP500 Miner

*Généré par `python experiments/run_experiments.py`.*

## 1. Données

- Période : 07/12/2021 → 04/12/2026 (1254 jours de bourse).
- 503 entreprises dans l'indice ; **491 retenues** après contrôle qualité (exclues : AES, FDXF, GEHC, GEV, HONA, Q, RDDT, SNDK, SOLV, TECH, VLTO, VYLR).
- Panel commun : 19/01/2022 → 04/12/2026.
- Indice (période complète) : rendement annualisé 9.3%, volatilité 17.3%, pire baisse -25.4% (12/10/2022).
- Action médiane : rendement 8.4%, volatilité 30.4%, excès de kurtosis 5.6 (0 pour une loi normale).

![indice](figures/01_indice.png)

Corrélation volatilité / rendement entre actions : **+0.21** — le risque n'a été que faiblement récompensé sur la période.

![risque](figures/02_risque_rendement.png)

**Médianes par secteur :**

| secteur | volatilité | beta | rendement annuel | drawdown max |
|---|---|---|---|---|
| Conso. de base | 24.6% | 0.29 | +1.5% | -37.1% |
| Services publics | 20.4% | 0.32 | +8.2% | -28.8% |
| Santé | 31.0% | 0.62 | +3.9% | -43.9% |
| Énergie | 34.1% | 0.63 | +15.4% | -42.2% |
| Immobilier | 26.0% | 0.65 | -0.3% | -41.6% |
| Matériaux | 32.5% | 0.81 | +4.8% | -43.7% |
| Communication | 32.8% | 0.90 | +7.8% | -44.8% |
| Finance | 28.5% | 0.92 | +10.2% | -38.5% |
| Industrie | 28.6% | 0.96 | +11.1% | -37.3% |
| Conso. discrétionnaire | 35.9% | 0.99 | +7.1% | -45.1% |
| Technologie | 44.3% | 1.42 | +11.9% | -57.8% |

## 2. Corrélations

| rendements | moyenne | même secteur | secteurs différents |
|---|---|---|---|
| bruts | 0.258 | 0.375 | 0.243 |
| sans effet marché | 0.068 | 0.182 | 0.054 |

Sans effet marché, deux faits ressortent : (1) **immobilier, services publics et consommation de base** restent liés — ce sont des secteurs sensibles aux taux d'intérêt, qui se comportent un peu comme des obligations ; (2) la **technologie** n'est plus corrélée à rien : l'indice étant pondéré par la capitalisation, les géants de la tech *sont* en grande partie « le marché », et retirer le marché retire ce qu'ils partageaient avec les autres secteurs.

![corrélations](figures/03_correlations.png)

## 3. Clustering par co-mouvements (distance √(2(1−ρ)))

Comparaison à k = 11 (nombre de secteurs). Le secteur n'est jamais utilisé par les algorithmes ; il sert uniquement à évaluer (ARI, NMI, pureté).

| rendements | méthode | silhouette | pureté | ARI | NMI | plus gros groupe |
|---|---|---|---|---|---|---|
| bruts | K-Medoids | 0.055 | 0.552 | 0.289 | 0.453 | 75 |
| bruts | CAH Ward | 0.052 | 0.633 | 0.379 | 0.612 | 113 |
| bruts | CAH lien moyen | 0.060 | 0.275 | 0.111 | 0.291 | 307 |
| bruts | CAH lien complet | 0.063 | 0.509 | 0.272 | 0.504 | 146 |
| sans effet marché | K-Medoids | 0.052 | 0.550 | 0.250 | 0.453 | 71 |
| sans effet marché | CAH Ward | 0.062 | 0.692 | 0.419 | 0.631 | 88 |
| sans effet marché | CAH lien moyen | 0.030 | 0.308 | 0.050 | 0.261 | 360 |
| sans effet marché | CAH lien complet | 0.050 | 0.505 | 0.211 | 0.463 | 143 |

![ARI vs k](figures/04_ari_vs_k.png)

**Groupes trouvés (CAH Ward, sans effet marché, k = 11) :**

| groupe | actions | secteur majoritaire | part | action la plus centrale |
|---|---|---|---|---|
| 1 | 88 | Industrie | 56% | ITW (Illinois Tool Works) |
| 2 | 66 | Conso. de base | 39% | KO (Coca-Cola Company (The)) |
| 3 | 53 | Technologie | 77% | LRCX (Lam Research) |
| 4 | 52 | Finance | 67% | MRSH (Marsh McLennan) |
| 5 | 43 | Conso. discrétionnaire | 63% | MAR (Marriott International) |
| 6 | 36 | Finance | 100% | CFG (Citizens Financial Group) |
| 7 | 35 | Santé | 97% | TMO (Thermo Fisher Scientific) |
| 8 | 34 | Technologie | 47% | NOW (ServiceNow) |
| 9 | 29 | Énergie | 72% | COP (ConocoPhillips) |
| 10 | 28 | Immobilier | 100% | UDR (UDR, Inc.) |
| 11 | 27 | Services publics | 100% | LNT (Alliant Energy) |

![composition](figures/05_composition.png)

## 4. Clustering des profils de risque (K-Means)

Variables standardisées : rendement annuel, volatilité, beta, drawdown max.

| k | inertie | silhouette | ARI vs secteurs |
|---|---|---|---|
| 2 | 1220 | 0.416 | 0.028 |
| 3 | 876 | 0.345 | 0.027 |
| 4 | 720 | 0.288 | 0.042 |
| 5 | 605 | 0.301 | 0.033 |
| 6 | 544 | 0.293 | 0.029 |
| 7 | 491 | 0.285 | 0.041 |
| 8 | 436 | 0.286 | 0.048 |
| 9 | 399 | 0.293 | 0.045 |
| 10 | 372 | 0.265 | 0.042 |

**Centres pour k = 4 :**

| groupe | actions | rendement annuel | volatilité | beta | drawdown max |
|---|---|---|---|---|---|
| P1 | 151 | +14.8% | 33.1% | 1.06 | -40.0% |
| P2 | 50 | +27.9% | 60.2% | 1.86 | -64.4% |
| P3 | 176 | +10.2% | 24.0% | 0.49 | -31.8% |
| P4 | 114 | -4.7% | 36.7% | 0.89 | -61.1% |

L'ARI reste proche de 0 : le profil de risque ne dit presque rien du secteur. Les groupes sont des *styles* (défensif, croissance volatile, actions en difficulté…), pas des secteurs.

![k-means](figures/06_kmeans_k.png)

## 5. Règles d'association sur les mouvements sectoriels

Un jour = un panier ; article « secteur ↓ » (resp. ↑) si le rendement du secteur est inférieur à −1,5 (resp. supérieur à +1,5) écart-type. Règles à conséquence unique.

**Rendements bruts** (minsup = 0,02, minconf = 0.5) : 1224 paniers, 172 itemsets fréquents, 329 règles. Top 8 par lift :

| si | alors | support | confiance | lift |
|---|---|---|---|---|
| Conso. discrétionnaire ↑, Finance ↑ | Industrie ↑ | 2.7% | 94% | 19.2 |
| Finance ↑, Technologie ↑ | Industrie ↑ | 2.3% | 93% | 19.0 |
| Conso. discrétionnaire ↑, Finance ↑, Santé ↑ | Industrie ↑ | 2.1% | 93% | 18.9 |
| Conso. discrétionnaire ↑, Finance ↑, Matériaux ↑ | Industrie ↑ | 2.0% | 93% | 18.9 |
| Santé ↑, Technologie ↑ | Industrie ↑ | 2.0% | 93% | 18.9 |
| Conso. discrétionnaire ↑, Matériaux ↑, Santé ↑ | Industrie ↑ | 2.2% | 87% | 17.8 |
| Finance ↓, Industrie ↓, Matériaux ↓, Technologie ↓ | Conso. discrétionnaire ↓ | 2.0% | 96% | 17.6 |
| Finance ↑, Matériaux ↑ | Industrie ↑ | 2.2% | 84% | 17.2 |

**Rendements sans effet marché** (minsup = 0,02, minconf = 0.3) : 1224 paniers, 36 itemsets fréquents, 28 règles. Top 8 par lift :

| si | alors | support | confiance | lift |
|---|---|---|---|---|
| Conso. discrétionnaire ↑ | Communication ↑ | 2.5% | 38% | 7.5 |
| Communication ↑ | Conso. discrétionnaire ↑ | 2.5% | 48% | 7.5 |
| Industrie ↑ | Matériaux ↑ | 2.5% | 45% | 6.8 |
| Matériaux ↑ | Industrie ↑ | 2.5% | 38% | 6.8 |
| Conso. de base ↑ | Technologie ↓ | 2.4% | 43% | 6.7 |
| Technologie ↓ | Conso. de base ↑ | 2.4% | 37% | 6.7 |
| Finance ↑ | Conso. de base ↑ | 2.1% | 35% | 6.3 |
| Conso. de base ↑ | Finance ↑ | 2.1% | 38% | 6.3 |

**Apriori vs FP-Growth** (mêmes itemsets, vérifié) :

| minsup | algorithme | itemsets | temps (ms) |
|---|---|---|---|
| 0.005 | apriori | 2494 | 18.8 |
| 0.005 | fp-growth | 2494 | 15.5 |
| 0.01 | apriori | 945 | 7.2 |
| 0.01 | fp-growth | 945 | 8.9 |
| 0.02 | apriori | 172 | 2.5 |
| 0.02 | fp-growth | 172 | 4.7 |
| 0.05 | apriori | 18 | 1.0 |
| 0.05 | fp-growth | 18 | 3.2 |
