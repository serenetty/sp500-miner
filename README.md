# SP500 Miner — Analyse exploratoire et fouille de données du S&P 500

> Mini-projet Data Mining — 3DNI — 2026

**SP500 Miner** est une application web (Streamlit) qui explore cinq ans de cours des ~500 plus grandes
entreprises américaines, puis applique des algorithmes de fouille de données vus en cours pour répondre à
deux questions :

1. **Peut-on retrouver les secteurs économiques uniquement à partir des cours de bourse ?**
   → clustering (K-Medoids, CAH, K-Means), évalué contre la classification officielle GICS ;
2. **Quand un secteur fait un mouvement brutal, quels autres secteurs suivent ?**
   → règles d'association (Apriori, FP-Growth) sur des « paniers » de mouvements sectoriels.

Chaque page de l'application explique ce qu'elle montre (encadrés « À retenir », formules dans « Comment c'est calculé »).

| Page | Contenu |
|---|---|
| Vue d'ensemble | l'indice et ses baisses, performances par secteur, contrôle qualité des données |
| Analyse d'une action | cours et moyennes mobiles, volume, distribution des rendements vs loi normale, volatilité glissante |
| Risque et rendement | nuage risque/rendement des 491 actions, boîtes à moustaches par secteur, extrêmes |
| Corrélations | carte de chaleur secteur × secteur (brute / sans effet marché), exploration d'une paire |
| **Clustering** | K-Medoids et CAH sur distance de corrélation ; K-Means + ACP sur profils de risque |
| **Règles d'association** | transformation jours → paniers, règles, comparaison Apriori / FP-Growth |
| Méthodologie | pipeline complet et limites |

---

## Installation

Prérequis : **Python ≥ 3.10**.

```bash
git clone https://github.com/SirineZanina/sp500-miner.git
cd sp500-miner
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

| Commande | Effet |
|---|---|
| `streamlit run app.py` | lance l'application sur <http://localhost:8501> |
| `python experiments/run_experiments.py` | régénère les résultats chiffrés et les figures (`reports/`, ~10 s) |
| `python data/download_data.py` | *(optionnel)* re-télécharge des données fraîches (~2 min) |
| `pytest` | lance les tests (9 tests) |

Les données sont **incluses dans le dépôt** (`data/*.csv.gz`, ~4 Mo) : l'application fonctionne hors ligne.

## Structure

```
.
├── app.py                      # point d'entrée Streamlit (navigation)
├── views/                      # une page = un fichier
├── sp500miner/                 # logique (indépendante de l'interface)
│   ├── data.py                 # chargement, contrôle qualité, nettoyage, rendements, effet marché
│   ├── metrics.py              # rendement, volatilité, bêta, drawdown, Sharpe, asymétrie, kurtosis
│   ├── clustering.py           # distance de corrélation, K-Medoids (maison), CAH, K-Means, évaluation, ACP, MDS
│   ├── rules.py                # jours → paniers, Apriori / FP-Growth, règles
│   └── ui.py                   # thème, encadrés, données en cache
├── data/                       # download_data.py + données téléchargées
├── experiments/run_experiments.py
├── reports/results.md          # résultats (générés) + figures/
├── tests/
└── .streamlit/config.toml      # thème de l'application
```

## Données

- **Composition de l'indice** : Wikipedia (*List of S&P 500 companies*) — symbole, nom, secteur et sous-industrie GICS.
- **Cours** : Yahoo Finance via `yfinance` — clôtures quotidiennes **ajustées** (dividendes et divisions d'actions)
  et volumes, du 07/12/2021 au 04/12/2026, plus l'indice lui-même (`^GSPC`).

**Contrôle qualité** : 12 actions sur 503 sont exclues des analyses multi-actions (> 5 % de valeurs manquantes) —
10 introductions en bourse ou scissions récentes (GE Vernova, GE HealthCare, Solventum…) et 2 séries vides côté
Yahoo. Les variations extrêmes (Globe Life −53 %, Moderna +177 % en un jour) ont été vérifiées : le cours reste au
nouveau niveau les jours suivants, ce sont de vrais événements et ils sont conservés.

## Méthodes

**Prétraitement** — rendements logarithmiques rₜ = ln(Pₜ/Pₜ₋₁) (comparables d'une action à l'autre, additifs) ;
version **sans effet marché** : résidus de la régression r = α + β·r<sub>marché</sub> + ε, qui retire le
mouvement commun à toutes les actions.

**Clustering par co-mouvements** — distance d = √(2(1 − ρ)) entre actions (ρ = corrélation des rendements).
C'est une vraie distance, et même une distance euclidienne entre séries standardisées, ce qui justifie la
méthode de Ward. Algorithmes : **K-Medoids** (implémenté *from scratch* : init k-medoids++, alternance
affectation / mise à jour, 10 relances) et **CAH** (Ward, lien moyen, lien complet).

**Clustering par profils** — **K-Means** sur variables standardisées (rendement, volatilité, bêta, drawdown) ;
choix de k par la méthode du coude et la silhouette ; visualisation par **ACP**.

**Règles d'association** — un jour = un panier ; l'article « Énergie ↓ » est présent si le rendement du secteur
est inférieur à −1,5 écart-type (↑ au-delà de +1,5). **Apriori** et **FP-Growth** (mlxtend) ; mesures support,
confiance, lift, leverage.

**Évaluation** — silhouette (interne) ; **ARI, NMI, pureté** par rapport aux secteurs GICS, jamais montrés aux algorithmes.

## Résultats principaux

Détail complet : [`reports/results.md`](reports/results.md).

**EDA.** L'indice a rapporté 9,3 %/an pour 17,3 % de volatilité, avec une baisse maximale de −25,4 % (octobre 2022).
L'action médiane est **1,8 fois plus volatile** que l'indice (diversification). Les rendements ont des **queues
épaisses** (excès de kurtosis médian 5,6, contre 0 pour une loi normale). Le risque n'a été que faiblement
récompensé (corrélation volatilité/rendement +0,21).

**Les cours suffisent à retrouver les secteurs.** À k = 11 (nombre de secteurs) :

| rendements | méthode | ARI | NMI | pureté |
|---|---|---|---|---|
| bruts | K-Medoids | 0,29 | 0,45 | 55 % |
| bruts | CAH Ward | 0,38 | 0,61 | 63 % |
| **sans effet marché** | **CAH Ward** | **0,42** | **0,63** | **69 %** |
| sans effet marché | CAH lien moyen | 0,05 | 0,26 | 31 % |

Avec Ward sans effet marché, les groupes Immobilier, Services publics et Banques (29 banques et courtiers sur 36 actions, le reste en assurance et crédit) sont **purs à 100 %** au niveau du secteur,
la Santé à 97 %. Les actions les plus représentatives sont parlantes (Coca-Cola, ConocoPhillips,
Thermo Fisher). Le lien moyen échoue (un groupe géant de 360 actions, effet de chaîne). La silhouette reste basse
(≈ 0,05) : les rendements sont très bruités, les groupes se chevauchent.

**Le profil de risque, lui, ne dit rien du secteur** (K-Means : ARI ≈ 0,03). Il révèle plutôt des styles :
défensives (volatilité 24 %, bêta 0,5), croissance très volatile (60 %, bêta 1,9), actions en difficulté (−4,7 %/an).

**Règles d'association.** En rendements bruts, elles décrivent la *contagion* :
{Finance ↑, Technologie ↑} → {Industrie ↑} (confiance 93 %, lift 19). Sans effet marché, elles révèlent des
*rotations sectorielles* : {Technologie ↓} ↔ {Conso. de base ↑} (lift 6,7, fuite vers les valeurs défensives),
{Industrie ↑} ↔ {Matériaux ↑}. Apriori et FP-Growth trouvent exactement les mêmes itemsets.

| | |
|---|---|
| ![composition](reports/figures/05_composition.png) | ![corrélations](reports/figures/03_correlations.png) |
| ![indice](reports/figures/01_indice.png) | ![risque](reports/figures/02_risque_rendement.png) |

## Limites

- **Biais du survivant** : composition actuelle de l'indice ; les entreprises sorties manquent.
- **Une seule période** (5 ans, dont le marché baissier de 2022) : corrélations et rendements varient selon les régimes.
- **Simplifications** : Sharpe sans taux sans risque ; secteurs équipondérés (l'indice pondère par la capitalisation).
- **Descriptif, pas prédictif** : les règles décrivent des mouvements simultanés, connus seulement à la clôture.

## Auteurs

- NOM Prénom — classe
- NOM Prénom — classe
- NOM Prénom — classe
