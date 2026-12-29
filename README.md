# Cartographie du potentiel uranifère à Madagascar

## Membres du groupe (M1 GB Groupe 1)

- **2818** - RAHARIMALALA Jeanne Elalie Rosia
- **2838** - RAKOTONAIVO Faniloniaina Andy
- **2890** - RALAIVAO Ambinintsoa Francky

## Présentation

Ce projet produit des cartes qui aident à repérer, à l'échelle de Madagascar, les zones dont les caractéristiques ressemblent à des contextes géologiques pouvant être favorables à l'uranium. Il rassemble plusieurs jeux de données géographiques, les remet sur une grille commune, calcule des indicateurs, puis crée des cartes de scores et des rapports de contrôle.

Il s'agit d'un **outil préliminaire de repérage**, et non d'une preuve de présence d'uranium ou d'une estimation de ressources. Le modèle n'utilise ni mesures radiométriques, ni analyses géochimiques directes, ni inventaire de gisements connu comme vérité terrain. Les résultats doivent donc être vérifiés avec des données de terrain et l'avis de spécialistes.

## Objectif et fonctionnement

Le pipeline suit quatre grandes étapes :

1. **Préparer les données** : reprojeter et rééchantillonner les couches dans un système de coordonnées métrique commun, à une résolution configurée par défaut à 1 km. Une zone terrestre est définie à partir du modèle numérique de terrain (MNT) afin d'écarter la mer et les bords incertains.
2. **Construire les indicateurs** : calculer des mesures liées au relief et aux structures, à la gravité, au magnétisme et à l'altération de surface. Chaque indicateur disponible est ramené à une échelle comparable entre 0 et 1.
3. **Calculer trois scores** : un score fondé sur des règles et des poids, un score d'anomalie statistique sans étiquettes de gisements, puis un score de consensus qui combine les deux.
4. **Exporter et contrôler** : enregistrer les cartes géoréférencées, les statistiques et des figures de diagnostic. Une API et une carte web interactive permettent ensuite d'explorer les résultats et de consulter les scores en un point.

## Mathématiques, en termes simples

### Indicateurs et normalisation

Les couches d'entrée n'ont pas les mêmes unités : le relief peut être en mètres, tandis que les données gravimétriques et magnétiques ont leurs propres unités. Pour pouvoir les comparer, chaque indicateur est transformé en une valeur comprise entre 0 et 1. Le code utilise les percentiles 1 et 99 par défaut pour limiter l'influence des valeurs extrêmes, puis une fonction logistique lisse :

`σ(x) = 1 / (1 + exp(-x))`

Cette transformation comprime progressivement les valeurs faibles et fortes au lieu de couper brutalement les extrêmes. Une valeur proche de 1 signifie que l'indicateur est élevé relativement aux autres valeurs de la zone étudiée ; ce n'est pas une probabilité de trouver de l'uranium.

### Score fondé sur les connaissances

Les indicateurs normalisés sont combinés par une moyenne pondérée. Les poids sont définis dans `configs/default.yaml` et leur somme vaut normalement 1. Pour un pixel `p`, le calcul est :

`K(p) = Σᵢ wᵢ fᵢ(p) / Σᵢ wᵢ`

Ici, `fᵢ(p)` est la valeur du iᵉ indicateur au pixel, et `wᵢ` son poids. Si une couche manque à un endroit, le calcul renormalise les poids restants pour que cette absence ne crée pas automatiquement un trou dans la carte.

### Score d'anomalie

Le second calcul cherche les combinaisons d'indicateurs rares par rapport au reste du territoire. Les valeurs manquantes sont remplacées par la médiane de leur couche, puis les données sont centrées et mises à l'échelle. Une analyse en composantes principales (ACP) résume les variations communes entre indicateurs. Enfin, Isolation Forest attribue un score d'anomalie : les combinaisons plus inhabituelles reçoivent un score plus élevé après normalisation.

Ce calcul ne sait pas si une anomalie correspond à de l'uranium. Il signale seulement une combinaison de données peu fréquente, qui peut aussi résulter de bruit, de limites de couverture ou d'autres caractéristiques géologiques.

### Score de consensus

Par défaut, le mode `gated` utilise le score d'anomalie pour moduler le score fondé sur les connaissances :

`C(p) = K(p) × (0,5 + 0,5 × A(p))`

`K(p)` désigne le score fondé sur les connaissances, et `A(p)` le score d'anomalie. Le facteur varie de 0,5 à 1 : une anomalie renforce le score de connaissances, tandis qu'une faible anomalie le réduit modérément. Le mode `linear` permet plutôt une moyenne pondérée, réglable dans le fichier de configuration. Le score final est réétiré de façon lisse pour l'affichage.

## Technologies utilisées

- **Python 3.12** pour le code et l'orchestration du pipeline.
- **NumPy, pandas et xarray** pour les tableaux, les données tabulaires et les grilles multidimensionnelles.
- **Rasterio, rioxarray, GeoPandas, Shapely et PyProj** pour lire, transformer et manipuler les données géographiques.
- **SciPy** pour l'interpolation et les filtres spatiaux ; **scikit-learn** pour l'ACP, la mise à l'échelle et Isolation Forest.
- **Matplotlib** pour les cartes et les rapports, **PyYAML** pour la configuration.
- **FastAPI et Uvicorn** pour le service HTTP de cartes et d'interrogation de coordonnées.
- **Leaflet, HTML, CSS et JavaScript** pour la carte web interactive, adaptée à la souris et aux écrans tactiles.
- **pytest** et **httpx** sont les dépendances de développement utilisées par les tests existants.

## Installation

Il faut Python **3.12**. Depuis la racine du dépôt, créer un environnement virtuel et installer le projet :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Sous Windows PowerShell, activer l'environnement avec `\.venv\Scripts\Activate.ps1` à la place de la commande `source`. Le dépôt contient aussi un fichier `uv.lock` ; si `uv` est installé, `uv sync` prépare l'environnement à partir du verrou de dépendances.

## Données nécessaires

Les données géographiques brutes ne sont pas incluses dans le dépôt. Les chemins attendus sont indiqués dans `configs/default.yaml` :

| Donnée | Chemin par défaut | Rôle |
| --- | --- | --- |
| MNT | `data/raw/dem/mdg_msk_alt/MDG_msk_alt.vrt` | Relief, pente, courbure et zones terrestres |
| Gravité de Bouguer | `data/raw/gravity/gravity_anomaly_bg_EIGEN-6C4_fd7e5f301a7f726303f52ece730fae7f14e944be529b0e36b2cb2621f683eaf7.gdf` | Variations gravimétriques |
| Gravité à l'air libre | `data/raw/gravity/gravity_anomaly_cl_EIGEN-6C4_6f236dd1e4f3fb7120e844c66492bbc156e5b932a264ac0464f7c7dfecc6538c.gdf` | Calcul du contraste gravimétrique |
| Magnétisme | `data/raw/magnetics/EMAG2_V3_UpCont_DataTiff.tif` | Anomalies et gradients magnétiques |
| Altération multispectrale | `data/raw/remote_sensing/madagascar_alteration_1km.tif` | Indices de minéraux d'altération |
| Référence géologique MPK (facultative) | `data/external/geology_mpk/Madagascar_200k_Geology.mpk` | Référence inspectée si elle est présente |

Les noms exacts des fichiers doivent correspondre à `configs/default.yaml`, ou les chemins doivent être modifiés dans ce fichier. Le MNT et les couches souhaitées doivent être obtenus depuis leurs sources autorisées. Sans données réelles, les cartes de sortie ne constituent pas une analyse exploitable. Le code dispose d'un repli de grille synthétique pour certains cas de test si le MNT manque ; cette grille n'est pas une donnée de Madagascar et ne doit pas servir à interpréter les résultats.

La gravité, le magnétisme et l'altération peuvent manquer : le pipeline conserve alors des valeurs vides pour les couches concernées et adapte les calculs aux indicateurs disponibles. Une couverture faible rend toutefois les scores moins informatifs. Après avoir ajouté les fichiers, vérifier les chemins et les poids dans `configs/default.yaml`.

## Lancer le pipeline

Depuis la racine du dépôt, avec l'environnement activé :

```bash
python scripts/run_pipeline.py
```

Pour utiliser un autre fichier de configuration :

```bash
python scripts/run_pipeline.py --config configs/default.yaml
```

Le pipeline prépare les données, construit les indicateurs, calcule les scores et écrit les sorties définies dans le YAML. Les principaux fichiers générés sont :

- `data/interim/harmonized_inputs.nc` : couches d'entrée harmonisées.
- `data/processed/feature_stack.nc` : indicateurs calculés.
- `data/processed/uranium_mpm_score.tif` : score fondé sur les connaissances.
- `data/processed/uranium_anomaly_score.tif` : score d'anomalie.
- `data/processed/uranium_consensus.tif` : score combiné.
- `data/processed/data_coverage.tif` : part des indicateurs disponibles par pixel.
- `reports/feature_stack_audit.png`, `reports/feature_diagnostics.png` et `reports/madagascar_uranium_mpm.png` : figures de contrôle et de synthèse.
- `models/anomaly_pipeline.joblib` et `models/mask_stats.json` : modèle entraîné et statistiques du masque.

Les scores raster sont enregistrés en GeoTIFF dans le système géographique WGS84 (EPSG:4326). Les zones sans données sont vides (NoData), pas des scores nuls.

## Carte interactive et documentation de l'API

Après avoir exécuté le pipeline, démarrer le serveur :

```bash
python scripts/serve_api.py
```

Par défaut, le serveur écoute sur le port `8000`. Ouvrir **`http://127.0.0.1:8000/`** pour afficher la carte interactive. Elle permet de :

- déplacer la carte en la faisant glisser et zoomer avec les boutons ou la molette ; sur téléphone ou tablette, déplacer la carte et pincer l'écran pour zoomer ;
- choisir le **Consensus**, le **Score fondé sur les connaissances** ou le **Score d'anomalie** ;
- régler l'opacité de la couche affichée ;
- cliquer sur un emplacement pour lire les trois scores et la couverture des données au pixel le plus proche.

Le fond cartographique est fourni par OpenStreetMap. Le navigateur doit donc avoir accès à Internet pour afficher ce fond et charger Leaflet depuis son CDN. Les couches de prédiction, elles, sont servies par l'API locale.

La documentation interactive des routes reste disponible à **`http://127.0.0.1:8000/docs`** (interface Swagger de FastAPI). Routes principales :

- `GET /health` - vérifier que le service répond.
- `GET /heatmap/consensus.png` - obtenir une image de la carte de consensus. Remplacer `consensus` par `knowledge`, `anomaly` ou `coverage` pour les autres couches. Le paramètre `min_score` masque les valeurs inférieures au seuil ; `colormap` choisit la palette.
- `GET /heatmap/consensus/meta` - obtenir les limites géographiques et les métadonnées de la couche.
- `GET /query?lat=-18.9&lon=47.5` - lire les scores près d'un point. Les coordonnées sont en latitude et longitude WGS84.

La page HTML, sa feuille de style et son JavaScript sont dans `src/uranium_mpm/web/`. FastAPI les sert à la racine du site et sous `/static/`.

Les noms des couches et les clés structurées de l'API (`knowledge`, `anomaly`, `consensus`, `coverage`) restent en anglais pour correspondre aux noms utilisés dans le code et les réponses JSON.

## Configuration et interprétation

`configs/default.yaml` permet notamment de modifier la résolution, la projection, les chemins, les poids des indicateurs, le mode de consensus et les paramètres d'Isolation Forest. Les scores sont relatifs et servent à comparer les pixels dans cette analyse. Un score élevé indique une combinaison plus favorable selon les indicateurs et réglages retenus ; il ne fournit pas une probabilité de découverte.

Consulter la carte de couverture et les rapports de diagnostic avec les cartes de scores. Avant toute décision d'exploration, confronter les zones proposées à des sources géologiques indépendantes et à des observations de terrain.
