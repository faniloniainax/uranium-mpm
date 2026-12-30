# Cartographie du potentiel uranifère à Madagascar

## Membres du groupe (M1 GB Groupe 1)

| Matricule |          Nom et prénoms          |
|-----------|----------------------------------|
| **2818**  | RAHARIMALALA Jeanne Elalie Rosia |
| **2838**  | RAKOTONAIVO Faniloniaina Andy    |
| **2890**  | RALAIVAO Ambinintsoa Francky     |

## Projet

Ce projet analyse des cartes du relief, de la gravité, du magnétisme et de l'altération de surface pour classer les zones de Madagascar selon des indicateurs associés au potentiel uranifère. Le programme aligne ces données sur une grille commune, calcule les indicateurs, puis produit trois cartes de scores.

Les scores servent à repérer des zones à étudier. Ils ne prouvent pas la présence d'uranium et ne donnent pas une probabilité de découverte. Le modèle n'utilise pas de mesures radiométriques, d'analyses géochimiques directes ou d'inventaire de gisements comme données de référence. Il ne remplace donc pas les relevés de terrain.

## Démonstration

![Heatmap avec scoring basé sur les connaissances](assets/001.png)
![Heatmap avec scoring basé sur les anomalies](assets/002.png)
![Heatmap basé sur le consensus](assets/003.png)

## Étapes du traitement

1. Le programme convertit les données dans un système de coordonnées mesuré en mètres et les aligne sur une grille de 1 km. Le modèle numérique de terrain (MNT) définit la zone terrestre.
2. Il calcule des indicateurs de relief, de gravité, de magnétisme et d'altération. Chaque indicateur est ramené entre 0 et 1.
3. Il calcule un score pondéré par des règles, un score d'anomalie et un score de consensus.
4. Il enregistre les cartes GeoTIFF, les statistiques et les rapports. L'API affiche les cartes et renvoie les scores autour d'un point choisi.

## Calcul des scores

### Mise à l'échelle des indicateurs

Les couches ont des unités différentes. Le programme utilise les valeurs qui encadrent 98 % des pixels, du 1er au 99e percentile, pour réduire l'effet des valeurs extrêmes. Il applique ensuite une fonction logistique :

`σ(x) = 1 / (1 + exp(-x))`

Ici, `x` est la valeur de l'indicateur après recentrage et mise à l'échelle. Chaque résultat est ramené entre 0 et 1. Un score élevé indique une valeur élevée par rapport aux données de cette zone. Ce n'est pas une probabilité.

### Score fondé sur les connaissances

Le programme calcule une moyenne pondérée des indicateurs disponibles :

`K(p) = Σᵢ wᵢ fᵢ(p) / Σᵢ wᵢ`

`fᵢ(p)` est la valeur de l'indicateur `i` au pixel `p`. `wᵢ` est le poids de cet indicateur. Les poids se trouvent dans `configs/default.yaml`. Si une couche manque pour un pixel, le programme recalcule la somme des poids avec les couches présentes.

### Score d'anomalie

Le modèle remplace les valeurs manquantes par la valeur médiane de chaque indicateur et met les indicateurs à la même échelle. L'ACP résume ensuite leurs variations en quelques axes. Isolation Forest repère les combinaisons les moins courantes et leur attribue un score d'anomalie plus élevé.

Une anomalie n'identifie pas de l'uranium. Elle indique seulement que la combinaison des indicateurs est inhabituelle.

### Score de consensus

Le mode `gated`, activé par défaut, calcule :

`C(p) = K(p) × (0,5 + 0,5 × A(p))`

`K(p)` est le score fondé sur les connaissances. `A(p)` est le score d'anomalie. Le facteur varie de 0,5 à 1. Une forte anomalie conserve davantage le score `K`. Une faible anomalie le réduit. Le mode `linear` calcule une moyenne pondérée des deux scores. Le mode et ses poids sont réglables dans `configs/default.yaml`.

## Technologies

- Python 3.12
- NumPy, pandas et xarray pour les tableaux et les données tabulaires
- Rasterio, rioxarray, GeoPandas, Shapely et PyProj pour les données géographiques
- SciPy et scikit-learn pour les calculs spatiaux et les modèles
- Matplotlib pour les cartes de rapport
- FastAPI et Uvicorn pour l'API
- Leaflet, HTML, CSS et JavaScript pour la carte interactive
- pytest pour les tests

## Installation

Installez Python 3.12. Depuis la racine du dépôt, créez un environnement et installez le projet :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Sous Windows PowerShell, activez l'environnement avec :

```powershell
.\.venv\Scripts\Activate.ps1
```

Le dépôt contient aussi `uv.lock`. Avec `uv`, installez les dépendances verrouillées avec :

```bash
uv sync --locked
```

## Données d'entrée

Les données brutes ne sont pas incluses dans Git. Le fichier `configs/default.yaml` contient les chemins attendus.

| Donnée | Chemin par défaut | Utilisation |
| --- | --- | --- |
| MNT | `data/raw/dem/mdg_msk_alt/MDG_msk_alt.vrt` | Relief et masque terrestre. Obligatoire pour une analyse réelle. |
| Gravité de Bouguer | `data/raw/gravity/gravity_anomaly_bg_EIGEN-6C4_fd7e5f301a7f726303f52ece730fae7f14e944be529b0e36b2cb2621f683eaf7.gdf` | Indicateurs gravimétriques |
| Gravité à l'air libre | `data/raw/gravity/gravity_anomaly_cl_EIGEN-6C4_6f236dd1e4f3fb7120e844c66492bbc156e5b932a264ac0464f7c7dfecc6538c.gdf` | Contraste gravimétrique |
| Magnétisme | `data/raw/magnetics/EMAG2_V3_UpCont_DataTiff.tif` | Anomalies et gradients magnétiques |
| Altération multispectrale | `data/raw/remote_sensing/madagascar_alteration_1km.tif` | Indices de minéraux d'altération |
| Référence géologique MPK | `data/external/geology_mpk/Madagascar_200k_Geology.mpk` | Référence facultative |

Placez les fichiers aux chemins indiqués ou modifiez leurs chemins dans `configs/default.yaml`. Le code crée une grille synthétique quand le MNT manque afin de permettre certains tests. Cette grille ne représente pas Madagascar. N'utilisez pas ses résultats comme analyse géologique.

Si une couche de gravité, de magnétisme ou d'altération est absente, le programme laisse vides les indicateurs correspondants et calcule les scores à partir des couches disponibles. Vérifiez la couverture des données avant d'interpréter les résultats.

## Lancer le pipeline

Depuis la racine du dépôt, avec l'environnement activé :

```bash
python scripts/run_pipeline.py
```

Pour choisir un autre fichier de configuration :

```bash
python scripts/run_pipeline.py --config configs/default.yaml
```

Le pipeline écrit les fichiers configurés dans `configs/default.yaml`. Les sorties principales sont :

- `data/interim/harmonized_inputs.nc` : données d'entrée alignées
- `data/processed/feature_stack.nc` : indicateurs calculés
- `data/processed/uranium_mpm_score.tif` : score fondé sur les connaissances
- `data/processed/uranium_anomaly_score.tif` : score d'anomalie
- `data/processed/uranium_consensus.tif` : score de consensus
- `data/processed/data_coverage.tif` : part des indicateurs disponibles par pixel
- `reports/feature_stack_audit.png` : contrôle de la couverture des indicateurs
- `reports/feature_diagnostics.png` : distributions et corrélations
- `reports/madagascar_uranium_mpm.png` : cartes de synthèse
- `models/anomaly_pipeline.joblib` et `models/mask_stats.json` : modèle et statistiques du masque

Les cartes GeoTIFF utilisent le système géographique WGS84, code EPSG:4326. Une zone sans données est vide dans le fichier. Elle n'a pas un score de zéro.

## Utiliser la carte et l'API

Démarrez le serveur :

```bash
python scripts/serve_api.py
```

Ouvrez `http://127.0.0.1:8000/` pour utiliser la carte. Vous pouvez déplacer et zoomer la carte, choisir l'un des trois scores, régler l'opacité et cliquer sur la carte pour lire les scores du pixel le plus proche. Sur téléphone ou tablette, utilisez le pincement pour zoomer.

Le fond de carte vient d'OpenStreetMap. Le navigateur a besoin d'un accès Internet pour charger ce fond et Leaflet. Les cartes de scores viennent de l'API locale.

Ouvrez `http://127.0.0.1:8000/docs` pour lire et essayer les routes de l'API. Routes principales :

- `GET /health` vérifie que le serveur répond.
- `GET /heatmap/consensus.png` renvoie l'image de consensus. Remplacez `consensus` par `knowledge`, `anomaly` ou `coverage` pour les autres couches.
- `GET /heatmap/consensus/meta` renvoie les limites et les informations de la couche.
- `GET /query?lat=-18.9&lon=47.5` renvoie les scores au point demandé. Les coordonnées sont en latitude et longitude WGS84.

Les noms `knowledge`, `anomaly`, `consensus` et `coverage` sont les identifiants des couches utilisés par le code et l'API.

## Publier le paquet sur Hugging Face

Le dépôt peut produire un paquet autonome qui ne dépend pas de DVC pour son téléchargement par l'API. Il contient le pipeline d'anomalies ajusté, ses statistiques, la configuration et les quatre cartes GeoTIFF déjà calculées pour Madagascar.

Créez le paquet après avoir exécuté le pipeline :

```bash
python scripts/package_hf_model.py
```

Le script crée `dist/uranium-mpm-hf/README.md`, `dist/uranium-mpm-hf/uranium-mpm-bundle.zip` et le dossier `dist/uranium-mpm-hf/assets/` avec les rapports visuels. Dans Hugging Face, créez un dépôt de type Model, puis téléversez ces fichiers et ce dossier. Le fichier ZIP est le paquet utilisé par l'API.

Pour faire charger les cartes depuis ce dépôt, définissez son identifiant avant de lancer l'API :

```bash
export HF_MODEL_REPO="faniloniainax/nom-du-depot"
python scripts/serve_api.py
```

Sous Windows PowerShell :

```powershell
$env:HF_MODEL_REPO = "faniloniainax/nom-du-depot"
python scripts/serve_api.py
```

Pour un dépôt privé, définissez aussi `HF_MODEL_TOKEN` avec un jeton Hugging Face autorisé à lire le dépôt. Gardez ce jeton dans une variable d'environnement ou dans le gestionnaire de secrets de l'hébergeur. Vous pouvez fixer une révision avec `HF_MODEL_REVISION`; la valeur par défaut est `main`.

L'API lit les cartes pré-calculées du paquet au démarrage. Le fichier `anomaly_pipeline.joblib` est inclus pour conserver le modèle ajusté, mais l'API ne recalcule pas des cartes pour de nouvelles données. Le projet ne dispose pas d'étiquettes de gisements permettant d'entraîner un modèle supervisé capable de prédire la présence d'uranium.

## Docker

Le Dockerfile lance l'API et inclut les GeoTIFF présents dans `data/processed/`. Il ne lance pas le pipeline. Construisez l'image après avoir généré ou récupéré les cartes :

```bash
docker build -t uranium-mpm-api .
docker run --rm -p 8000:8000 uranium-mpm-api
```

La carte sera disponible sur `http://127.0.0.1:8000/`. La documentation API sera disponible sur `http://127.0.0.1:8000/docs`.

Pour utiliser un paquet hébergé sur Hugging Face avec Docker, ajoutez `-e HF_MODEL_REPO="faniloniainax/nom-du-depot"` à `docker run`. Pour un dépôt privé, ajoutez également `-e HF_MODEL_TOKEN` en fournissant le jeton par votre environnement de déploiement.

## CI et publication de l'image

Le workflow `.github/workflows/ci.yml` lance les tests et construit l'image Docker sur chaque pull request et chaque push vers `main`. Après un push vers `main`, il publie l'image dans GitHub Container Registry :

```text
ghcr.io/faniloniainax/uranium-mpm:latest
ghcr.io/faniloniainax/uranium-mpm:sha-<commit>
```

Les GeoTIFF restent ignorés par Git. Le job sur `main` récupère les cartes avec DVC avant de construire l'image. Pour activer ce job, le dépôt doit contenir `data/processed.dvc`, `.dvc/config` doit pointer vers le remote Hugging Face, et les secrets GitHub Actions `HF_S3_ACCESS_KEY_ID` et `HF_S3_SECRET_ACCESS_KEY` doivent être définis.

Récupérez l'image publiée avec :

```bash
docker pull ghcr.io/faniloniainax/uranium-mpm:latest
docker run --rm -p 8000:8000 ghcr.io/faniloniainax/uranium-mpm:latest
```

L'image est publiée dans GitHub Container Registry. Le workflow ne la déploie pas sur un serveur.

## Publier la carte statique avec GitHub Pages

GitHub Pages peut héberger la carte interactive et sa documentation statique. Le site charge les cartes déjà calculées depuis le paquet Hugging Face. Il affiche les couches et lit les scores au point choisi directement dans le navigateur. GitHub Pages n'exécute pas FastAPI; les routes comme `/query` et `/heatmap/...` restent disponibles seulement avec le serveur API ou Docker.

Le dépôt Hugging Face utilisé par Pages doit être public. Un site public ne peut pas garder un jeton Hugging Face secret dans le navigateur.

### Préparer le dépôt

1. Téléversez `README.md`, `uranium-mpm-bundle.zip` et `assets/` depuis `dist/uranium-mpm-hf/` dans un dépôt Hugging Face public de type Model.
2. Dans GitHub, ouvrez **Settings**, puis **Secrets and variables**, **Actions**, et **Variables**.
3. Créez la variable de dépôt `HF_MODEL_REPO`. Sa valeur est l'identifiant du dépôt Hugging Face, par exemple `faniloniainax/nom-du-depot`.
4. Si vous voulez publier une révision autre que `main`, créez aussi la variable `HF_MODEL_REVISION` avec le nom de la révision.
5. Dans **Settings**, puis **Pages**, choisissez **GitHub Actions** comme source de publication.
6. Poussez vos changements sur `main`. Le workflow vérifie le projet, construit le site depuis le paquet Hugging Face et le publie. Suivez le travail nommé **CI** dans l'onglet **Actions**.

Après la première publication, GitHub affiche l'adresse du site dans **Settings**, puis **Pages**, et dans le résumé du travail Actions. Pour republier après une mise à jour du dépôt Hugging Face, lancez manuellement le workflow **CI** avec **Run workflow**. La page de documentation statique est à `/docs/` sur le site.
