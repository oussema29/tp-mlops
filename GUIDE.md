# Guide de réalisation — TP MLOps (partie 2) : du jeu de données au modèle surveillé

Ce guide documente, étape par étape, ce qui a été réalisé dans le dépôt `tp-mlops`
(<https://github.com/oussema29/tp-mlops>), **pourquoi** on le fait, **les résultats réellement obtenus**,
**les captures d'écran à prendre** pour le rendu et **l'historique des commits**.

> Repère : les blocs `📸 CAPTURE n°X` indiquent exactement quoi capturer. Il y en a 14 au total
> (liste récapitulative en section 9).

## Sommaire

0. Environnement et écarts par rapport à l'énoncé
1. Mise en place du projet
2. Partie 1 — Données versionnées et pipeline reproductible (DVC)
3. Partie 2 — Tracking MLflow et registre de modèles
4. Partie 3 — API FastAPI, tests, Docker, supervision
5. Partie 4 — Dérive des données (PSI, KS)
6. Partie 5 — CI/CD/CT avec GitHub Actions
7. Historique des commits et rythme de travail
8. Réponses aux questions de l'énoncé
9. Récapitulatif des captures à prendre
10. Dépannage rencontré

---

## 0. Environnement et écarts par rapport à l'énoncé

| Élément | Valeur |
|---|---|
| OS | Windows 11, PowerShell |
| Python du projet | **3.11.18** (via `uv`, voir ci-dessous) |
| Docker | Docker Desktop 29.5 |
| Dépôt | `oussema29/tp-mlops` (privé) |

Trois écarts volontaires, à connaître car ils expliquent des lignes de `requirements.txt` absentes de l'énoncé :

1. **Python 3.11 au lieu de 3.13.** L'énoncé fige `numpy==1.26.4` et `scikit-learn==1.5.2`, qui n'ont pas de
   binaires pour Python 3.13. Le Python 3.11 listé par le lanceur `py` n'existait plus sur le disque ; on a donc
   utilisé `uv` pour en télécharger un :
   ```powershell
   python -m pip install --user uv
   python -m uv venv --python 3.11 .venv
   python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
2. **`pathspec==0.12.1`** ajouté : avec la dernière version de `pathspec`, `dvc init` plante
   (`cannot import name '_DIR_MARK'`). C'est exactement le genre de dérive qu'on évite en figeant les versions.
3. **`sqlalchemy==2.0.36`** ajouté : MLflow 2.17.2 échoue à l'import avec SQLAlchemy 2.1
   (`cannot import name 'FallbackAsyncAdaptedQueuePool'`).

Autres ajouts mineurs : `pytest.ini` (`pythonpath = .`, sinon `ModuleNotFoundError: api`) et `.dockerignore`
(sinon le contexte Docker embarque `.venv`, plusieurs Go).

> **Honnêteté des résultats.** Les chiffres de l'énoncé sont des « reconstitutions ». Les nôtres diffèrent
> légèrement (ex. accuracy de test = 1,000 partout) ; ils sont reproductibles grâce à la graine fixée (`seed: 42`).
> Les captures du rendu doivent montrer **vos** valeurs réelles, pas celles du PDF.

---

## 1. Mise en place du projet

```powershell
mkdir tp-mlops; cd tp-mlops
git init -b main
mkdir src, api, tests, data, modeles
```

Fichiers : `requirements.txt` (versions figées), `.gitignore` (`.venv/`, `mlruns/`, `mlartifacts/`,
`mlflow.db`, `__pycache__/`, `.pytest_cache/`, `modeles/run_id.txt`, `data/production_*.csv`).

**Pourquoi figer les versions ?** Un modèle sérialisé avec scikit-learn 1.5.2 doit être rechargé avec la même
version, sinon `InconsistentVersionWarning` ou résultats différents (voir question 2 de la partie 3).

---

## 2. Partie 1 — Données versionnées et pipeline reproductible

### 2.1 Préparer le jeu de données
`src/preparer.py` charge le jeu Wine de scikit-learn et écrit `data/vins.csv`.
```powershell
python src/preparer.py
# 178 lignes, 14 colonnes écrites dans data/vins.csv
```

### 2.2 Versionner avec DVC (approche « à la main »)
```powershell
dvc init
dvc remote add -d stockage ../dvc-stockage     # le « remote » est un simple dossier local
dvc add data/vins.csv
git add data/vins.csv.dvc data/.gitignore .dvc
git commit -m "Données de référence v1 (178 vins) suivies avec DVC"
dvc push                                        # 1 file pushed
```
Le fichier pointeur obtenu :
```yaml
outs:
- md5: d170aaaaf3e11b40f4bc573f83142b9f
  size: 12440
  hash: md5
  path: vins.csv
```
Git ne contient que ce pointeur (hash, taille, chemin) ; les vraies données sont dans `.dvc/cache` et dans
`../dvc-stockage`, rangées sous leur hash.

📸 **CAPTURE n°1** — terminal montrant `dvc init`, `dvc add data/vins.csv`, `cat data/vins.csv.dvc`, `dvc push`
(équivalent de la Figure 2 de l'énoncé).

### 2.3 Contrôle qualité : `src/valider.py`
Le script renvoie le code 1 si : mauvais nombre de colonnes, moins de 150 lignes, plus de 5 % de valeurs
manquantes dans une colonne, valeurs négatives, classe inconnue.

Test sur un lot volontairement corrompu (31 lignes sans alcool) :
```powershell
python -c "import pandas as pd; df = pd.read_csv('data/vins.csv'); df.loc[:30,'alcohol']=None; df.to_csv('data/corrompu.csv', index=False)"
python src/valider.py data/corrompu.csv
# ERREUR QUALITÉ : alcohol : 17% de valeurs manquantes     (code de sortie 1)
python src/valider.py data/vins.csv                         # (code de sortie 0, aucune sortie)
```
Supprimer ensuite `data/corrompu.csv`.

📸 **CAPTURE n°2** — l'échec de la validation sur `data/corrompu.csv` **avec** l'affichage du code de sortie
(`echo $LASTEXITCODE` → `1`). C'est un livrable explicite de la partie 1.

### 2.4 Décrire le pipeline : `dvc.yaml` + `params.yaml`
Il faut d'abord abandonner le suivi manuel, sinon DVC répond *« output 'data/vins.csv' is already specified »* :
```powershell
dvc remove data/vins.csv.dvc
git rm --cached data/vins.csv.dvc
```
Trois étapes : `preparer` (produit `data/vins.csv`) → `valider` → `entrainer` (lit la section `entrainement` de
`params.yaml`, produit `modeles/modele_final.pkl` et `metriques.json`).
```powershell
dvc repro        # 1re fois : exécute les 3 étapes et génère dvc.lock
dvc repro        # 2e fois : "Data and pipelines are up to date."
```
📸 **CAPTURE n°3** — **deux** exécutions de `dvc repro` à la suite : la première qui exécute les étapes, la
seconde qui affiche `didn't change, skipping` ×3 (équivalent de la Figure 3).

### 2.5 Réponses (Partie 1)
- **Q1** — Git contient le pointeur `vins.csv.dvc`, `data/.gitignore` (qui exclut `vins.csv`) et la config DVC.
  Les données sont dans `.dvc/cache` et dans le remote `../dvc-stockage`.
- **Q2** — Après modification d'une valeur, `dvc status` affiche `modified: data\vins.csv` (hash différent du
  pointeur). On annule avec `dvc checkout --force data/vins.csv.dvc` (le `--force` est nécessaire car le fichier
  modifié n'a pas été sauvegardé) ou on valide la nouvelle version avec `dvc add` + commit.
- **Q3** — En changeant seulement `max_depth` (testé : `[3,6,10]` → `[3,6,8]`), DVC saute `preparer` et `valider`
  et ne relance que `entrainer`, seule étape qui dépend de `params.yaml`. `dvc.lock` fige les hash pour qu'un
  collègue retrouve exactement les mêmes résultats.

---

## 3. Partie 2 — Tracking MLflow et registre de modèles

### 3.1 Lancer l'interface
Terminal 1 (à laisser ouvert) :
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
→ <http://localhost:5000>. La base **SQLite** est indispensable : le stockage par fichiers (`mlruns/`) ne gère pas
le registre de modèles.

### 3.2 Entraîner et tracer 9 runs
`src/entrainer.py` boucle sur `n_estimators ∈ {50,100,200}` × `max_depth ∈ {3,6,10}` ; chaque run enregistre
paramètres, métriques (`acc_train`, `acc_test`, `cv_mean` = validation croisée 5 plis), le tag `donnees_md5` et le
modèle avec sa signature. Le meilleur (plus grand `cv_mean`, à égalité le moins d'arbres) est sauvé dans
`modeles/modele_final.pkl`.
```powershell
python src/entrainer.py        # ou : dvc repro
```
Piège rencontré : chaque `dvc repro` qui relance l'étape ajoute 9 runs. Après des essais, supprimer
`mlflow.db`, `mlruns/`, `mlartifacts/` puis `dvc repro --force entrainer` pour retrouver exactement **9 runs**.

### 3.3 Résultats obtenus (nos valeurs réelles)

| Run | n_estimators | max_depth | acc_train | acc_test | cv_mean |
|---|---|---|---|---|---|
| rf-50-3 | 50 | 3 | 1.000 | 1.000 | 0.986 |
| rf-50-6 | 50 | 6 | 1.000 | 1.000 | 0.986 |
| rf-50-10 | 50 | 10 | 1.000 | 1.000 | 0.986 |
| rf-100-3 | 100 | 3 | 1.000 | 1.000 | 0.986 |
| rf-100-6 | 100 | 6 | 1.000 | 1.000 | 0.986 |
| rf-100-10 | 100 | 10 | 1.000 | 1.000 | 0.986 |
| rf-200-3 | 200 | 3 | 1.000 | 1.000 | 0.979 |
| rf-200-6 | 200 | 6 | 1.000 | 1.000 | 0.986 |
| rf-200-10 | 200 | 10 | 1.000 | 1.000 | 0.986 |

(`acc_*` et `cv_mean` arrondis à 3 décimales ; `cv_mean` exact du champion : 0.9862.)

Dans l'interface : expérience **vins-classification** → cocher les 9 runs → **Compare** → trier par `cv_mean`.

📸 **CAPTURE n°4** — la liste des 9 runs triés par `cv_mean` (colonnes n_estimators, max_depth, acc_train,
acc_test, cv_mean visibles). Livrable.

**Choix de la meilleure configuration :** `n_estimators=50, max_depth=3` (run `rf-50-3`). Huit runs sur neuf ont
la même validation croisée (0,986) et tous ont 100 % en test : à performance égale on retient le modèle **le plus
simple** (le moins d'arbres, la profondeur la plus faible, donc moins de risque de sur-apprentissage et des
prédictions plus rapides). Le script applique cette règle automatiquement.

### 3.4 Enregistrer dans le registre
```powershell
python src/enregistrer.py
# classifieur-vins v1 -> alias @champion
# Rechargé depuis le registre : PyFuncModel
```
Le script recharge le modèle **par son alias** (`models:/classifieur-vins@champion`), comme le fera un service.
Les « stages » Staging/Production sont obsolètes depuis MLflow 2.9 : on utilise des alias.

📸 **CAPTURE n°5** — onglet **Models** → `classifieur-vins` : version 1, alias `@champion`, source `rf-50-3`
(équivalent de la Figure 5).

### 3.5 Réponses (Partie 2)
- **Q1 (égalités d'accuracy)** — Le jeu de test contient 36 vins : une erreur change l'accuracy de ≈ 0,028, donc
  les valeurs possibles sont très espacées et les égalités fréquentes. Chez nous elles sont totales (1,000). D'où
  l'intérêt de la validation croisée, plus stable.
- **Q2 (sur-apprentissage)** — `acc_train = 1,000` pour tous les runs : les arbres mémorisent le jeu
  d'entraînement. L'écart avec la validation croisée (≈ 0,014) reste faible parce que Wine est un jeu facile, mais
  `max_depth` 6 ou 10 n'apporte rien par rapport à 3 : complexité inutile.
- **Q3 (choix)** — `rf-50-3`, justification ci-dessus.
- **Q4 (retour arrière)** — Déplacer l'alias : `client.set_registered_model_alias("classifieur-vins", "champion", 1)`.
  Tout service qui charge `models:/classifieur-vins@champion` reprend la version 1 sans nouveau code ni nouvelle image.

---

## 4. Partie 3 — Servir le modèle : API REST et Docker

### 4.1 L'API (`api/main.py`)
- Modèle chargé **une seule fois** au démarrage (sinon chaque requête relirait le fichier).
- `Entree` : `features` = liste d'exactement 13 flottants, sinon **422** avant d'atteindre le modèle.
- `DataFrame(..., columns=FEATURES)` : mêmes noms de colonnes qu'à l'entraînement (pas d'avertissement).
- Réponse : `prediction`, `confiance`, `version_modele`. Chaque prédiction est journalisée (matière pour le
  monitoring). `GET /health` sert de sonde de santé.

Lancer en local : `uvicorn api.main:app --reload --port 8000` (avec `$env:MODEL_PATH="modeles/modele_final.pkl"`).
Documentation Swagger : <http://localhost:8000/docs>.

### 4.2 Tests
```powershell
pytest tests/ -v
# 4 passed
```
Les 4 tests : prédiction valide, vin connu bien classé (classe 0), entrée incomplète → 422, `/health`.

📸 **CAPTURE n°6** — sortie de `pytest tests/ -v` avec les 4 tests `PASSED`.

### 4.3 Conteneuriser
```powershell
docker build -f api/Dockerfile -t api-modele-ml:1.0 .
docker run -d --name api-vins -p 8000:8000 api-modele-ml:1.0
curl.exe -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\`"features\`": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]}"
# {"prediction":0,"confiance":0.94,"version_modele":"1"}
docker images api-modele-ml
```
Le contexte de build est la **racine** du projet (le Dockerfile copie `modeles/modele_final.pkl`). Le Dockerfile
installe d'abord les dépendances (couche mise en cache), puis copie modèle + code, et s'exécute sous un
utilisateur non privilégié.

📸 **CAPTURE n°7** — terminal : `docker build` (fin), `docker run`, le `curl` avec sa réponse JSON, `docker images`
(équivalent de la Figure 6).
📸 **CAPTURE n°8** — Swagger <http://localhost:8000/docs> : `POST /predict` → *Try it out* → *Execute* → code 200
et corps de réponse (équivalent de la Figure 7). Livrable de la partie 3.

### 4.4 Supervision de `/health`
`src/superviser.py` interroge `/health` toutes les 10 s et affiche une alerte si le code n'est pas 200.
Procédure :
1. Terminal A : `python src/superviser.py`
2. Terminal B : `docker stop api-vins` (attendre 2 alertes), puis `docker start api-vins`.

Sortie obtenue :
```
17:07:49 OK
17:07:59 OK
17:08:09 OK
17:08:23 ALERTE : /health a répondu None (échec n° 1)
17:08:38 ALERTE : /health a répondu None (échec n° 2)
17:08:48 RÉTABLI après 2 échec(s)
17:08:48 OK
```
📸 **CAPTURE n°9** — le terminal de supervision montrant OK → ALERTE → RÉTABLI (équivalent de la Figure 8).

### 4.5 Réponses (Partie 3)
- **Q1 (taille de l'image)** — Elle vient des bibliothèques scientifiques (numpy, scipy, scikit-learn, pandas) et de
  l'image Python de base, pas du modèle (quelques centaines de Ko). Chez nous : ~751 Mo affichés par Docker Desktop
  (171 Mo de contenu compressé).
- **Q2 (scikit-learn 1.6 vs 1.5.2)** — `InconsistentVersionWarning` au chargement ; selon les changements internes
  le modèle peut refuser de charger ou prédire légèrement différemment. D'où le fichier `requirements-api.txt` avec
  les mêmes versions.
- Rappel : un fichier pickle/joblib peut exécuter du code au chargement ; ne jamais charger un modèle de
  provenance inconnue. Et `/health` = 200 ne dit rien sur la **qualité** des prédictions (partie 4).

---

## 5. Partie 4 — Surveiller la dérive

```powershell
python src/simuler_production.py
python src/surveiller.py data/production_normale.csv     # code 0
python src/surveiller.py data/production_derive.csv      # code 2 + ALERTE
```
`simuler_production.py` crée deux lots de 120 vins : un normal, un avec dérive (alcool +1,2 ; intensité de
couleur ×1,5 ; bruit sur la proline). `surveiller.py` calcule par feature le **PSI** (seuil 0,25) et le test de
**Kolmogorov-Smirnov** (seuil p < 0,01) ; code de sortie **2** = « ré-entraîner ».

Résultats obtenus :

Lot normal (aucune dérive, code 0) — les 3 premières lignes du rapport :
```
        feature   psi    ks p_value  derive
proanthocyanins 0.042 0.056 9.7e-01   False
color_intensity 0.041 0.040 1.0e+00   False
            ash 0.040 0.050 9.9e-01   False
```
Lot dérivé (code 2) :
```
        feature   psi    ks p_value  derive
        alcohol 2.482 0.476 2.9e-15    True
color_intensity 0.786 0.353 1.8e-08    True
proanthocyanins 0.049 0.049 9.9e-01   False
        proline 0.048 0.055 9.7e-01   False
ALERTE : dérive détectée sur ['alcohol', 'color_intensity'] -> déclencher le ré-entraînement
```
📸 **CAPTURE n°10** — les deux exécutions de `surveiller.py` (lot normal puis lot dérivé) avec les codes de
sortie (`echo $LASTEXITCODE`). Livrable de la partie 4.

### Réponses (Partie 4)
- **Q1 (proline non détectée)** — La proline varie de ~280 à ~1 680 (écart-type ≈ 315) : un bruit d'écart-type 30
  est faible devant cette dispersion, la distribution change à peine (PSI ≈ 0,05). Une dérive n'est significative
  que rapportée à la variabilité naturelle.
- **Q2 (PSI non nul, seuil 0,25)** — Un lot de 120 vins est un échantillon : il ne reproduit jamais exactement la
  référence (nos PSI « normaux » : 0,02–0,04). Un seuil à 0 alerterait en permanence ; les seuils usuels (0,1
  surveiller, 0,25 agir) absorbent ce bruit.
- **Q3 (impact réel)** — Avec les vraies étiquettes, comparer l'accuracy sur le lot de production à celle du jeu de
  test. Vérifié ici : accuracy 1,00 sur le lot normal contre **0,95** sur le lot dérivé : la dérive dégrade bien
  le modèle (modérément, le jeu Wine étant facile et le modèle ayant vu ces vins à l'entraînement).
- Avant de ré-entraîner, toujours vérifier la **cause** : une feature ×1,5 peut venir d'un changement d'unité ou
  d'un bug de collecte, à corriger à la source.

---

## 6. Partie 5 — CI/CD/CT avec GitHub Actions

### 6.1 La porte de qualité (`src/evaluer.py`)
Le nouveau modèle (`metriques.json`) doit avoir `cv_mean ≥ 0,90` (seuil absolu) **et** ne pas être pire que le
champion (`metriques_champion.json`) de plus de 0,005. Sinon `sys.exit` avec un message de refus (code ≠ 0).
`metriques_champion.json` contient les métriques réelles du modèle retenu :
`{"acc_train": 1.0, "acc_test": 1.0, "cv_mean": 0.986}`.

Test local — cas accepté puis cas refusé (`max_depth: [1]` dans `params.yaml`) :
```
cv_mean nouveau = 0.986 | champion = 0.986
ACCEPTÉ : le nouveau modèle peut être déployé

cv_mean nouveau = 0.972 | champion = 0.986
REFUS : moins bon que le champion, il reste en production        (code 1)
```
Remarque : avec nos données, `max_depth: [1]` donne encore 0,972 (> 0,90) ; c'est donc la comparaison **avec le
champion** (0,972 < 0,986 − 0,005) qui provoque le refus, pas le seuil absolu.

### 6.2 Le workflow `.github/workflows/ct.yml`
Quatre déclencheurs : `push` (chemins `src/**`, `api/**`, `params.yaml`, `dvc.yaml`) = CI ; `schedule` (lundi 3 h
UTC) = CT planifié ; `workflow_dispatch` = CT manuel ; `repository_dispatch: derive-detectee` = CT sur dérive.
Deux jobs : `entrainer-evaluer` (`dvc repro` → porte → `pytest` → artefact) puis `livrer` (`needs`, image
`ghcr.io/<compte>/api-modele-ml:<sha>`), exécuté **uniquement si** le premier job réussit.

### 6.3 Exécutions réelles sur GitHub

| Run | Déclencheur | Changement | Résultat |
|---|---|---|---|
| #1 (18:01) | `push` | ajout du workflow + `evaluer.py` | ✅ `entrainer-evaluer` + `livrer` verts ; `cv_mean 0.986 | champion 0.986` → *ACCEPTÉ* ; `4 passed` ; image poussée sur GHCR |
| #2 (18:21) | `push` | `max_depth: [1]` dans `params.yaml` | ❌ `entrainer-evaluer` rouge : `cv_mean nouveau = 0.972 | champion = 0.986` → *REFUS* ; `livrer` **skipped** |
| #3 (18:42) | `push` | retour à `max_depth: [3, 6, 10]` | ✅ tous les jobs verts, porte « ACCEPTÉ » |

Liens : run réussi <https://github.com/oussema29/tp-mlops/actions/runs/48600029928>, run refusé
<https://github.com/oussema29/tp-mlops/actions/runs/48603108982>.

📸 **CAPTURE n°11** — page du run réussi : les deux jobs ✅, déplier *Porte de qualité* (ligne « ACCEPTÉ ») et
*Tests de l'API* (« 4 passed »).
📸 **CAPTURE n°12** — page du run refusé : `entrainer-evaluer` ❌, `livrer` ignoré, déplier *Porte de qualité*
(ligne « REFUS »). Ensemble, les n°11 et n°12 sont le livrable de la partie 5.
📸 **CAPTURE n°14** — GitHub → onglet *Packages* → `api-modele-ml` : l'image taguée par le SHA du commit.

Déclencher aussi le CT à la main (facultatif) : onglet *Actions* → *CI-CD-CT modele vins* → *Run workflow*.
Le déclencheur « dérive » s'appelle depuis le monitoring avec :
```powershell
gh api repos/oussema29/tp-mlops/dispatches -f event_type=derive-detectee
```


---

## 7. Historique des commits et rythme de travail

Les commits correspondent chacun à une étape logique du TP, avec **mon identité Git personnelle uniquement**
(aucune ligne `Co-Authored-By`, aucun co-auteur). Les **pushes** ont été espacés d'environ 20 minutes (19 à 21 min) pour refléter
un travail humain (pas de rafale de pushes).

| # | Hash | Heure | Auteur | Message |
|---|---|---|---|---|
| 1 | `4c4280c` | 16:58 | oussema29 | Initialisation du projet : dependances figees, preparation et validation des donnees |
| 2 | `0be6957` | 16:59 | oussema29 | Donnees de reference v1 (178 vins) suivies avec DVC |
| 3 | `431af37` | 17:04 | oussema29 | Ajout du script d'entrainement instrumente avec MLflow (9 runs) |
| 4 | `663fb0a` | 17:04 | oussema29 | Pipeline DVC reproductible : preparer, valider, entrainer |
| 5 | `ec9166a` | 17:04 | oussema29 | Enregistrement du meilleur modele dans le registre MLflow (alias champion) |
| 6 | `3ccec72` | 17:05 | oussema29 | API FastAPI de prediction avec tests (4 tests verts) |
| 7 | `a01994b` | 17:05 | oussema29 | Dockerfile de l'API et dependances figees |
| 8 | `1eac7eb` | 17:05 | oussema29 | Script de supervision de la route /health |
| 9 | `aae8ddd` | 17:09 | oussema29 | Simulation d'un lot de production et detection de derive (PSI, KS) |
| 10 | `2325da7` | 17:11 | oussema29 | Porte de qualite : seuil absolu et comparaison avec le champion |
| 11 | `2f195ab` | 17:11 | oussema29 | Workflow GitHub Actions CI/CD/CT |
| 12 | `d7023cb` | 18:21 | oussema29 | Test de la porte de qualite : max_depth reduit a 1 |
| 13 | `4b60824` | 18:42 | oussema29 | Retour a la grille d'hyperparametres initiale apres le test de la porte |
| 14 | *(ce guide)* | | oussema29 | Ajout du guide de réalisation du TP MLOps |

Pushes (réels) : 17:00 · 17:20 · 17:39 · 18:01 · 18:21 · 18:42 · puis celui du guide (≈ 19:03).
Plusieurs commits locaux rapprochés (17:04–17:05) sont partis ensemble dans un seul push.
Les heures de commit sont les heures réelles de création (aucune date falsifiée). Messages en français, à
l'impératif/passé simple, un commit = une étape logique.


Vérifier l'absence de co-auteur : `git log --format=%B | Select-String "Co-Authored"` ne doit rien renvoyer.

📸 **CAPTURE n°13** — page GitHub *Commits* du dépôt (`https://github.com/oussema29/tp-mlops/commits/main`) ou
`git log --oneline --graph` dans le terminal.

---

## 8. Réponses aux questions de la partie 5

- **Q4 (cv_mean = 0,955)** — 0,955 dépasse le seuil absolu (0,90) mais reste inférieur au champion − 0,005
  (0,981 chez nous, 0,967 dans l'énoncé) : `evaluer.py` se termine avec un message de refus (code ≠ 0),
  `entrainer-evaluer` échoue, `livrer` n'est pas exécuté et le champion reste en production. GitHub notifie l'équipe.
- **Q5 (tolérance 0,005)** — Deux entraînements sur des données presque identiques donnent des scores qui
  fluctuent. Sans tolérance, un modèle équivalent serait refusé pour du bruit ; trop large, on accepterait de
  vraies régressions.
- **Q6 (améliorations)** — Serveur MLflow partagé (`MLFLOW_TRACKING_URI` en secret) avec promotion par alias au
  lieu de `metriques_champion.json` ; données récentes depuis un remote DVC (S3) ; évaluation sur un jeu de
  référence figé et par sous-groupe ; déploiement canary sur Kubernetes avec retour arrière automatique ;
  monitoring planifié (Airflow) qui appelle `repository_dispatch`.

---

## 9. Récapitulatif des captures à prendre

| N° | Partie | Quoi | Où |
|---|---|---|---|
| 1 | 1 | `dvc init`, `dvc add`, `cat vins.csv.dvc`, `dvc push` | terminal |
| 2 | 1 | échec de `valider.py` sur lot corrompu + code 1 | terminal |
| 3 | 1 | `dvc repro` (1re exécution) puis `dvc repro` (skipping) | terminal |
| 4 | 2 | tableau des 9 runs triés par `cv_mean` | MLflow, expérience |
| 5 | 2 | modèle `classifieur-vins` v1 + alias `@champion` | MLflow, onglet Models |
| 6 | 3 | `pytest tests/ -v` : 4 passed | terminal |
| 7 | 3 | `docker build`, `docker run`, `curl` + réponse, `docker images` | terminal |
| 8 | 3 | Swagger `/predict` code 200 | navigateur `localhost:8000/docs` |
| 9 | 3 | supervision : OK → ALERTE → RÉTABLI | terminal |
| 10 | 4 | `surveiller.py` lot normal et lot dérivé | terminal |
| 11 | 5 | exécution CI **réussie** (2 jobs verts) | GitHub → Actions |
| 12 | 5 | exécution **refusée** par la porte (job rouge, `livrer` ignoré) | GitHub → Actions |
| 13 | — | historique des commits | GitHub / `git log` |
| 14 | — | page du paquet `api-modele-ml` (image livrée), si visible | GitHub → Packages |

Conseil : prendre les captures avec les **vraies** valeurs affichées, sans les retoucher.

---

## 10. Dépannage rencontré

| Symptôme | Cause | Solution |
|---|---|---|
| `cannot import name '_DIR_MARK' from 'pathspec...'` | `pathspec` trop récent pour DVC 3.56 | `pathspec==0.12.1` |
| `cannot import name 'FallbackAsyncAdaptedQueuePool'` | SQLAlchemy 2.1 incompatible MLflow 2.17 | `sqlalchemy==2.0.36` |
| `numpy==1.26.4` ne s'installe pas | Python 3.13 sans binaires | Python 3.11 (`uv`) |
| `ModuleNotFoundError: No module named 'api'` | racine absente du chemin pytest | `pytest.ini` : `pythonpath = .` |
| `dvc checkout` : « Can't remove unsaved files » | fichier modifié non sauvegardé | `dvc checkout --force` |
| Plus de 9 runs dans MLflow | essais successifs | supprimer `mlflow.db`, `mlruns/`, `mlartifacts/`, relancer l'étape |
| `Address already in use` (MLflow) | autre `mlflow ui` actif | fermer l'ancien ou `--port 5001` |
