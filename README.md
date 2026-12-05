# NeuroRoute — Navigation routière intelligente (ANN + Reinforcement Learning multi-agent, SUMO)

Système de navigation qui ne cherche pas seulement le chemin le plus rapide *maintenant*, mais le meilleur
itinéraire compte tenu du **trafic futur**, en évitant d'envoyer toutes les voitures sur la même route.

```
 mesures SUMO (30 s)             prédictions +30…+180 s            choix du tronçon à chaque intersection
┌──────────────────────┐      ┌──────────────────────┐      ┌───────────────────────────────────────────┐
│ véhicules, vitesse,  │ ───▶ │  ANN (MLP 128×128)   │ ───▶ │  Double DQN multi-agent (paramètres       │
│ densité, arrêts,     │      │  temps de parcours   │      │  partagés) : prédictions ANN + charge     │
│ temps de parcours    │      │  futur par tronçon   │      │  planifiée par les autres agents          │
└──────────────────────┘      └──────────────────────┘      │  coût = temps + λ·gêne imposée aux autres │
          ▲                                                 └───────────────────────────────────────────┘
          └──────────────────────────────── SUMO (TraCI / libsumo) ◀── setRoute ◀──┘
```

> **Projet** : GPS prédictif pour le quartier d'Ariana Soghra / ESPRIT (Tunis) — un **ANN** prédit le trafic des
> prochaines minutes, des **agents de Reinforcement Learning** (un par voiture connectée) choisissent leurs routes en
> se coordonnant, le tout simulé dans **SUMO** sur les **vraies rues** (OpenStreetMap). Une application web (carte 3D
> façon GPS de jeu vidéo) utilise directement le notebook comme modèle.

| Carte en direct (simulation SUMO) | Voiture GPS guidée par ANN + RL |
|---|---|
| ![Carte en direct](docs/screenshots/app_live.png) | ![GPS](docs/screenshots/app_gps.png) |
| **Comparaison des 4 méthodes** | **Modèles (ANN, DQN, bundles)** |
| ![Résultats](docs/screenshots/app_results.png) | ![Modèles](docs/screenshots/app_models.png) |

## Sommaire

1. [Démarrage rapide (5 minutes)](#démarrage-rapide-5-minutes)
2. [Installation pas à pas (Windows, Linux, macOS)](#installation-pas-à-pas)
3. [Utiliser l'application](#utiliser-lapplication)
4. [Entraîner / ré-entraîner le modèle (Colab ou local)](#entraîner--ré-entraîner-le-modèle)
5. [Modifier le code (notebook, serveur, interface)](#modifier-le-code)
6. [Dépannage](#dépannage)
7. [Architecture, réseau, méthodes, résultats](#architecture--le-notebook-est-le-modèle-de-lapplication)
8. [Structure du dépôt](#structure-du-dépôt)

## Démarrage rapide (5 minutes)

Prérequis : **Git** et **Python 3.10, 3.11 ou 3.12** (64 bits). Pas besoin de Node.js, ni de GPU, ni d'installer SUMO
à part (il est installé par `pip`).

**Windows (PowerShell)**

```powershell
git clone https://github.com/RayenBY/NeuroRoute.git
cd NeuroRoute
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app/run.py
```

**Linux / macOS**

```bash
git clone https://github.com/RayenBY/NeuroRoute.git
cd NeuroRoute
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # macOS : pip install torch
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app/run.py
```

Le navigateur s'ouvre sur **http://localhost:8000**. Au premier lancement le serveur exécute les cellules du notebook
et construit le réseau SUMO d'Ariana Soghra (~10 s), puis charge le modèle entraîné fourni dans
`app/models/bundles/`. Arrêt : `Ctrl+C` dans le terminal.

## Installation pas à pas

### 1. Python

- Windows : https://www.python.org/downloads/ → cochez **« Add python.exe to PATH »**. Vérifiez : `python --version`.
- Ubuntu/Debian : `sudo apt install python3 python3-venv python3-pip`.
- macOS : `brew install python@3.12`.

Python 3.13+ peut ne pas encore avoir de paquets `eclipse-sumo`/`libsumo` : restez en 3.10–3.12.

### 2. Récupérer le projet

```powershell
git clone https://github.com/RayenBY/NeuroRoute.git
cd NeuroRoute
```

Pour mettre à jour plus tard : `git pull`.

### 3. Environnement virtuel et dépendances

Toutes les commandes se lancent **depuis la racine du dépôt** (le dossier `NeuroRoute`).

| Paquet | Rôle |
|---|---|
| `torch` (CPU) | ANN et réseau Q (installé à part pour prendre la version CPU, beaucoup plus légère) |
| `eclipse-sumo`, `libsumo`, `traci`, `sumolib` **1.29.0** | simulateur SUMO + `netconvert` (version fixée : le réseau doit être identique partout) |
| `numpy`, `scipy`, `pandas`, `matplotlib` | calcul, plus courts chemins (Dijkstra creux), figures du notebook |
| `fastapi`, `uvicorn`, `python-multipart` | serveur web |
| `nbformat`, `nbclient`, `ipykernel` | exécution du notebook depuis l'application |

Vérification rapide :

```powershell
.venv\Scripts\python -c "import torch, libsumo, sumolib, scipy; print('ok', torch.__version__)"
```

### 4. Lancer

```powershell
.venv\Scripts\python app/run.py                    # http://localhost:8000 (ouvre le navigateur)
.venv\Scripts\python app/run.py --port 8080        # autre port
.venv\Scripts\python app/run.py --no-browser       # sans ouvrir le navigateur
.venv\Scripts\python app/run.py --host 0.0.0.0     # accessible depuis les autres PC du réseau local
```

L'interface est **déjà compilée** dans `app/web/dist` : Node.js n'est utile que pour modifier l'interface.

## Utiliser l'application

| Onglet | Ce qu'on peut faire |
|---|---|
| **Carte en direct** | choisir la méthode de guidage (statique, réactif, ANN, ANN + RL), la demande et la part de véhicules connectés, puis **Lancer** : la simulation SUMO tourne en direct sur la carte 3D (couleur des rues = trafic actuel ou **prédit à +60 s**, feux tricolores, véhicules). **Mode Itinéraire** : cliquez une intersection A puis B → les 4 méthodes proposent leur itinéraire ; **Démarrer le GPS** envoie une voiture dans le trafic (ruban rose, caméra embarquée, distance, ETA, prochaine manœuvre, recalculs). **Mode Accident** : cliquez une rue pour la bloquer ou la ralentir |
| **Résultats** | comparaison des 4 méthodes exportée par le notebook (temps de trajet, congestion, vitesse, répartition entre les 3 accès au pôle ESPRIT, robustesse) ; bouton **Simuler dans SUMO** pour relancer la comparaison avec d'autres paramètres (≈ 4-6 min) |
| **Modèles** | courbes d'apprentissage de l'ANN et du RL, erreur de prédiction ; **importer le zip Colab**, **exécuter le notebook ici**, activer / supprimer des bundles |
| **Notebook** | le notebook avec les sorties (figures, tableaux) de l'exécution qui a produit le modèle actif |

## Entraîner / ré-entraîner le modèle

Le modèle fourni a été entraîné en mode complet. Pour en produire un nouveau :

**Option A — Google Colab (aucune installation)**

1. https://colab.research.google.com → *Fichier → Importer le notebook* → `notebook/SmartRouting_ANN_RL_SUMO.ipynb`.
2. *Exécution → Tout exécuter* (la 1re cellule installe SUMO 1.29.0). `QUICK = True` : ~45 min ; `QUICK = False` : ~2 h,
   résultats plus stables.
3. La dernière cellule télécharge `neuroroute_models.zip`.
4. Dans l'application : **Modèles → Importer le zip**. Le bundle est vérifié (`torch.load(weights_only=True)`, version
   du format, **même réseau** grâce à l'empreinte `city.signature`) puis activé.

**Option B — en local, depuis l'application** : **Modèles → Exécuter le notebook ici** (rapide ou complet). Le bundle
produit est importé et activé automatiquement.

**Option C — en ligne de commande**

```powershell
cd app
..\.venv\Scripts\python -m server.workers.run_notebook --out runtime/mon_run          # QUICK
..\.venv\Scripts\python -m server.workers.run_notebook --out runtime/mon_run --full   # complet
```

Le bundle est écrit dans `app/runtime/mon_run/neuroroute_models/` ; importez-le depuis l'onglet Modèles (ou copiez
ses 3 fichiers dans un nouveau dossier `app/models/bundles/<nom>/`).

## Modifier le code

| Je veux modifier… | Où | Puis |
|---|---|---|
| le modèle (ville, demande, ANN, RL, planificateur) | `notebook/build_notebook.py` (le `.ipynb` est **généré**) | `python notebook/build_notebook.py`, redémarrer le serveur ; ré-entraîner si l'ANN/RL ou le réseau changent |
| les rues importées (zone, types de routes) | `notebook/make_roads_data.py` | `python notebook/make_roads_data.py` puis `build_notebook.py` (le réseau change : ré-entraîner) |
| le serveur (API, simulation en direct) | `app/server/` | redémarrer `app/run.py` |
| l'interface | `app/web/src/` | `cd app/web`, `npm install`, `npm run dev` (http://localhost:5173, API sur :8000), puis `npm run build` avant de committer |
| le fond de carte (bâtiments, espaces verts) | `app/tools/build_basemap.py` | `python app/tools/build_basemap.py` |

Ne modifiez pas le `.ipynb` à la main : il est réécrit par `build_notebook.py`. Le serveur n'a **aucune copie** du code
des modèles : tout vient des cellules taggées `neuroroute-lib` du notebook.

Travail en équipe : une branche par fonctionnalité (`git checkout -b ma-feature`), `git pull` avant de commencer, et
committez `app/web/dist` après `npm run build` si vous changez l'interface (les coéquipiers sans Node.js en ont besoin).

## Dépannage

| Problème | Solution |
|---|---|
| `python` introuvable (Windows) | réinstallez Python en cochant *Add to PATH*, ou utilisez `py -3.12 -m venv .venv` |
| `ModuleNotFoundError: libsumo` / `traci` | vous n'utilisez pas le Python du venv : lancez bien `.venv\Scripts\python ...` |
| `No matching distribution found for eclipse-sumo==1.29.0` | version de Python non supportée (prenez 3.10–3.12, 64 bits) |
| le port 8000 est occupé | `app/run.py --port 8080` |
| « Aucun modèle entraîné » | le bundle de `app/models/bundles/` ne correspond pas au réseau du notebook : ré-entraînez (voir plus haut) |
| « le bundle a été entraîné sur un autre réseau » | le zip vient d'une autre version du notebook (réseau différent) : ré-exécutez le notebook actuel |
| la carte reste vide / grise | rechargez la page (Ctrl+F5) ; vérifiez que `app/server/geo/basemap.geojson` existe |
| PowerShell refuse d'activer le venv | inutile de l'activer : appelez directement `.venv\Scripts\python` |
| simulation lente | baissez la *vitesse* ou la *demande* dans l'onglet Carte ; fermez les autres simulations (Résultats) |

## Architecture : le notebook **est** le modèle de l'application

```
notebook/SmartRouting_ANN_RL_SUMO.ipynb      ← source unique du modèle (Colab ou local)
   │  cellules taggées « neuroroute-lib » : ville, couplage SUMO (API pas-à-pas),
   │  ANN, agent DQN, planificateur d'itinéraire plan_route(), save/load_bundle()
   │
   ├── exécuté de bout en bout (Colab, ou par l'application) ──▶ neuroroute_models.zip
   │                                                              traffic_ann.pt · dqn_routing.pt · manifest.json
   ▼
app/server (FastAPI)   exécute les cellules « neuroroute-lib » du .ipynb au démarrage, charge le bundle,
                       pilote SUMO en direct (thread) et diffuse la simulation par WebSocket
app/web    (React)     carte 3D d'Ariana Soghra + GPS A→B, résultats, modèles, notebook (avec ses sorties)
```

Le serveur ne contient **aucune copie** du code des modèles : changer une cellule `neuroroute-lib` du notebook change
le comportement de l'application au prochain démarrage.

| Onglet | Contenu |
|---|---|
| **Carte en direct** | carte 3D sombre façon GPS de jeu vidéo des vraies rues d'**Ariana Soghra / ESPRIT** (OpenStreetMap) ; simulation SUMO en temps réel (1 des 4 méthodes), couleurs = trafic actuel ou **prédit par l'ANN à +60 s**, **feux tricolores SUMO** (rouge / orange / vert en direct), accidents au clic, **itinéraire A→B** de chaque méthode (`plan_route()` du notebook) et **voiture GPS** envoyée dans le trafic : ruban rose, caméra embarquée, distance restante, ETA, prochaine manœuvre avec nom de rue |
| **Résultats** | comparaison des 4 méthodes exportée par le notebook (temps moyens, congestion, vitesse, répartition entre les 3 accès au pôle, robustesse) + bouton pour **relancer la comparaison dans SUMO** avec d'autres paramètres |
| **Modèles** | courbes d'apprentissage de l'ANN, erreur par horizon vs persistance, prédiction vs réalité, apprentissage RL ; **import du zip Colab**, **exécution du notebook** depuis l'application, gestion des bundles |
| **Notebook** | le `.ipynb` avec ses sorties (figures, tableaux) de l'exécution qui a produit le modèle actif ; filtre sur les cellules utilisées par l'application |

## Le réseau : les vraies rues d'Ariana Soghra (près d'ESPRIT)

Le modèle est simulé sur **toutes les rues carrossables** de la zone (≈ 2,4 × 2,6 km), extraites d'**OpenStreetMap**
(© OpenStreetMap contributors, licence ODbL) et importées dans SUMO par `netconvert`, dans le notebook lui-même :

| | |
|---|---|
| Réseau | ≈ 860 intersections, ≈ 2 275 tronçons orientés (rues `residential`, `unclassified`, `tertiary`, `living_street`), sens uniques et interdictions de tourner d'OSM, vitesses urbaines (40 km/h quartiers, 50 km/h avenues) ; seule la partie fortement connexe est gardée |
| Feux | 23 carrefours principaux à feux adaptatifs (état SUMO affiché en direct sur la carte) |
| Destinations | **pôle ESPRIT / Technopole El Ghazala**, à l'est de l'avenue diagonale |
| Goulot d'étranglement | les **3 accès** au pôle : *accès nord*, *rond-point de l'avenue*, *rue Newton* |
| Demande | heure de pointe : quartiers résidentiels → pôle (jusqu'à 65 % des trajets), trafic de quartier, sorties du pôle ; 80 % de véhicules connectés |

Les voies de service (parkings, accès privés) et chemins piétons sont dessinés sur la carte mais pas simulés.
Les données OSM sont **embarquées dans le notebook** (cellule `ROADS_OSM_B64`, 56 Ko compressés) et la version de
SUMO est fixée (1.29.0) : Colab et l'application construisent exactement le même réseau (empreinte `city.signature`
vérifiée à l'import d'un bundle). Pas d'images Google Maps : leurs conditions interdisent d'extraire et redessiner leurs
cartes, alors qu'OSM est libre et donne les rues, bâtiments et noms vectoriels.

```powershell
.venv\Scripts\python notebook/make_roads_data.py    # rues OSM -> notebook/data/ariana_soghra_roads.osm.gz
.venv\Scripts\python notebook/build_notebook.py     # régénère le .ipynb (données embarquées)
.venv\Scripts\python app/tools/build_basemap.py     # fond de carte (bâtiments 3D, espaces verts)
```

La voiture GPS (bouton **Démarrer le GPS** après avoir choisi A et B) est un véhicule SUMO ajouté à la simulation en
cours (`traci.vehicle.add`) et enregistré comme véhicule connecté : la politique active (ANN + RL, ANN, réactif ou
statique) la re-guide à chaque intersection comme les autres agents, et elle s'arrête aux feux rouges. Elle est exclue
des indicateurs de la simulation. Chaque recalcul d'itinéraire est affiché (« recalculé ×N », ancien tracé en pointillés).

**Accidents (mode Accident)** : cliquez une rue du côté du sens à bloquer (circulation à droite).
- *Route bloquée* (vitesse max à 5 %) ou *Ralentissement ÷4* (l'accident du notebook, souvent pas assez grave pour
  qu'un détour soit plus rapide).
- *Signaler aux GPS* (par défaut) : l'accident est transmis tout de suite au service d'information trafic, comme un
  signalement Waze / Google Maps (temps actuel et prévu au moins égaux au temps de traversée ralenti, tant qu'il dure).
  Sans signalement, il n'est découvert que par les mesures agrégées toutes les 30 s, et l'ANN, entraînée sur des
  bouchons passagers, prévoit qu'il se résorbe vite : ANN + RL garde alors souvent le même itinéraire.

Ces réglages sont propres à l'application (le notebook, l'ANN et l'agent RL ne sont pas modifiés). La demande de
trafic n'est prise en compte qu'au lancement : modifiez-la puis cliquez **Relancer**.

## Résultats du modèle fourni

<!-- RESULTS -->
Bundle livré dans `app/models/bundles/` : entraîné le 2026-12-05 23:54:05 en mode **complet** (16 simulations de collecte, 50 époques ANN, 15 épisodes RL), SUMO libsumo. Demande de test ×1,3, 80 % de véhicules connectés.

**Temps de trajet moyen (s), mêmes trajets pour les 4 méthodes, 3 graines de test :**

| Méthode | graine 42 | graine 43 | graine 44 | **moyenne** |
|---|---:|---:|---:|---:|
| Statique | 436 | 423 | 395 | **418** |
| Réactif | 296 | 312 | 282 | **297** |
| ANN seul | 287 | 322 | 283 | **297** |
| **ANN + RL** | 326 | 306 | 291 | **308** |

En moyenne, ANN + RL réduit le temps de trajet de **26,4 %** par rapport au GPS statique ; écart avec le réactif : -3,7 %, avec l'ANN seul : -3,5 % (positif = ANN + RL meilleur).

Aucun épisode DQN n'a battu, en validation, l'a priori non entraîné (309 s) : le réseau retenu est donc l'a priori (prédictions ANN + intentions des autres agents, β = 1.0). La correction apprise reste un axe d'amélioration.

**Détail sur la graine 42** (celle des graphiques de l'onglet Résultats) :

| Méthode | moyen (s) | médian (s) | 95e centile (s) | véh·h | téléportations |
|---|---:|---:|---:|---:|---:|
| Statique | 436 | 270 | 1 368 | 311,0 | 116 |
| Réactif | 296 | 254 | 685 | 211,0 | 6 |
| ANN seul | 287 | 250 | 626 | 204,7 | 8 |
| **ANN + RL** | 326 | 261 | 864 | 233,1 | 14 |

**Répartition des entrées dans le pôle ESPRIT par accès (%) :**

| Méthode | accès nord | rond-point de l'avenue | rue Newton |
|---|---:|---:|---:|
| Statique | 23,4 | 58,3 | 18,2 |
| Réactif | 23,3 | 47,9 | 28,8 |
| ANN seul | 23,3 | 48,0 | 28,7 |
| **ANN + RL** | 23,5 | 44,0 | 32,5 |

**Prédiction ANN — erreur absolue moyenne (s) par horizon, validation :**

| horizon | ANN | persistance | gain ANN |
|---|---:|---:|---:|
| +30 s | 0,86 | 0,90 | 3,7 % |
| +60 s | 1,15 | 1,24 | 7,7 % |
| +90 s | 1,30 | 1,44 | 9,6 % |
| +120 s | 1,43 | 1,62 | 12,0 % |
| +150 s | 1,54 | 1,80 | 14,6 % |
| +180 s | 1,65 | 1,97 | 16,2 % |

**Robustesse** (scénarios jamais vus, temps moyen en s) :

| Scénario | Statique | Réactif | ANN seul | ANN + RL |
|---|---:|---:|---:|---:|
| demande ×1.0 | 317 | 256 | 258 | 300 |
| demande ×1.3 | 483 | 322 | 303 | 320 |
| demande ×1.5 | 587 | 343 | 336 | 365 |
| ×1.2 + accident rond-point de l'avenue | 487 | 293 | 286 | 320 |

Les écarts entre méthodes dynamiques (réactif, ANN seul, ANN + RL) sont de quelques pour cent et changent de signe d'une graine à l'autre : lisez-les sur la moyenne. Le rapport PDF détaille l'analyse.
<!-- /RESULTS -->

## Méthodes comparées

| Méthode | Principe |
|---|---|
| Statique | Dijkstra sur les temps à vide, calculé au départ (GPS sans info trafic) |
| Réactif | Dijkstra sur le trafic actuel, recalculé à chaque carrefour (≈ Google Maps / Waze) |
| ANN seul | Dijkstra sur le trafic **prédit** par l'ANN, sans coordination |
| **ANN + RL** | agent Double DQN partagé, Q résiduel : a priori (prédictions ANN + intentions des autres agents) + correction apprise ; récompense = temps + λ·externalité |

Même réseau pour tout le projet (notebook, comparaisons, carte en direct) : les rues réelles d'Ariana Soghra.

## Structure du dépôt

```
notebook/
├── SmartRouting_ANN_RL_SUMO.ipynb   notebook Colab = modèle de l'application (généré)
├── build_notebook.py                génère le .ipynb (tags « neuroroute-lib » compris)
├── make_roads_data.py               extrait les rues carrossables OSM de la zone
└── data/ariana_soghra_roads.osm.gz  rues OSM découpées à la zone (embarquées dans le notebook)
app/
├── run.py                           lance l'API + l'interface
├── tools/
│   ├── build_basemap.py             fond de carte (bâtiments, espaces verts) depuis l'extrait OSM
│   └── osm_cache/                   extrait OpenStreetMap (Overpass) de la zone + requête
├── server/
│   ├── geo/                         fond de carte (basemap.geojson)
│   ├── nb_loader.py                 exécute les cellules « neuroroute-lib » du .ipynb
│   ├── engine.py                    bundles (import zip sécurisé, activation), réseau et géométrie
│   ├── live.py                      simulation SUMO en direct (SumoRun.start/step du notebook), feux, voiture GPS
│   ├── main.py                      API REST + WebSocket + fichiers de l'interface
│   └── workers/                     processus séparés : comparaison SUMO, exécution du notebook
├── web/                             React + TypeScript + Tailwind + MapLibre GL + Recharts (dist/ = build)
├── models/bundles/                  modèles entraînés (ANN + DQN + manifeste)
└── runtime/                         fichiers générés à l'exécution (ignoré par git)
docs/screenshots/                    captures de l'application
archive/smart_routing_app_v1/        première version (simulateur NumPy), conservée pour référence
```

Données cartographiques © contributeurs OpenStreetMap (licence ODbL).
