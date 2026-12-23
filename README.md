# SnapFace

**Déformation faciale en temps réel — OpenCV, YuNet et PyTorch sur GPU.**

![Aperçu animé](docs/media/preview.gif)

SnapFace détecte un visage dans une photo, une vidéo ou le flux d'une webcam,
le déforme sur GPU avec une grille d'échantillonnage PyTorch
(`torch.nn.functional.grid_sample`), puis le recolle sans couture dans l'image.
On peut changer d'effet à chaud, comparer avant/après, exporter un MP4 propre —
et l'un des neuf effets n'est pas une formule écrite à la main, mais un champ de
déformation **optimisé par descente de gradient**.

## Aperçu

Les neuf effets sur le même visage :

![Planche des neuf effets](docs/media/gallery/overview.jpg)

Quelques avant/après (images cliquables dans [`docs/media/gallery`](docs/media/gallery)) :

| | |
|---|---|
| **Warp appris** (`learned`) — yeux ×1,48, bouche ×1,34 | **Gros yeux** (`big_eyes`), ancré sur les landmarks |
| ![Avant/après learned](docs/media/gallery/learned.jpg) | ![Avant/après big_eyes](docs/media/gallery/big_eyes.jpg) |
| **Tourbillon** (`swirl`) | **Kaléidoscope** (`kaleidoscope`) |
| ![Avant/après swirl](docs/media/gallery/swirl.jpg) | ![Avant/après kaleidoscope](docs/media/gallery/kaleidoscope.jpg) |

Le champ appris est exprimé dans le repère normalisé du visage : il se pose sur
n'importe quel visage détecté, sans réglage.

![Warp appris sur un second visage](docs/media/learned_laurel.jpg)

### Vidéos

- [`docs/media/showreel.mp4`](docs/media/showreel.mp4) (32 s, 960×540) : les neuf
  effets, chacun en trois temps — maillage déformé + landmarks, effet seul,
  split avant/après.
- [`docs/media/clip_demo.mp4`](docs/media/clip_demo.mp4) (4 s) : le warp appris en
  split sur une vidéo téléchargée (`clip_biden.mp4`).
- [`docs/media/gallery/live.jpg`](docs/media/gallery/live.jpg) : capture de
  l'écran live (HUD, maillage, split).

## Démarrage

Prérequis : Python 3.12+ (testé sur 3.14), une carte NVIDIA pour la version GPU
(le CPU fonctionne, environ deux fois plus lent). Le modèle YuNet est déjà dans
le dépôt (`assets/`), rien à télécharger.

```bash
git clone https://github.com/THEGENTLEMAN31/snapface.git
cd snapface
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python main.py            # webcam, fenêtre live
```

L'installation se fait aussi en paquet : `pip install -e . && snapface`.

## Utilisation

Touches en cours d'exécution :

| Touche | Action |
|---|---|
| `1` … `9` | changer d'effet (transition morph) |
| `d` | maillage de déformation + landmarks YuNet |
| `s` | split avant/après (charnière au centre du visage) |
| `q` / `Échap` | quitter |

```bash
# enregistrer 10 s sans texte dans le fichier (la fenêtre garde le HUD)
./.venv/bin/python main.py --seconds 10 --record post.mp4

# démo automatique : cycle d'effets toutes les 2 s
./.venv/bin/python main.py --demo 2 --pulse 0.25 --seconds 12 --record demo.mp4

# image seule, sans webcam
./.venv/bin/python main.py --source image --image docs/media/portrait_kalpana.jpg --effect learned

# vidéo en entrée
./.venv/bin/python main.py --source video --video docs/media/clip_biden.mp4 --effect learned --split

# preuve technique : maillage + landmarks dans la vidéo
./.venv/bin/python main.py --effect swirl --debug-grid --seconds 6 --record grid.mp4

# paramètres d'effet
./.venv/bin/python main.py --effect bulge --effect-param strength=0.8
./.venv/bin/python main.py --effect kaleidoscope --effect-param segments=8
```

Liste complète des options : `./.venv/bin/python main.py --help`.

`--record` ne masque pas la fenêtre : le HUD (effet, FPS, ms par étage) reste à
l'écran, mais le fichier écrit ne contient jamais de texte. En headless
(`--clean`), aucune fenêtre n'est ouverte. À la fermeture, une ligne résume la
session : `[stats] 37 frames | 12 fps | visage 97% | detect 6.1 ms | ...`.

## Les effets

| Touche | Effet | Ce que ça fait |
|---|---|---|
| 1 | `identity` | témoin, image strictement inchangée |
| 2 | `bulge` | gonflement radial (`strength`, `radius`) |
| 3 | `pinch` | pincement radial (`strength`, `radius`) |
| 4 | `swirl` | tourbillon (`swirl_strength`) |
| 5 | `mirror` | symétrie horizontale |
| 6 | `kaleidoscope` | repli angulaire (`segments`, `spin`) |
| 7 | `big_eyes` | yeux agrandis, ancrés sur les landmarks YuNet |
| 8 | `big_mouth` | bouche agrandie, ancrée sur les landmarks YuNet |
| 9 | `learned` | champ 9×9 **optimisé** : yeux ×1,48, bouche ×1,34 |

### Le neuvième : un warp appris, pas une formule

Un filtre « gros yeux » classique est une formule réglée à la main : un rayon,
une force, un poids. Ici, on ne décrit que **le résultat attendu** — les yeux
doivent être agrandis 1,45 fois, la bouche 1,28 fois — et Adam cherche le champ
de déformation 9×9 (98 paramètres) qui y arrive, à travers `grid_sample`, sous
contraintes de lissure, de bord nul (le fond n'est jamais tiré) et de non-pli.
500 itérations, 3,8 s sur GPU, 2,7 Ko dans `assets/learned_warp.pt`. En live, le
champ coûte **0,07 ms** à froid et **0,0005 ms** une fois la grille en cache.

Changer l'effet ne demande aucune ligne de code :

```bash
./.venv/bin/python scripts/fit_warp.py --eye-mag 1.6 --mouth-mag 1.1 --preview out/fit.png
```

Détails et mesures : [`TECHNICAL.md`](TECHNICAL.md) §16.

## Comment ça marche

```
capture (MJPG 1280×720)
   └─► YuNet 480 px, 1 frame sur 2 + Lucas-Kanade entre-temps
       └─► lissage One Euro de la boîte (jitter ÷ 4,1)
           └─► crop carré 256² ──► GPU : grille + F.grid_sample (0,11 ms)
               └─► retour uint8
                   └─► fusion elliptique à bord doux (aucune couture)
                       └─► affichage HUD  /  écriture MP4 H.264
```

Tout ce qui n'est pas la déformation reste en OpenCV/numpy : PyTorch ne touche
que le crop du visage. Mesures sur RTX 3050 Laptop, 1280×720 (`scripts/bench.py`) :

| Étage | CUDA | CPU |
|---|---|---|
| détection YuNet (480 px) | 6,00 ms | 7,07 ms |
| warp `grid_sample` (256²) | **0,11 ms** | 1,58 ms |
| fusion + bord doux | 2,60 ms | 2,96 ms |
| débit bout en bout (fichier vidéo) | **69 fps** | 58 fps |

## Vérification

```bash
./.venv/bin/python -m pytest                        # 56 tests
./.venv/bin/python scripts/bench.py                 # ms/étage, GPU vs CPU, jitter
./.venv/bin/python scripts/generate_samples.py      # PNG avant/après + index.html
./.venv/bin/python scripts/gallery.py --image docs/media/portrait_kalpana.jpg \
    --video docs/media/clip_biden.mp4               # galerie du README
./.venv/bin/python scripts/demo.py --image docs/media/portrait_kalpana.jpg \
    --out docs/media/showreel.mp4 --width 960 --height 540
./.venv/bin/python scripts/fit_warp.py              # recalcule le warp appris
```

`scripts/review.py --video out.mp4 --strict` envoie une copie légère de la
vidéo à un modèle vision (Gemini, `GOOGLE_API_KEY` requis) pour un second avis
sur le rendu ; ce n'est qu'un complément, les mesures restent le juge.

## Structure du projet

```
main.py                    point d'entrée CLI
snapface/
  cli.py                   arguments et configuration
  config.py                constantes et chemins des assets
  detector.py              YuNet (ONNX) -> boîte + 5 landmarks
  tracking.py              One Euro + suivi Lucas-Kanade
  geometry.py              crop carré, masque de fusion, conversions tensor
  effects/                 9 effets + registre (`base.py`, `learned.py`, …)
  fit.py                   optimisation du champ appris (Adam + Jacobien)
  pipeline.py              boucle capture -> effet -> fusion -> affichage/MP4
  writer.py                écriture vidéo + ré-encodage H.264
  render.py                HUD, maillage, landmarks, split, bandeaux
  demo.py                  showreel (timeline, zoom, cartons)
scripts/                   démos, galerie, échantillons, benchmark, revue
tests/                     56 tests (détecteur, effets, géométrie, suivi, pipeline)
assets/                    YuNet (ONNX) + champ appris (2,7 Ko)
docs/media/                photos, vidéos, galerie et crédits
TECHNICAL.md               décisions, mesures, limites
```

## Limites connues

- **Un seul visage** par image (le plus confiant). Le multi-visages demande un
  état de suivi par visage ; `BoxTracker` est déjà instanciable plusieurs fois.
- **Pas de dé-rotation** : le crop reste aligné sur les axes ; un visage très
  incliné décale légèrement les zones du warp appris.
- **Éclairage** : en contre-jour, aucune détection n'a lieu et l'image brute est
  rendue.
- **Webcam** : la capture en MJPG atteint 15 fps sur la caméra de test ; le
  pipeline peut suivre plus vite (69 fps sur fichier).

## Médias et licences

Photos et vidéos de démonstration : domaine public (NASA, Maison-Blanche).
Voir [`docs/media/CREDITS.md`](docs/media/CREDITS.md).

## Documentation

- [`TECHNICAL.md`](TECHNICAL.md) — décisions d'implémentation, mesures, limites.
- [`AGENTS.md`](AGENTS.md) — spécification d'origine du projet.

Testé le 23 décembre 2026 sur NVIDIA RTX 3050 Laptop (CUDA 13.0),
Python 3.14, PyTorch 2.14, OpenCV 5.0.
