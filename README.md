# SnapFace

Déformation faciale **temps réel** en Python. Détection par **OpenCV + YuNet
(ONNX)**, effet calculé en **PyTorch** (`torch.nn.functional.grid_sample`),
affichage live et export vidéo H.264.

Le visage est détecté, puis suivi entre deux détections par **flux optique
Lucas-Kanade** ; il est déformé par une **grille d'échantillonnage GPU** et
recollé avec un masque de fusion elliptique. Le reste de la boucle (capture,
fusion, encodage) reste en OpenCV/numpy : PyTorch ne touche que le crop du
visage.

La différence avec un filtre classique tient dans l'effet `learned` : la
déformation n'y est pas une formule écrite à la main, mais un **champ 9×9
optimisé par Adam à travers `grid_sample`** pour atteindre un objectif
d'agrandissement local, sous contraintes de lissure et d'inversibilité. Le champ
vit dans le repère normalisé du visage : calculé une fois, il s'applique en live
pour **0,07 ms** (0,0005 ms une fois la grille en cache).

Mesuré sur RTX 3050 Laptop, 1280×720, `scripts/bench.py` :

| Étage | CUDA | CPU |
|---|---|---|
| détection YuNet (480 px) | 6,00 ms | 7,07 ms |
| warp `grid_sample` (256²) | **0,11 ms** | 1,58 ms |
| fusion + feather | 2,60 ms | 2,96 ms |
| débit bout en bout (fichier) | **69 fps** | 58 fps |

Le warp ne pèse que ~1 % du budget : le coût réel est la détection et la
fusion. C'est pour cela que PyTorch est cantonné au crop.

## Démarrage

```bash
cd /home/jose/projects/snap_face
./.venv/bin/python main.py            # webcam, fenêtre live
```

Ou en installation classique :

```bash
pip install -e . && snapface
```

Touches en cours d'exécution :

| Touche | Action |
|---|---|
| `1` … `9` | changer d'effet (transition morph) |
| `d` | maillage de déformation + landmarks YuNet |
| `s` | split avant/après (charnière au centre du visage) |
| `q` / `Échap` | quitter |

## Effets

| Touche | Effet | Paramètres | Description |
|---|---|---|---|
| 1 | `identity` | — | témoin, image strictement inchangée |
| 2 | `bulge` | `strength`, `radius` | gonflement radial |
| 3 | `pinch` | `strength`, `radius` | pincement radial |
| 4 | `swirl` | `swirl_strength` | tourbillon |
| 5 | `mirror` | — | symétrie horizontale |
| 6 | `kaleidoscope` | `segments`, `spin` | repli angulaire |
| 7 | `big_eyes` | `strength`, `radius` | yeux agrandis (ancrés sur les landmarks) |
| 8 | `big_mouth` | `strength`, `radius` | bouche agrandie (ancrée sur les landmarks) |
| 9 | `learned` | `field` | warp optimisé : yeux ×1,48, bouche ×1,34 |

## Le warp appris

Un filtre « gros yeux » s'écrit d'habitude comme un blob radial : une formule
avec un rayon et une force, réglés à la main. Ici on ne décrit que **le
résultat attendu** — combien de fois les yeux et la bouche doivent être agrandis
— et l'optimiseur trouve le champ de déformation :

```bash
./.venv/bin/python scripts/fit_warp.py                          # cible canonique
./.venv/bin/python scripts/fit_warp.py --image photo.jpg        # ancré sur un visage
./.venv/bin/python scripts/fit_warp.py --eye-mag 1.6 --preview out/fit.png
```

L'objectif est le **Jacobien** du champ : on demande `1/det J = 1,45` autour des
yeux, `1,28` autour de la bouche, avec une pénalité de variation totale, un bord
de champ figé à zéro (la déformation ne tire jamais le fond) et une contrainte
anti-pli (`det J > 0,4`). 500 itérations Adam sur 98 paramètres, 3,8 s sur GPU,
puis un fichier de 2,7 Ko (`assets/learned_warp.pt`).

Le résultat mesuré sur un crop de 256 : yeux ×1,48, bouche ×1,34, déplacement
maximal 8,7 px, aucune couture. Et surtout : changer la cible (yeux ×2, bouche
×1,1, visage affiné) ne demande aucune ligne de code, seulement une autre
optimisation.

```bash
./.venv/bin/python main.py --effect learned
```

Le champ livré est calé sur une anatomie canonique (yeux à ±0,11 de largeur,
bouche à 0,71 de hauteur), pas sur la photo de test : c'est ce qui lui permet de
se poser sur n'importe quel visage détecté.

## Démonstration

Un showreel complet (tous les effets, maillage, split avant/après, cartons)
se génère en une commande, sans caméra :

```bash
./.venv/bin/python scripts/demo.py                 # -> out/showreel.mp4 (~32 s)
./.venv/bin/python scripts/demo.py --per-effect 2  # version courte
./.venv/bin/python scripts/demo.py --source webcam --out out/demo_cam.mp4
```

Le plan est un lent zoom sur la photo d'entrée : le suivi est donc exercé même
sans caméra. Chaque effet est montré en trois phases — maillage déformé, effet
seul, split avant/après — avec le nom de l'effet et ses paramètres.

## Commandes utiles

```bash
# enregistrement propre, 10 s (la fenêtre garde le HUD, le fichier reste net)
./.venv/bin/python main.py --seconds 10 --record post.mp4

# démo : cycle d'effets toutes les 2 s, avec transitions et pulsation
./.venv/bin/python main.py --demo 2 --pulse 0.25 --seconds 12 --record demo.mp4

# preuve technique : maillage + landmarks dans la vidéo
./.venv/bin/python main.py --effect swirl --debug-grid --seconds 6 --record grid.mp4

# split avant/après
./.venv/bin/python main.py --effect big_eyes --split --record split.mp4

# image seule (sans webcam)
./.venv/bin/python main.py --source image --image photo.jpg --effect bulge

# vidéo en entrée
./.venv/bin/python main.py --source video --video in.mp4 --record out.mp4

# effet et paramètres
./.venv/bin/python main.py --effect bulge --effect-param strength=0.8
./.venv/bin/python main.py --effect kaleidoscope --effect-param segments=8

# contrôle du suivi (détection une frame sur N)
./.venv/bin/python main.py --det-every 3 --min-cutoff 1.5 --beta 0.08
```

Liste complète : `./.venv/bin/python main.py --help`.

`--record` **n'enlève pas** l'affichage : la fenêtre montre l'overlay (effet,
FPS, ms par étage), le fichier reçoit l'image traitée sans aucun texte. En
headless, `--clean` supprime la fenêtre et la vidéo reste propre.

À la fermeture, une ligne de mesures résume la session :

```
[stats] 37 frames | 12 fps | visage 97% | detect 6.1 ms | warp 1.8 ms | paste 7.2 ms
```

## Vérification

```bash
./.venv/bin/python -m pytest                        # 56 tests
./.venv/bin/python scripts/generate_samples.py      # PNG par effet + index.html
./.venv/bin/python scripts/bench.py                 # ms/étage, GPU vs CPU, jitter
./.venv/bin/python scripts/fit_warp.py --preview out/fit.png   # warp appris
./.venv/bin/python scripts/review.py --video out.mp4 --strict
```

`bench.py` fabrique lui-même un clip de test à partir d'une photo si `--video`
n'est pas fourni : les mesures de flux et de jitter sont donc toujours
reproductibles.

`scripts/review.py` envoie une copie légère de la vidéo à un modèle vision
(Gemini) qui rend un verdict JSON : visage détecté, déformation lisible, zone
stable/dérive/saute, couture visible. C'est un **second avis** sur ce que les
chiffres ne captent pas ; les mesures restent le juge principal. Nécessite
`GOOGLE_API_KEY`.

## Notes

- **Matériel** : testé sur NVIDIA RTX 3050 Laptop (4 Go) / CUDA 13.0,
  `torch.cuda.is_available()` → `True`. Le CPU suffit pour tenir 30 fps.
- **Caméra** : la capture demande le format **MJPG** 1280×720 (YUYV bridait la
  webcam à 4-7 fps). La webcam de test plafonne à ~15 fps ; la boucle n'est donc
  pas limitée par le traitement mais par la source.
- **Wayland/Hyprland** : le backend Qt est forcé sur `xcb` quand `DISPLAY`
  existe (OpenCV 5 n'embarque pas de plugin wayland).
- **Fonts Qt** : si le wheel OpenCV affiche `QFontDatabase: Cannot find font
  directory`, lier n'importe quelle police système dans
  `.venv/lib/python3.*/site-packages/cv2/qt/fonts/` ; cela ne concerne que les
  widgets Qt, jamais les vidéos.
- **Codec** : le writer écrit un intermédiaire `mp4v` puis ré-encode en H.264
  (`libx264`, CRF 18) à la cadence **réellement mesurée** : la durée du fichier
  correspond au temps réel, même si la boucle tourne à 12 fps.
- **Headless** : sans `DISPLAY`, le programme passe automatiquement en mode sans
  fenêtre ; combiner `--clean --record`.
- **Éclairage** : la caméra doit voir un visage de face et éclairé. En contre-
  jour, aucune détection n'a lieu et la frame brute est rendue.

## Documentation

- [`TECHNICAL.md`](TECHNICAL.md) : décisions d'implémentation, mesures, limites.
- [`AGENTS.md`](AGENTS.md) : spec d'origine du projet.
