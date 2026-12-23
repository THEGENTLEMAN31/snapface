# SnapFace — décisions techniques

Ce document consigne les choix d'implémentation de la v2, les mesures qui les
justifient, et les options écartées. Il est destiné à la relecture technique :
le README explique l'usage, ce fichier explique le pourquoi.

## Contrainte directrice

Une frame à 30 fps dispose d'un budget de 33 ms. Tout ce qui n'est pas
indispensable dans la boucle est mesuré, et le GPU n'est utilisé que là où il
apporte quelque chose : la grille d'échantillonnage du visage.

Mesures (RTX 3050 Laptop, crop 256, frame 1280×720, `scripts/bench.py`) :

| Étage | CUDA (médiane) | CPU (médiane) | Rôle |
|---|---|---|---|
| détection YuNet (480 px) | 6,00 ms | 7,07 ms | avant-plan, 1 frame sur 2 |
| copie vers tensor | 0,45 ms | 0,43 ms | CPU → GPU |
| warp `grid_sample` | **0,11 ms** | 1,58 ms | cœur de l'effet |
| retour en uint8 | 0,59 ms | 0,40 ms | GPU → CPU |
| fusion + feather | 2,60 ms | 2,96 ms | numpy |
| **total / frame** | **9,74 ms** | **12,43 ms** | |
| débit théorique | 103 fps | 81 fps | |
| débit mesuré (flux 1280×720) | **69,2 fps** | 57,7 fps | visage détecté sur 100 % des frames |

Conséquence contre-intuitive et assumée : **le warp GPU ne représente que 1,1 %
du budget**. Le coût est la détection et la fusion, pas la déformation. C'est
précisément pour cela que PyTorch est cantonné au crop.

## Décisions

### 1. YuNet (ONNX) plutôt que MediaPipe FaceMesh

YuNet détecte et fournit 5 landmarks pour ~7 ms sur un frame de 480 px, sans
dépendance supplémentaire (`cv2.FaceDetectorYN` lit l'ONNX directement).
MediaPipe apporterait 468 points (déformations par zones du visage, morphing
plus crédible) mais ajoute une dépendance, un modèle à télécharger et un coût
d'inférence supérieur sur un CPU déjà chargé.

Décision : YuNet pour la v2. MediaPipe reste la piste d'extension pertinente si
l'objectif devient « morphing facial crédible » plutôt que « déformation
géométrique temps réel ».

### 2. Correctif : le format de sortie de `FaceDetectorYN` a changé

En OpenCV 5, chaque ligne vaut `[x, y, w, h, 5×(lx, ly), score]` : le score est
la **dernière** colonne, pas la cinquième. Le code initial lisait
`row[4]` comme score (on obtenait 239,3 au lieu de 0,92) et décalait les
landmarks d'un cran. Les effets centrés (bulge, swirl) le masquaient ; les
effets ancrés l'ont révélé immédiatement.

Régression couverte par `tests/test_detector.py` : score dans `]0,1]`,
landmarks dans la boîte, ordre anatomique yeux < nez < bouche.

### 3. Pas de rotation d'image : des ancres dans le repère du visage

Aligner le visage par rotation d'image impose un rééchantillonnage
aller-retour (rotation, effet, rotation inverse) : deux interpolations
supplémentaires, donc de la perte de netteté et du flou de bord.

Décision : le crop reste axis-aligned ; les 5 landmarks normalisés sont passés
aux effets, qui expriment leurs déformations dans le repère du visage
(`anchors_in_crop`). Les effets deviennent insensibles à la translation et à
l'échelle du visage, sans coût de rééchantillonnage.

Limite assumée : un effet *directionnel* (miroir selon l'axe du nez) suivrait
mieux une tête très inclinée avec une vraie dé-rotation. Aucun effet livré n'est
directionnel.

### 4. One Euro plutôt qu'une moyenne exponentielle

L'EMA sur `(x, y, w, h)` introduit un compromis jitter/latence non contrôlable.
Le filtre One Euro module sa coupure selon la vitesse estimée : peu de
latence en mouvement, beaucoup de lissage à l'arrêt.

Mesure A/B sur 200 frames de visage en mouvement (translation + rotation) :

| | sans lissage | One Euro | gain |
|---|---|---|---|
| instabilité du centre (px) | 3,10 | **0,76** | ÷ 4,1 |
| variation de la taille (CV) | 2,37 % | 2,29 % | −3 % |

L'EMA précédente n'était pas mesurée ; elle n'est plus dans le code.

### 5. Lucas-Kanade épars plutôt que flux dense

La détection tourne une frame sur deux (`--det-every`). Entre deux détections,
les 5 landmarks sont suivis par `calcOpticalFlowPyrLK`, avec contrôle
aller-retour (un point dont le retour s'écarte de plus de 1,5 px est rejeté) et
seuil de 3 points valides. Si le suivi échoue, la boîte est conservée puis
expire après 0,6 s.

Le flux **dense** (Farnebäck/DIS) a été écarté : 3 à 5 ms par frame pour un gain
marginal, et un blending temporel guidé par le flux introduit du ghosting dès
que l'estimation se trompe. L'usage 1 (suivi épars) corrige le défaut visible :
plus de zone déformée figée quand le détecteur décroche.

### 6. Détection découplée par échantillonnage temporel, pas par thread

Un thread de détection supprimerait le blocage, au prix d'une boîte aux lettres
partagée, de courses possibles sur `cv2.VideoCapture` et d'un comportement non
déterministe (donc intestable).

Décision : `--det-every 2` + suivi LK. Effet mesuré : le coût de détection est
amorti de moitié (6,89 ms → ~3,4 ms par frame en moyenne), la boucle reste
mono-thread et reproductible.

### 7. Fusion : masque elliptique, alpha prémultiplié, cache

Le code initial construisait un masque rempli de 1,0 puis flouté : le flou d'une
constante reste une constante, donc **le feather ne faisait rien**. La couture
était invisible uniquement parce que le warp était identité au bord.

Corrections :
- masque smoothstep réel, de forme **elliptique** (la forme d'un visage) : un
  masque rectangulaire rendait le kaleidoscope et le miroir « carrés » ;
- fusion par `out = roi + m·(face − roi)` en float32, sans allocation inutile ;
- masque mémorisé sur une taille quantifiée au multiple de 16 puis redimensionné
  (la bbox varie à chaque frame, un cache par taille exacte ne touchait jamais) :
  fusion 4,7 ms → **2,71 ms**.

Mesure de contrôle (`seam_error`, écart max sur l'anneau de bord) :
`identity` = 2 niveaux de gris ; `swirl` = 9 ; `mirror` et `kaleidoscope` = 10
(ces deux effets modifient tout le champ, la valeur mesure la déformation, pas
une couture).

### 8. Effets ancrés plutôt que centrés

`bulge`/`pinch`/`swirl` sont centrés sur le crop : le centre géométrique du
visage n'est pas un point d'intérêt anatomique. `big_eyes` et `big_mouth`
utilisent les landmarks : deux zones de gonflement centrées sur les yeux et la
bouche, avec un poids `(1 − (r/R)²)²` (plat au centre, doux au bord).

Le même poids est utilisé pour `bulge`/`pinch`, conformément à la formule
d'origine : un poids `(1 − r/R)²` concentrait la déformation sur quelques
pixels et la rendait à peine visible.

Ces huit effets restent des formules écrites à la main. Le neuvième,
`learned` (voir §16), abandonne la formule : c'est un champ *optimisé*.

### 9. Transitions par interpolation de grilles

Deux effets de même taille produisent deux grilles `(1,2,H,W)`. Une seule
`grid_sample` sur une grille interpolée (`lerp`) donne une transition continue
entre deux effets, sans fondu d'image ni double calcul d'échantillonnage.
Coût : deux `warp()` au lieu d'un pendant 0,45 s, soit +0,13 ms.

### 10. Export vidéo : codec réel, cadence réelle

`avc1` échoue sur cette machine (pas de `h264_v4l2m2m`), `mp4v` fonctionne :
le writer sonde les codecs au lieu de supposer. La boucle tourne en temps réel
variable alors que le writer a une cadence fixe ; sans correction, une capture
de 12 s à 7 fps produisait un MP4 de 2,9 s. Le fichier est donc ré-encodé à la
fermeture avec ffmpeg, en H.264 CRF 18, à la **cadence mesurée** (`-r` avant
`-i`) : la durée du fichier correspond au temps réel.

### 11. Capture en MJPG : la webcam était le vrai goulot

La première mesure « temps réel » tombait à 4-7 fps alors que le pipeline coûte
~10 ms par frame. En cause, la capture : `cv2.VideoCapture` ouvre la webcam en
**YUYV** (non compressé), ce qui sature le bus USB pour du 720p. La même caméra
en **MJPG** monte à 15 fps, soit la limite matérielle de ce modèle.

Décision : la capture demande explicitement `CAP_PROP_FOURCC = MJPG` puis la
résolution et le FPS cible. Le pipeline ne redimensionne plus jamais une source
plus petite que le format demandé (aucun upscale inutile) : la taille de sortie
suit la source réelle.

### 12. La vidéo enregistrée n'impose plus de cacher la fenêtre

`--record` forçait `clean`, donc fermait l'aperçu : on enregistrait à l'aveugle
et les touches `1`-`8`, `d`, `s`, `q` ne répondaient plus. Le HUD était déjà
dessiné sur une **copie** de la frame avant écriture, donc la vidéo restait
propre par construction.

Décision : `--record` ne touche plus à l'affichage. `--clean` veut dire « ni
fenêtre ni overlay » (usage headless). La frame écrite ne contient jamais de
texte ; le maillage et le split, eux, sont des contenus demandés explicitement
et restent dans le fichier.

### 13. Identité gratuite et cache de grille

Deux optimisations qui se voient à l'écran :

- `identity` renvoie la frame **sans passer par PyTorch** (ni crop, ni
  rééchantillonnage) : le témoin est strictement identique à la source, ce qui
  rend le split avant/après honnête.
- `Effect.grid_for` met la grille en cache. La clé n'incluait que
  `(h, w, anchors)` et les ancres changent à chaque frame : le cache était
  invalidé en permanence. Les effets centrés déclarent maintenant
  `uses_anchors = False` et ne recalculent plus rien ; seuls `big_eyes` et
  `big_mouth` dépendent des landmarks.

### 14. OpenCV 5 : `putText` élargit l'avance des glyphes avec `thickness`

Le contour lisible du HUD était obtenu en dessinant le texte deux fois
(`thickness + 2` en sombre, puis la couleur par-dessus). Sous OpenCV 5,
`thickness` modifie aussi **l'avance** des caractères : `getTextSize` renvoie
252 px pour une chaîne à `thickness=1` et 272 px à `thickness=3`. La passe
sombre débordait donc de ~20 px et laissait les derniers caractères en fantôme
noir en fin de ligne.

Décision : le contour est obtenu par quatre passes décalées de `thickness`
pixels, à avance constante. Le bug était visible sur chaque bandeau du HUD et
du showreel.

### 15. Showreel généré, pas monté

`snapface/demo.py` assemble un MP4 continu : cartons, puis pour chaque effet une
phase « maillage » (grille déformée + landmarks), une phase effet seul et une
phase split avant/après, avec bandeaux et libellés. Le plan est un zoom lent
(Ken Burns) sur une photo, ce qui exerce le suivi sans caméra.

Les transitions utilisent le morph de grilles existant : un seul
`grid_sample` sur une grille interpolée. Rendu complet : 870 frames 720p en
~34 s sur ce poste, soit ~26 fps de rendu offline (la vidéo, elle, est à 30 fps).

### 16. Le seul effet *optimisé* : le warp appris

Les huit effets historiques sont des formules : un rayon, une force, un poids
`(1-(r/R)^2)^2`. Un filtre Snap dit exactement la même chose. Pour sortir de ce
schéma, `learned` inverse la façon d'écrire l'effet : on ne décrit plus le
*champ*, on décrit **ce qu'on veut obtenir**.

Objectif : le facteur d'agrandissement local vaut `1/det J` du champ
d'échantillonnage. On demande 1,45 autour des yeux, 1,28 autour de la bouche,
avec une gaussienne de rayon 0,24 / 0,20 comme pondération spatiale. Le champ
est un réseau de contrôle **9×9** (98 paramètres libres, le bord restant à zéro)
interpolé en bicubique vers 128² pour le calcul du Jacobien.

Trois contraintes évitent les solutions dégénérées :

- **variation totale** sur la grille de contrôle : pas de pli local ;
- **bord figé à zéro** : la déformation ne tire jamais le fond de l'image, donc
  pas de halo au recollage (le masque elliptique ne suffirait pas) ;
- **pénalité anti-pli** `relu(0,4 - det J)²` : le champ reste inversible.

Adam, 500 itérations, 3,8 s sur ce GPU. Mesures finales sur un crop de 256 :
yeux ×1,48, bouche ×1,34 (cibles 1,45 / 1,28), déplacement maximal 8,7 px,
magnification contenue dans [0,83 ; 1,51] — aucun pli. Le champ pèse 2,7 Ko
(`assets/learned_warp.pt`) et vit dans le **repère normalisé du visage**, donc
il se transfère d'une photo à n'importe quel visage détecté.

En live, le coût est celui d'une addition de tenseurs : **0,07 ms** quand la
grille doit être reconstruite (upsample du champ 9×9), **0,0005 ms** quand elle
est en cache, c'est-à-dire à chaque frame stable. Autrement dit, la partie
« réfléchie » du projet est payée une fois hors ligne, pas à 30 fps.

Limites : deux zones seulement (yeux, bouche), champ statique — un visage très
incliné décale légèrement les zones ; le raffinement serait de refitter le champ
toutes les N frames sur les landmarks courants (0,3 s, donc hors boucle).

### 17. Options écartées

- **Transfert de style neuronal (AdaIN)** : ~18 ms par frame sur ce GPU, plus
  une incohérence temporelle qui exigerait un blending par flux — pour un
  résultat visuellement déjà vu partout, et qui détournerait la thèse du projet.
  Si un « look » est souhaité, un LUT ou un rendu toon déterministe coûte
  0,5 ms et ne scintille pas par construction.
- **Réseau de flux optique (RAFT)** : 30 à 50 ms, hors budget.
- **Thread de détection**, voir §6.
- **`torch.compile` / fp16** : `grid_sample` est limité par la bande passante
  mémoire, pas par le calcul ; aucun gain attendu à 0,11 ms.

## Limites connues

- **Une seule personne** : `detect()` garde la détection la plus confiante.
  Le multi-visages demande un état de suivi par visage (structure prête :
  `BoxTracker` est instanciable plusieurs fois).
- **Pas de dé-rotation** : voir §3.
- **Caméra** : la qualité perçue dépend surtout de l'éclairage. Sur un
  contre-jour, le détecteur ne trouve rien et le pipeline rend la frame brute,
  ce qui est le comportement attendu mais peu spectaculaire.
- **`--seconds` en mode `video`** compte en temps vidéo, en mode webcam en temps
  réel.

## Reproductibilité

```bash
./.venv/bin/python -m pytest                      # 56 tests
./.venv/bin/python scripts/bench.py --json b.json # perfs + jitter A/B
./.venv/bin/python scripts/generate_samples.py --dir samples
./.venv/bin/python scripts/fit_warp.py            # warp appris (3,8 s GPU)
./.venv/bin/python scripts/demo.py                # showreel out/showreel.mp4
./.venv/bin/python scripts/review.py --video out.mp4 --strict
```

Le banc d'essai a besoin d'une vidéo contenant un visage : `--video` accepte
n'importe quel fichier local ; sinon `bench.py` fabrique un clip 1280×720 de
6 s par zoom avant sur une photo de test, si bien que les mesures de flux et de
jitter sont toujours disponibles.
