# Médias : sources et licences

Toutes les photos et vidéos de démonstration de ce dépôt sont dans le domaine
public ou sous licence libre. Elles proviennent de Wikimedia Commons.

| Fichier | Source | Auteur | Licence |
|---|---|---|---|
| `portrait_kalpana.jpg` | [Kalpana Chawla, NASA photo portrait](https://commons.wikimedia.org/wiki/File:Kalpana_Chawla,_NASA_photo_portrait_in_orange_suit.jpg) | NASA | Domaine public |
| `portrait_laurel.jpg` | [Laurel Clark, NASA photo portrait](https://commons.wikimedia.org/wiki/File:Laurel_Clark,_NASA_photo_portrait_in_blue_suit.jpg) | NASA | Domaine public |
| `clip_biden.mp4` | [President Biden records a selfie video with Shawn Fain of the UAW](https://commons.wikimedia.org/wiki/File:President_Biden_records_a_selfie_video_with_Shawn_Fain_of_the_UAW.webm) | Maison-Blanche | Domaine public |

Transformations : les portraits ont été redimensionnés à 1280 px de côté ; la
vidéo a été coupée à 10 s, convertie en H.264 et réduite à 720×1280.

Les fichiers de `gallery/`, `showreel.mp4`, `clip_demo.mp4` et
`learned_laurel.jpg` sont des sorties générées par SnapFace à partir de ces
médias ; ils héritent de la même licence.

Le modèle de détection (`assets/face_detection_yunet_2023mar.onnx`) est YuNet,
distribué par OpenCV sous licence MIT (voir le dépôt opencv_zoo).
