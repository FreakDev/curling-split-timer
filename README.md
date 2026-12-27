# Curling Split Timer (CST)

Web app légère (100 % navigateur, sans backend) pour mesurer en temps réel le temps de trajet (*split time*) d'une pierre de curling entre la **back line** et la **hog line**, depuis une caméra fixe posée sur le côté de la glace après la hog line.

## Utilisation

1. Ouvrez l'application (en HTTPS sur mobile) : la caméra s'ouvre (sinon cliquez sur **Caméra**).
2. Cliquez sur **Auto-calibrer**, puis ajustez au doigt (avec loupe intégrée) les 4 repères si besoin : `Back`, `Hog`, `Maison G` et `Maison D`.
3. Cliquez sur **Glace vide** lorsque la piste est dégagée.
4. Lancez : le chronomètre démarre au passage de la back line, s'arrête au passage de la hog line et se réarme tout seul pour le lancer suivant.

## Mode debug

Page séparée `debug.html` (lien discret « debug » en haut à droite du chronomètre) : même pipeline, avec
source caméra ou vidéo locale (lecture, vitesse, image par image, analyse déterministe de toutes les images),
temps de traitement par étape (médiane / p95 / max), cadence traitée et images sautées, résolution reçue,
temps de calibration, overlays de diagnostic (grille, masque, candidats, pistes, zones HD, franchissements,
état du tracker), journal d'événements et export JSON. Sa calibration est stockée à part de celle du chronomètre.

## Développement

```bash
npm install
npm test
npm run dev
npm run build
```
