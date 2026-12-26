# Diagnostic des maladies des feuilles d'olivier

Classification d'images de feuilles d'olivier (saine ou malade) par apprentissage par transfert avec MobileNetV2, et petite interface de bureau pour tester une photo.

> Aide au diagnostic, ne remplace pas l'avis d'un agronome.

## Technologies

Python, PyTorch, torchvision (MobileNetV2 pré-entraîné sur ImageNet), Pillow, Tkinter.

## Structure

- `prepare_data.py` : découpage train / val / test (70/15/15) par photo d'origine, pour éviter les fuites entre jeux
- `train.py` : entraînement de la nouvelle tête (backbone gelé, 3 époques, CPU) et évaluation sur le test
- `app.py` : interface Tkinter
- `check_predictions.py` : vérification des classes et matrice de confusion
- `results/` : précisions enregistrées par les scripts

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Données

Les images et le modèle entraîné ne sont pas inclus. Placez les images dans deux dossiers, dont les noms (en turc) sont ceux du jeu de données utilisé :

- `data/raw/sağlam` : feuilles saines
- `data/raw/hastalıklı` : feuilles malades

## Lancement

```bash
python prepare_data.py data/raw
python train.py              # crée model.pt
python app.py
python check_predictions.py
```

## Résultat enregistré

`results/test_accuracy.txt` : 0.9507 sur 142 images de test. Le fichier `test_accuracy_v0_avec_fuite.txt` conserve le score d'une première version dont le découpage comportait une fuite de données : il n'est pas à retenir.
