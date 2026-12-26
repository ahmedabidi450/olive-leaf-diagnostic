"""Vérifie l'ordre des classes et la prédiction de app.py sur le jeu de test.

Usage : python check_predictions.py [photo_externe.jpg ...]
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from app import CLASSES, LABELS_FR, predict

# Console Windows en cp1252 : sans ça, afficher "hastalıklı" plante le script
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
# Photos externes en chemins absolus, puis on travaille depuis le dossier du projet
# (les chemins de splits.json sont relatifs à ce dossier)
EXTERNAL = [Path(p).resolve() for p in sys.argv[1:]]
os.chdir(Path(__file__).parent)

data = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
print("Classes dans splits.json :", data["classes"])
print("Classes dans model.pt    :", CLASSES)
print("Ordre identique :", data["classes"] == CLASSES)
# Vérifie que chaque libellé du test est bien le nom du dossier parent
print("Libellé = dossier parent :",
      all(Path(f).parent.name.lower() == c for f, c in data["test"]))

# a) 10 images par classe
print("\n10 images de test par classe :")
for c in CLASSES:
    items = [f for f, lab in data["test"] if lab == c][:10]
    ok = sum(max(p := predict(Image.open(f)), key=p.get) == c for f in items)
    print(f"  {LABELS_FR[c]:7s} ({c}) : {ok}/{len(items)} bien classées")

# b) matrice de confusion sur tout le test
conf = Counter()
for f, c in data["test"]:
    p = predict(Image.open(f))
    conf[(c, max(p, key=p.get))] += 1
print("\nMatrice de confusion (lignes = vraie classe, colonnes = prédite) :")
print(" " * 16 + "".join(f"{LABELS_FR[c]:>9s}" for c in CLASSES))
for t in CLASSES:
    print(f"  {LABELS_FR[t]:14s}" + "".join(f"{conf[(t, p)]:9d}" for p in CLASSES))
total = sum(conf.values())
print(f"Précision : {sum(conf[(c, c)] for c in CLASSES)}/{total}")

# c) photos externes éventuelles
for path in EXTERNAL:
    img = Image.open(path)
    mode = img.mode
    p = predict(img)
    print(f"\n{path.name} (mode {mode}) :",
          ", ".join(f"{LABELS_FR[c]} {v * 100:.1f} %" for c, v in p.items()))
