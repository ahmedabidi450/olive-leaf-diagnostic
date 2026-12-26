"""Découpe train / val / test (70/15/15), stratifiée par classe, graine fixe.

Le découpage se fait par photo d'origine : chaque photo webcam a été coupée en
deux images (tophalf_ / bottomhalf_), qui doivent rester dans le même split.
Ne copie aucune image : écrit seulement la liste des fichiers de chaque split
dans data/splits.json. Usage : python prepare_data.py data/raw
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # noms de classes turcs (ı, ğ)

SEED = 42
MAX_IMAGES = 3000
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect(root):
    """Regroupe les images par nom de dossier parent (= nom de classe).

    Si le jeu de données est déjà découpé (train/test/...), les images d'une
    même classe sont fusionnées, puis redécoupées ici avec notre propre graine.
    """
    by_class = defaultdict(list)
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in EXTS:
            by_class[p.parent.name.lower()].append(str(p))
    return {c: sorted(files) for c, files in sorted(by_class.items())}


def source_photo(path):
    """Identifiant de la photo d'origine : nom de fichier sans tophalf_/bottomhalf_."""
    return re.sub(r"^(top|bottom)half_", "", Path(path).name)


def main(root):
    rng = random.Random(SEED)
    by_class = collect(root)
    total = sum(len(f) for f in by_class.values())
    # Sous-échantillonnage proportionnel si on dépasse la limite
    ratio = min(1.0, MAX_IMAGES / total)

    splits = {"train": [], "val": [], "test": []}
    for c, files in by_class.items():
        # On mélange et on découpe des groupes (photos d'origine), pas des fichiers
        groups = defaultdict(list)
        for f in files:
            groups[source_photo(f)].append(f)
        keys = sorted(groups)
        rng.shuffle(keys)
        keys = keys[: round(len(keys) * ratio)]
        n = len(keys)
        n_train, n_val = round(n * 0.70), round(n * 0.15)
        parts = {
            "train": keys[:n_train],
            "val": keys[n_train : n_train + n_val],
            "test": keys[n_train + n_val :],
        }
        for split, ks in parts.items():
            splits[split] += [(f, c) for k in ks for f in groups[k]]
        print(f"{c:25s} photos={n:4d} (train={len(parts['train'])} val={len(parts['val'])} "
              f"test={len(parts['test'])})  images: "
              + "  ".join(f"{s}={sum(len(groups[k]) for k in ks)}" for s, ks in parts.items()))

    # Vérification anti-fuite : aucun fichier ni aucune photo d'origine dans deux splits
    for key in (str, source_photo):
        sets = {k: {key(f) for f, _ in v} for k, v in splits.items()}
        assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                    or sets["val"] & sets["test"]), "Fuite entre splits !"

    out = {"classes": sorted(by_class), **splits}
    Path("data").mkdir(exist_ok=True)
    Path("data/splits.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Images utilisées : {sum(len(v) for v in splits.values())} "
          f"(sur {total} disponibles)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
