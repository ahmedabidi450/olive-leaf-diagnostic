"""Interface Tkinter minimale : choisir une photo, afficher la classe prédite."""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import torch
from PIL import Image, ImageTk

from train import EVAL_TF, build_model

# Libellés affichés ; les clés sont les noms de dossiers du jeu de données
LABELS_FR = {"sağlam": "Saine", "hastalıklı": "Malade"}

ckpt = torch.load(Path(__file__).parent / "model.pt", map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]  # même ordre que pendant l'entraînement
model = build_model(len(CLASSES), pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()


def predict(img):
    """Renvoie {nom de classe d'origine: probabilité} pour une image PIL."""
    with torch.no_grad():
        probs = torch.softmax(model(EVAL_TF(img.convert("RGB")).unsqueeze(0)), dim=1)[0]
    return {c: p.item() for c, p in zip(CLASSES, probs)}


def choose():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
    if not path:
        return
    img = Image.open(path).convert("RGB")
    probs = predict(img)
    best = max(probs, key=probs.get)
    result.config(text=f"{LABELS_FR.get(best, best)} : {probs[best] * 100:.1f} %")
    thumb = ImageTk.PhotoImage(img.resize((224, 224)))
    preview.config(image=thumb)
    preview.image = thumb  # garde une référence, sinon l'image disparaît


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Diagnostic feuille d'olivier")
    tk.Button(root, text="Choisir une photo", command=choose).pack(pady=10)
    preview = tk.Label(root)
    preview.pack()
    result = tk.Label(root, text="", font=("Arial", 14))
    result.pack(pady=10)
    tk.Label(root, text="Aide au diagnostic, ne remplace pas l'avis d'un agronome",
             fg="gray").pack(pady=(0, 10))
    root.mainloop()
