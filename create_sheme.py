# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 11:14:03 2025

@author: wiesbrock
"""

import os
import cv2
import numpy as np
import csv

MASK_PATH = r"frame0_mask.png"   # 0/255 Maske
OUT_DIR = "droplet_meta"
MIN_AREA_PX = 200
PADDING_PX = 8

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(MASK_PATH)
    binmask = (mask > 0).astype(np.uint8)
    H, W = binmask.shape

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binmask, connectivity=8)

    # ID-Maske (16-bit, damit IDs >255 möglich sind)
    id_mask = np.zeros((H, W), dtype=np.uint16)

    rows = []
    droplet_id = 0

    # Overlay-Hintergrund: binäre Maske als grau
    overlay = cv2.cvtColor((binmask * 180).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    for lab in range(1, num_labels):
        x, y, w, h, area = stats[lab]
        if area < MIN_AREA_PX:
            continue

        droplet_id += 1
        cx, cy = centroids[lab]  # float

        x0 = clamp(x - PADDING_PX, 0, W - 1)
        y0 = clamp(y - PADDING_PX, 0, H - 1)
        x1 = clamp(x + w + PADDING_PX, 0, W)
        y1 = clamp(y + h + PADDING_PX, 0, H)

        # Komponente in ID-Maske schreiben
        id_mask[labels == lab] = droplet_id

        # Bounding box + ID in Overlay zeichnen
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
        cv2.putText(
            overlay,
            str(droplet_id),
            (int(cx), int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        rows.append({
            "id": droplet_id,
            "area_px": int(area),
            "cx": float(cx),
            "cy": float(cy),
            "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)
        })

    if droplet_id == 0:
        raise RuntimeError("Keine Droplets gefunden. MIN_AREA_PX senken oder Maske prüfen.")

    # Speichern: ID-Maske als 16-bit PNG (wichtig: IMWRITE_PNG_COMPRESSION optional)
    id_mask_path = os.path.join(OUT_DIR, "droplet_id_mask.png")
    cv2.imwrite(id_mask_path, id_mask)

    overlay_path = os.path.join(OUT_DIR, "droplet_overlay.png")
    cv2.imwrite(overlay_path, overlay)

    csv_path = os.path.join(OUT_DIR, "droplets.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("Gespeichert:")
    print(" -", id_mask_path)
    print(" -", overlay_path)
    print(" -", csv_path)
    print("Droplets:", droplet_id)

if __name__ == "__main__":
    main()
