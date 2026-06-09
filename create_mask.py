# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 11:05:40 2025

@author: wiesbrock
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
import numpy as np
import torch
from accelerate import Accelerator
from transformers import Sam3VideoModel, Sam3VideoProcessor


VIDEO_PATH = r"C:\Users\wiesbrock\Desktop\larvea tracking\videos\WIN_20260120_M10.mp4"

# Prompt-Tipps (für dein Bild sehr passend)
PROMPT = "clear water droplets on a metallic surface"
# Optional, wenn Larven wirklich sichtbar sind:
# PROMPT = "clear water droplets on a metallic surface, a small larva inside a droplet"

THRESH = 0.10  # niedrig: 0.06–0.15


def overlay_mask_bgr(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    out = frame_bgr.copy()
    green = np.zeros_like(out)
    green[:, :, 1] = 255
    idx = mask.astype(bool)
    out[idx] = (out[idx] * (1 - alpha) + green[idx] * alpha).astype(np.uint8)
    return out


def main():
    acc = Accelerator()
    device = acc.device
    if device.type != "cuda":
        raise RuntimeError("CUDA nicht aktiv. Prüfe PyTorch CUDA Installation.")

    print("GPU:", torch.cuda.get_device_name(0))
    torch.cuda.empty_cache()

    # --- 1) Nur ersten Frame lesen (BGR) ---
    cap = cv2.VideoCapture(VIDEO_PATH)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Konnte den ersten Frame nicht lesen. Prüfe VIDEO_PATH.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)

    # --- 2) Modell/Processor laden ---
    # Modell in fp32 laden, aber GPU per autocast in fp16 rechnen (vermeidet dtype mismatch)
    model = Sam3VideoModel.from_pretrained("facebook/sam3").to(device)
    processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")

    # --- 3) Video-Session mit genau 1 Frame initialisieren ---
    frames = [frame_rgb]  # nur ein Frame!

    session = processor.init_video_session(
        video=frames,
        inference_device=device,   # GPU
        processing_device="cpu",   # stabil, wenig VRAM
        video_storage_device="cpu",
        dtype=torch.float16,
    )
    processor.add_text_prompt(session, text=PROMPT)

    # --- 4) Nur Frame 0 inferieren ---
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = model(inference_session=session, frame_idx=0)  # ein einzelner Forward
        post = processor.postprocess_outputs(session, out)

    masks = post.get("pred_masks", None) or post.get("masks", None)
    union = None

    if masks is not None:
        if torch.is_tensor(masks):
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks)

        # Soft threshold
        if masks.ndim == 3:
            union = np.any(masks > THRESH, axis=0)
        elif masks.ndim == 2:
            union = masks > THRESH

    if union is None or not union.any():
        print("WARN: Maske ist leer. Probier THRESH=0.06 oder ändere PROMPT.")
        union = np.zeros(frame_bgr.shape[:2], dtype=bool)

    # --- 5) Speichern: Maske + Overlay ---
    mask_png = (union.astype(np.uint8) * 255)
    overlay = overlay_mask_bgr(frame_bgr, union, alpha=0.45)

    cv2.imwrite("frame0_mask.png", mask_png)
    cv2.imwrite("frame0_overlay.png", overlay)

    print("Gespeichert: frame0_mask.png, frame0_overlay.png")
    print("Prompt:", PROMPT, "| THRESH:", THRESH)


if __name__ == "__main__":
    main()
