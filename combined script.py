# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 11:38:43 2025

@author: wiesbrock
"""

# -*- coding: utf-8 -*-
"""
SAM3: droplet segmentation (frame 0) + per-droplet ROI videos + schema outputs
Windows-only, GPU inference via autocast fp16

Outputs go into a folder named like the video file (without extension).
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import csv
import cv2
import numpy as np
import torch
from accelerate import Accelerator
from transformers import Sam3VideoModel, Sam3VideoProcessor


# -------------------------
# USER SETTINGS
# -------------------------
VIDEO_PATH = r"C:\Users\wiesbrock\Downloads\IMG_2861_conv.mp4"

PROMPT = "clear water droplets on a metallic surface"
# Optional:
# PROMPT = "clear water droplets on a metallic surface, a small larva inside a droplet"

THRESH = 0.10            # soft threshold for mask (try 0.06–0.15)
MIN_AREA_PX = 200        # remove tiny blobs/noise
PADDING_PX = 8           # padding around droplet bbox in ROI videos
ALPHA = 0.45             # overlay strength
CODEC = "mp4v"           # mp4 writer codec


# -------------------------
# HELPERS
# -------------------------
def overlay_mask_bgr(frame_bgr: np.ndarray, mask_bool: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    mask = (mask_bool > 0).astype(np.uint8)
    out = frame_bgr.copy()
    green = np.zeros_like(out)
    green[:, :, 1] = 255
    idx = mask.astype(bool)
    out[idx] = (out[idx] * (1 - alpha) + green[idx] * alpha).astype(np.uint8)
    return out


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def get_outdir(video_path: str) -> str:
    base = os.path.splitext(os.path.basename(video_path))[0]
    outdir = os.path.join(os.path.dirname(video_path), base)
    os.makedirs(outdir, exist_ok=True)
    return outdir


# -------------------------
# STEP 1: MASK FROM FRAME 0 (SAM3)
# -------------------------
def make_mask_from_first_frame(video_path: str, prompt: str, thresh: float):
    acc = Accelerator()
    device = acc.device
    if device.type != "cuda":
        raise RuntimeError("CUDA nicht aktiv. Prüfe PyTorch CUDA Installation.")

    print("GPU:", torch.cuda.get_device_name(0))
    torch.cuda.empty_cache()

    cap = cv2.VideoCapture(video_path)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Konnte den ersten Frame nicht lesen. Prüfe VIDEO_PATH.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)

    # Model in fp32 for stability; compute on GPU via autocast fp16
    model = Sam3VideoModel.from_pretrained("facebook/sam3").to(device)
    processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")

    session = processor.init_video_session(
        video=[frame_rgb],            # only one frame
        inference_device=device,      # GPU
        processing_device="cpu",      # stable + low VRAM
        video_storage_device="cpu",
        dtype=torch.float16,
    )
    processor.add_text_prompt(session, text=prompt)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = model(inference_session=session, frame_idx=0)
        post = processor.postprocess_outputs(session, out)

    masks = post.get("pred_masks", None) or post.get("masks", None)
    union = None

    if masks is not None:
        if torch.is_tensor(masks):
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks)

        if masks.ndim == 3:
            union = np.any(masks > thresh, axis=0)
        elif masks.ndim == 2:
            union = masks > thresh

    if union is None or not union.any():
        print("WARN: Maske ist leer. Probier THRESH=0.06 oder ändere PROMPT.")
        union = np.zeros(frame_bgr.shape[:2], dtype=bool)

    return frame_bgr, union


# -------------------------
# STEP 2+3: COMPONENTS -> SCHEMA + PER-DROPLET VIDEOS
# -------------------------
def build_components_and_outputs(
    video_path: str,
    frame0_bgr: np.ndarray,
    mask_bool: np.ndarray,
    outdir: str,
    min_area_px: int,
    padding_px: int,
    alpha: float,
    codec: str,
):
    H, W = mask_bool.shape[:2]
    binmask = (mask_bool > 0).astype(np.uint8)

    # Connected components on the mask
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binmask, connectivity=8)

    droplets = []
    droplet_id = 0

    # ID mask (uint16) so IDs >255 stay valid
    id_mask = np.zeros((H, W), dtype=np.uint16)

    # Schema overlay base: show mask in gray + also show original frame faintly if you want
    overlay = overlay_mask_bgr(frame0_bgr, mask_bool, alpha=alpha)

    for lab in range(1, num_labels):
        x, y, w, h, area = stats[lab]
        if area < min_area_px:
            continue

        droplet_id += 1
        cx, cy = centroids[lab]

        x0 = clamp(x - padding_px, 0, W - 1)
        y0 = clamp(y - padding_px, 0, H - 1)
        x1 = clamp(x + w + padding_px, 0, W)
        y1 = clamp(y + h + padding_px, 0, H)

        # Write component to id mask
        id_mask[labels == lab] = droplet_id

        # ROI-specific binary mask (0/1) for cutting out video
        roi_mask = (labels[y0:y1, x0:x1] == lab).astype(np.uint8)

        droplets.append({
            "id": droplet_id,
            "area_px": int(area),
            "cx": float(cx),
            "cy": float(cy),
            "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
            "roi_mask": roi_mask,
        })

        # Draw bbox + ID on schema
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
        cv2.putText(
            overlay,
            str(droplet_id),
            (int(cx), int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    if not droplets:
        raise RuntimeError("Keine Droplets gefunden. MIN_AREA_PX senken oder Maske prüfen.")

    # --- Save schema outputs ---
    cv2.imwrite(os.path.join(outdir, "frame0_mask.png"), (binmask * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(outdir, "frame0_overlay.png"), overlay)
    cv2.imwrite(os.path.join(outdir, "droplet_id_mask.png"), id_mask)  # 16-bit PNG
    cv2.imwrite(os.path.join(outdir, "droplet_schema.png"), overlay)   # alias (same overlay)

    # CSV
    csv_path = os.path.join(outdir, "droplets.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "area_px", "cx", "cy", "x0", "y0", "x1", "y1"]
        )
        writer.writeheader()
        for d in droplets:
            writer.writerow({k: d[k] for k in writer.fieldnames})

    print(f"Droplets gefunden: {len(droplets)}")
    print("Schema/Meta gespeichert in:", outdir)

    # --- Create per-droplet videos ---
    droplets_dir = os.path.join(outdir, "droplet_videos")
    os.makedirs(droplets_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Konnte Video nicht öffnen.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    # Create one writer per droplet (ok for ~15; for hundreds we'd batch)
    writers = []
    for d in droplets:
        w_roi = d["x1"] - d["x0"]
        h_roi = d["y1"] - d["y0"]
        out_path = os.path.join(droplets_dir, f"droplet_{d['id']:03d}.mp4")
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), fps, (w_roi, h_roi), True)
        writers.append(vw)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for d, vw in zip(droplets, writers):
            x0, y0, x1, y1 = d["x0"], d["y0"], d["x1"], d["y1"]
            roi = frame[y0:y1, x0:x1]             # BGR ROI
            m = d["roi_mask"]                     # 0/1 mask in ROI

            roi_out = roi.copy()
            roi_out[m == 0] = 0                   # background black, droplet kept
            vw.write(roi_out)

        frame_idx += 1
        if frame_idx % 300 == 0:
            print("Video frames geschrieben:", frame_idx)

    cap.release()
    for vw in writers:
        vw.release()

    print("Einzelvideos gespeichert in:", droplets_dir)


def main():
    outdir = get_outdir(VIDEO_PATH)
    print("Output-Ordner:", outdir)

    # 1) Mask
    frame0_bgr, mask_bool = make_mask_from_first_frame(VIDEO_PATH, PROMPT, THRESH)

    # 2) Droplet videos + 3) Schema
    build_components_and_outputs(
        video_path=VIDEO_PATH,
        frame0_bgr=frame0_bgr,
        mask_bool=mask_bool,
        outdir=outdir,
        min_area_px=MIN_AREA_PX,
        padding_px=PADDING_PX,
        alpha=ALPHA,
        codec=CODEC,
    )

    print("DONE.")
    print("Prompt:", PROMPT, "| THRESH:", THRESH, "| MIN_AREA_PX:", MIN_AREA_PX)


if __name__ == "__main__":
    main()
