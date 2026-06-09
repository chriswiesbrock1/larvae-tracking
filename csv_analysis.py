import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# ============================================================
# LOAD DATA (genau wie bei dir)
# ============================================================
path = r"C:\Users\wiesbrock\Desktop\larvea tracking\videos\V1_09032026\droplet_videos\droplet_001DLC_Resnet101_larvae_singleFeb5shuffle1_snapshot_best-90.csv"

df = pd.read_csv(path, header=None, skiprows=(0,1,2))

frame = df[0].to_numpy()

pts_raw = {
    "a": {"x": df[1].to_numpy(),  "y": df[2].to_numpy(),  "like": df[3].to_numpy()},
    "b": {"x": df[4].to_numpy(),  "y": df[5].to_numpy(),  "like": df[6].to_numpy()},
    "c": {"x": df[7].to_numpy(),  "y": df[8].to_numpy(),  "like": df[9].to_numpy()},
    "d": {"x": df[10].to_numpy(), "y": df[11].to_numpy(), "like": df[12].to_numpy()},
    "e": {"x": df[13].to_numpy(), "y": df[14].to_numpy(), "like": df[15].to_numpy()},
}

order = ["a","b","c","d","e"]
LIKE_THR = 0.6

# Like-Filter → NaN
for k in order:
    bad = pts_raw[k]["like"] < LIKE_THR
    pts_raw[k]["x"] = pts_raw[k]["x"].astype(float)
    pts_raw[k]["y"] = pts_raw[k]["y"].astype(float)
    pts_raw[k]["x"][bad] = np.nan
    pts_raw[k]["y"][bad] = np.nan


# ============================================================
# HELPER: stabile Sortierung entlang Körperachse
# ============================================================
def sort_points_along_axis(points5x2, prev_axis=None):
    pts = np.asarray(points5x2, float)
    ok = np.isfinite(pts).all(axis=1)
    if ok.sum() < 3:
        return None, prev_axis

    P = pts[ok]
    center = P.mean(axis=0)
    Q = P - center

    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    axis = vt[0]
    axis /= np.linalg.norm(axis) + 1e-12

    if prev_axis is not None and np.dot(axis, prev_axis) < 0:
        axis = -axis

    proj = np.full(5, np.nan)
    proj[ok] = (pts[ok] - center) @ axis
    idx = np.argsort(np.where(np.isfinite(proj), proj, np.inf))

    return pts[idx], axis


# ============================================================
# BUILD sorted_xy  (DAS hat dir gefehlt)
# ============================================================
T = len(frame)
sorted_xy = np.full((T, 5, 2), np.nan)
prev_axis = None

for t in range(T):
    pts5 = np.array([[pts_raw[k]["x"][t], pts_raw[k]["y"][t]] for k in order])
    out = sort_points_along_axis(pts5, prev_axis)
    if out[0] is None:
        continue
    sorted_xy[t], prev_axis = out


# ============================================================
# ANGLES, CURVATURE, ANGULAR VELOCITY
# ============================================================
def angle(dx, dy):
    return np.arctan2(dy, dx)

def angle_between(v1, v2):
    dot = np.sum(v1*v2, axis=1)
    n = np.linalg.norm(v1, axis=1)*np.linalg.norm(v2, axis=1) + 1e-12
    return np.arccos(np.clip(dot/n, -1, 1))

def interp_nan(x, max_gap=10):
    s = pd.Series(x)
    xi = s.interpolate(limit_direction="both").to_numpy()
    isn = s.isna().to_numpy()
    idx = np.where(isn)[0]
    if len(idx)==0:
        return xi
    splits = np.where(np.diff(idx)!=1)[0]+1
    for run in np.split(idx, splits):
        if len(run) > max_gap:
            xi[run] = np.nan
    return xi

A,B,C,D,E = [sorted_xy[:,i,:] for i in range(5)]

AB, BC, CD, DE = B-A, C-B, D-C, E-D
AE = E-A

theta_axis = angle(AE[:,0], AE[:,1])
theta_axis = np.unwrap(interp_nan(theta_axis))

ang_vel = np.gradient(theta_axis)

ang_B = angle_between(AB, BC)
ang_C = angle_between(BC, CD)
ang_D = angle_between(CD, DE)

curvature = ang_B + ang_C + ang_D


# ============================================================
# PLOTS
# ============================================================
fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

axs[0].plot(frame, theta_axis)
axs[0].set_ylabel("body axis angle (rad)")
axs[0].grid(alpha=0.3)

axs[1].plot(frame, ang_vel)
axs[1].set_ylabel("angular velocity (rad/frame)")
axs[1].grid(alpha=0.3)

axs[2].plot(frame, ang_B, label="joint B")
axs[2].plot(frame, ang_C, label="joint C")
axs[2].plot(frame, ang_D, label="joint D")
axs[2].set_ylabel("joint angles (rad)")
axs[2].legend()
axs[2].grid(alpha=0.3)

axs[3].plot(frame, curvature)
axs[3].set_ylabel("curvature (rad)")
axs[3].set_xlabel("frame")
axs[3].grid(alpha=0.3)

plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

order = ["a","b","c","d","e"]

# Punkte aus sorted_xy holen
A, B, C, D, E = [sorted_xy[:,i,:] for i in range(5)]
P = {"a": A, "b": B, "c": C, "d": D, "e": E}

frame = np.asarray(frame)

def step_displacement(p_xy):
    """Frame-to-frame pixel shift (px/frame)"""
    dx = np.diff(p_xy[:,0])
    dy = np.diff(p_xy[:,1])
    disp = np.hypot(dx, dy)
    # gleiche Länge wie frame: vorne NaN anhängen
    return np.r_[np.nan, disp]

def displacement_from_start(p_xy):
    """Distanz zum ersten gültigen Punkt (px)"""
    x = p_xy[:,0].astype(float)
    y = p_xy[:,1].astype(float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.full(len(x), np.nan)

    if ok.any():
        i0 = np.where(ok)[0][0]
        x0, y0 = x[i0], y[i0]
        out[ok] = np.hypot(x[ok]-x0, y[ok]-y0)
    return out

# Berechnen
disp_step = {k: step_displacement(P[k]) for k in order}
disp_from0 = {k: displacement_from_start(P[k]) for k in order}

# Plot 1: frame-to-frame Verschiebung
plt.figure(figsize=(12,5))
for k in order:
    plt.plot(frame, disp_step[k], label=f"{k} step disp")
plt.title("Frame-to-frame pixel shift(px/frame)")
plt.xlabel("frame")
plt.ylabel("pixel displacement")
plt.grid(alpha=0.3)
plt.legend(ncol=3)
plt.tight_layout()
plt.show()

# Plot 2: Verschiebung relativ zum Start
plt.figure(figsize=(12,5))
for k in order:
    plt.plot(frame, disp_from0[k], label=f"{k} from start")
plt.title("Verschiebung relativ zum Start pro Punkt (px)")
plt.xlabel("frame")
plt.ylabel("distance from start")
plt.grid(alpha=0.3)
plt.legend(ncol=3)
plt.tight_layout()
plt.show()

com = np.nanmean(sorted_xy, axis=1)  # (T,2)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

order = ["a","b","c","d","e"]
frame = np.asarray(frame)

# -------- Einstellungen --------
MA_WINDOW = 15   # moving average Fenster in Frames (z.B. 5, 15, 31 ...)
PLOT_FROM_START = False  # True => zusätzlich Distanz zum Start plotten

# -------- Helper --------
def step_displacement(p_xy):
    """Frame-to-frame Pixelverschiebung (px/frame), Länge = T"""
    x = p_xy[:, 0].astype(float)
    y = p_xy[:, 1].astype(float)
    disp = np.full(len(x), np.nan)

    dx = np.diff(x)
    dy = np.diff(y)
    disp[1:] = np.hypot(dx, dy)  # disp[0] bleibt NaN
    return disp

def displacement_from_start(p_xy):
    """Distanz zum ersten gültigen Punkt (px), Länge = T"""
    x = p_xy[:, 0].astype(float)
    y = p_xy[:, 1].astype(float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.full(len(x), np.nan)
    if ok.any():
        i0 = np.where(ok)[0][0]
        x0, y0 = x[i0], y[i0]
        out[ok] = np.hypot(x[ok] - x0, y[ok] - y0)
    return out

def moving_average_nan(x, w):
    """Rolling mean, NaN-robust, center=True"""
    if w is None or w <= 1:
        return x
    return pd.Series(x).rolling(window=w, center=True, min_periods=max(1, w//2)).mean().to_numpy()

# -------- Daten pro Punkt --------
P = {k: sorted_xy[:, i, :] for i, k in enumerate(order)}

disp_step = {k: step_displacement(P[k]) for k in order}
disp_step_ma = {k: moving_average_nan(disp_step[k], MA_WINDOW) for k in order}

if PLOT_FROM_START:
    disp0 = {k: displacement_from_start(P[k]) for k in order}
    disp0_ma = {k: moving_average_nan(disp0[k], MA_WINDOW) for k in order}

# -------- Plot: 1 Subplot pro Bodypart --------
fig, axs = plt.subplots(len(order), 1, figsize=(12, 10), sharex=True)

for ax, k in zip(axs, order):
    ax.plot(frame, disp_step[k], alpha=0.35, label="raw step disp (px/frame)")
    ax.plot(frame, disp_step_ma[k], linewidth=2, label=f"moving avg (w={MA_WINDOW})")

    if PLOT_FROM_START:
        ax2 = ax.twinx()
        ax2.plot(frame, disp0[k], alpha=0.20, linestyle="--", label="raw from start (px)")
        ax2.plot(frame, disp0_ma[k], linewidth=2, linestyle="--", label=f"MA from start (w={MA_WINDOW})")
        ax2.set_ylabel("from start (px)")

        # kombiniere legends von ax und ax2 sauber
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1+h2, l1+l2, loc="upper right", fontsize=8)
    else:
        ax.legend(loc="upper right", fontsize=8)

    ax.set_ylabel(f"{k}")
    ax.grid(alpha=0.25)

axs[-1].set_xlabel("frame")
fig.suptitle("Pixelshift per bodypart (raw + moving average)", y=0.995)
plt.tight_layout()
plt.show()

'''
ang_B = angle_between(AB, BC)
ang_C = angle_between(BC, CD)
ang_D = angle_between(CD, DE)

curvature = ang_B + ang_C + ang_D
'''
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

axes[0].plot(frame, ang_B, alpha=0.35)
axes[1].plot(frame, ang_C, alpha=0.35)
axes[2].plot(frame, ang_D, alpha=0.35)

for ax in axes:
    ax.legend()
    ax.grid(True)

axes[2].set_xlabel("Frame")
plt.tight_layout()
plt.show()

    



    


plt.figure(figsize=(12,5))
for i,k in enumerate(order):
    rel = sorted_xy[:,i,:] - com
    rel_step = np.r_[np.nan, np.hypot(np.diff(rel[:,0]), np.diff(rel[:,1]))]
    plt.plot(frame, rel_step, label=f"{k} rel-to-COM")
plt.title("Frame-to-frame Verschiebung relativ zum COM (px/frame)")
plt.xlabel("frame")
plt.ylabel("pixel displacement (relative)")
plt.grid(alpha=0.3)
plt.legend(ncol=3)
plt.tight_layout()
plt.show()



