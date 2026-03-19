#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MARKER_LAYOUT = {
    "tooltip_marker": (11, 12, 13, 14),
}

GLOBAL_LAYOUT = {
    "frame": 0,
    "time_s": 1,
    "global_x": 2,
    "global_y": 3,
    "global_z": 4,
    "theta": 5,
    "phi": 6,
}

DATA_START_ROW = 5
MARKER_NAME = "tooltip_marker"


def parse_x_direction_csv(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, header=None)

    if raw.shape[0] <= DATA_START_ROW:
        raise ValueError(f"{csv_path} does not contain enough rows to parse (found {raw.shape[0]}).")

    data = raw.iloc[DATA_START_ROW:].copy()
    cols = {}

    cols["frame"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["frame"]], errors="coerce")
    cols["time_s"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["time_s"]], errors="coerce")

    ix, iy, iz, ic = MARKER_LAYOUT[MARKER_NAME]
    cols[f"{MARKER_NAME}_x"] = pd.to_numeric(data.iloc[:, ix], errors="coerce")
    cols[f"{MARKER_NAME}_y"] = pd.to_numeric(data.iloc[:, iy], errors="coerce")
    cols[f"{MARKER_NAME}_z"] = pd.to_numeric(data.iloc[:, iz], errors="coerce")
    cols[f"{MARKER_NAME}_conf"] = pd.to_numeric(data.iloc[:, ic], errors="coerce")

    df = pd.DataFrame(cols)
    df = df.dropna(subset=["time_s"]).reset_index(drop=True)

    return df


def pca_direction(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = points_xyz.astype(float)
    pts = pts[~np.isnan(pts).any(axis=1)]
    if pts.shape[0] < 3:
        return np.array([np.nan, np.nan, np.nan]), np.array([np.nan, np.nan, np.nan])

    centered = pts - pts.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    v1 = vt[0, :]
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    return v1, s


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def analyze_marker(df: pd.DataFrame, marker: str, conf_min: float) -> dict:
    x = df[f"{marker}_x"].to_numpy(float)
    y = df[f"{marker}_y"].to_numpy(float)
    z = df[f"{marker}_z"].to_numpy(float)
    conf = df[f"{marker}_conf"].to_numpy(float)
    t = df["time_s"].to_numpy(float)

    pts = np.stack([x, y, z], axis=1)

    n = len(df)
    duration = float(np.nanmax(t) - np.nanmin(t)) if n else np.nan
    conf_valid = conf[~np.isnan(conf)]
    conf_mean = float(np.mean(conf_valid)) if conf_valid.size else np.nan
    conf_min_val = float(np.min(conf_valid)) if conf_valid.size else np.nan
    low_conf_count = int(np.sum(conf_valid < conf_min)) if conf_valid.size else 0
    dxyz = np.diff(pts, axis=0)
    step_dist = np.linalg.norm(dxyz, axis=1)
    step_dist = step_dist[~np.isnan(step_dist)]

    step_rms = float(np.sqrt(np.mean(step_dist**2))) if step_dist.size else np.nan
    step_med = float(np.median(step_dist)) if step_dist.size else np.nan
    step_p95 = float(np.percentile(step_dist, 95)) if step_dist.size else np.nan
    total_path = float(np.sum(step_dist)) if step_dist.size else np.nan

    v1, s = pca_direction(pts)
    x_axis = np.array([1.0, 0.0, 0.0])
    v1_angle_to_x = angle_deg(v1, x_axis) if np.isfinite(v1).all() else np.nan
    linearity = float((s[0]**2) / (np.sum(s**2) + 1e-12)) if np.isfinite(s).all() else np.nan

    return {
        "marker": marker,
        "n_samples": n,
        "duration_s": duration,
        "conf_mean": conf_mean,
        "conf_min": conf_min_val,
        "low_conf_count": low_conf_count,
        "step_rms": step_rms,
        "step_median": step_med,
        "step_p95": step_p95,
        "total_path": total_path,
        "pca_v1_x": float(v1[0]) if np.isfinite(v1[0]) else np.nan,
        "pca_v1_y": float(v1[1]) if np.isfinite(v1[1]) else np.nan,
        "pca_v1_z": float(v1[2]) if np.isfinite(v1[2]) else np.nan,
        "angle_to_global_x_deg": v1_angle_to_x,
        "linearity_ratio": linearity,
    }


def save_plots(df: pd.DataFrame, marker: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t = df["time_s"].to_numpy(float)

    x = df[f"{marker}_x"].to_numpy(float)
    y = df[f"{marker}_y"].to_numpy(float)
    z = df[f"{marker}_z"].to_numpy(float)
    conf = df[f"{marker}_conf"].to_numpy(float)

    plt.figure()
    plt.plot(t, x, label="x")
    plt.plot(t, y, label="y")
    plt.plot(t, z, label="z")
    plt.xlabel("time (s)")
    plt.ylabel("position")
    plt.title(f"{marker}: position vs time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__position_vs_time.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(t, conf)
    plt.xlabel("time (s)")
    plt.ylabel("confidence")
    plt.title(f"{marker}: confidence vs time")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__confidence_vs_time.png", dpi=200)
    plt.close()

    pts = np.stack([x, y, z], axis=1)
    dxyz = np.diff(pts, axis=0)
    step_dist = np.linalg.norm(dxyz, axis=1)
    t_mid = t[1:] if len(t) > 1 else np.array([])

    plt.figure()
    if len(t_mid) and len(step_dist):
        plt.plot(t_mid, step_dist)
    plt.xlabel("time (s)")
    plt.ylabel("step distance")
    plt.title(f"{marker}: step distance (jitter proxy)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__step_distance.png", dpi=200)
    plt.close()

    step_dist_clean = step_dist.copy()
    step_dist_clean[np.isnan(step_dist_clean)] = 0.0
    cum = np.cumsum(step_dist_clean)

    plt.figure()
    if len(t_mid) and len(cum):
        plt.plot(t_mid, cum)
    plt.xlabel("time (s)")
    plt.ylabel("cumulative path length")
    plt.title(f"{marker}: cumulative path length")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__cumulative_path.png", dpi=200)
    plt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze a single x_direction.csv run and output metrics + plots.")
    ap.add_argument("--csv", required=True, help="Path to x_direction.csv (or collected CSV).")
    ap.add_argument("--outdir", default="plots/axis_direction", help="Directory to write plots + metrics.")
    ap.add_argument("--conf-min", type=float, default=0.9, help="Threshold to count low-confidence samples.")
    args = ap.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()

    df = parse_x_direction_csv(csv_path)

    metrics = [analyze_marker(df, MARKER_NAME, conf_min=args.conf_min)]
    save_plots(df, MARKER_NAME, outdir)

    metrics_df = pd.DataFrame(metrics)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / f"{csv_path.stem}__metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"Parsed rows: {len(df)}")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote plots to: {outdir}")
    print("\nSummary:")
    print(metrics_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())