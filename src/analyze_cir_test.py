#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MARKER_LAYOUT = {
    "back_marker":    (7, 8, 9, 10),
    "tooltip_marker": (11, 12, 13, 14),
    "top_marker":     (15, 16, 17, 18),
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


def parse_fitting_csv(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, header=None)

    if raw.shape[0] <= DATA_START_ROW:
        raise ValueError(
            f"{csv_path} does not contain enough rows to parse "
            f"(found {raw.shape[0]} rows)."
        )

    data = raw.iloc[DATA_START_ROW:].copy()
    cols: dict[str, pd.Series] = {}

    cols["frame"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["frame"]], errors="coerce")
    cols["time_s"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["time_s"]], errors="coerce")
    cols["global_x"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["global_x"]], errors="coerce")
    cols["global_y"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["global_y"]], errors="coerce")
    cols["global_z"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["global_z"]], errors="coerce")
    cols["theta"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["theta"]], errors="coerce")
    cols["phi"] = pd.to_numeric(data.iloc[:, GLOBAL_LAYOUT["phi"]], errors="coerce")

    for marker, (ix, iy, iz, ic) in MARKER_LAYOUT.items():
        cols[f"{marker}_x"] = pd.to_numeric(data.iloc[:, ix], errors="coerce")
        cols[f"{marker}_y"] = pd.to_numeric(data.iloc[:, iy], errors="coerce")
        cols[f"{marker}_z"] = pd.to_numeric(data.iloc[:, iz], errors="coerce")
        cols[f"{marker}_conf"] = pd.to_numeric(data.iloc[:, ic], errors="coerce")

    df = pd.DataFrame(cols)
    df = df.dropna(subset=["time_s"]).reset_index(drop=True)
    return df


def analyze_marker_motion(df: pd.DataFrame, marker: str, axis_name: str, conf_min: float) -> dict:
    x = df[f"{marker}_x"].to_numpy(float)
    y = df[f"{marker}_y"].to_numpy(float)
    z = df[f"{marker}_z"].to_numpy(float)
    conf = df[f"{marker}_conf"].to_numpy(float)
    t = df["time_s"].to_numpy(float)
    axis_vals = df[axis_name].to_numpy(float)

    pts = np.column_stack([x, y, z])

    n = len(df)
    duration = float(np.nanmax(t) - np.nanmin(t)) if n else np.nan
    axis_range = float(np.nanmax(axis_vals) - np.nanmin(axis_vals)) if np.isfinite(axis_vals).any() else np.nan

    conf_valid = conf[~np.isnan(conf)]
    conf_mean = float(np.mean(conf_valid)) if conf_valid.size else np.nan
    conf_min_val = float(np.min(conf_valid)) if conf_valid.size else np.nan
    low_conf_count = int(np.sum(conf_valid < conf_min)) if conf_valid.size else 0

    valid_pts = pts[~np.isnan(pts).any(axis=1)]
    dxyz = np.diff(valid_pts, axis=0) if len(valid_pts) > 1 else np.empty((0, 3))
    step_dist = np.linalg.norm(dxyz, axis=1) if len(dxyz) else np.array([])

    step_rms = float(np.sqrt(np.mean(step_dist**2))) if step_dist.size else np.nan
    step_med = float(np.median(step_dist)) if step_dist.size else np.nan
    step_p95 = float(np.percentile(step_dist, 95)) if step_dist.size else np.nan
    total_path = float(np.sum(step_dist)) if step_dist.size else np.nan

    x_valid = x[np.isfinite(x)]
    y_valid = y[np.isfinite(y)]
    z_valid = z[np.isfinite(z)]

    x_range = float(np.max(x_valid) - np.min(x_valid)) if x_valid.size else np.nan
    y_range = float(np.max(y_valid) - np.min(y_valid)) if y_valid.size else np.nan
    z_range = float(np.max(z_valid) - np.min(z_valid)) if z_valid.size else np.nan

    return {
        "marker": marker,
        "axis": axis_name,
        "n_samples": n,
        "duration_s": duration,
        "axis_range": axis_range,
        "conf_mean": conf_mean,
        "conf_min": conf_min_val,
        "low_conf_count": low_conf_count,
        "x_range": x_range,
        "y_range": y_range,
        "z_range": z_range,
        "step_rms": step_rms,
        "step_median": step_med,
        "step_p95": step_p95,
        "total_path": total_path,
    }


def save_plots(df: pd.DataFrame, marker: str, axis_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    t = df["time_s"].to_numpy(float)
    axis_vals = df[axis_name].to_numpy(float)

    x = df[f"{marker}_x"].to_numpy(float)
    y = df[f"{marker}_y"].to_numpy(float)
    z = df[f"{marker}_z"].to_numpy(float)
    conf = df[f"{marker}_conf"].to_numpy(float)

    pts = np.column_stack([x, y, z])

    plt.figure()
    plt.plot(t, axis_vals)
    plt.xlabel("time (s)")
    plt.ylabel(axis_name)
    plt.title(f"{marker}: {axis_name} vs time")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__{axis_name}__axis_vs_time.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(t, x, label="x")
    plt.plot(t, y, label="y")
    plt.plot(t, z, label="z")
    plt.xlabel("time (s)")
    plt.ylabel("position")
    plt.title(f"{marker}: XYZ vs time ({axis_name} run)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__{axis_name}__position_vs_time.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(axis_vals, x, label="x")
    plt.plot(axis_vals, y, label="y")
    plt.plot(axis_vals, z, label="z")
    plt.xlabel(axis_name)
    plt.ylabel("position")
    plt.title(f"{marker}: XYZ vs {axis_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__{axis_name}__position_vs_axis.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(t, conf)
    plt.xlabel("time (s)")
    plt.ylabel("confidence")
    plt.title(f"{marker}: confidence vs time ({axis_name} run)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__{axis_name}__confidence_vs_time.png", dpi=200)
    plt.close()

    valid_mask = ~np.isnan(pts).any(axis=1)
    valid_pts = pts[valid_mask]
    t_valid = t[valid_mask]

    dxyz = np.diff(valid_pts, axis=0) if len(valid_pts) > 1 else np.empty((0, 3))
    step_dist = np.linalg.norm(dxyz, axis=1) if len(dxyz) else np.array([])
    t_mid = t_valid[1:] if len(t_valid) > 1 else np.array([])

    plt.figure()
    if len(t_mid) and len(step_dist):
        plt.plot(t_mid, step_dist)
    plt.xlabel("time (s)")
    plt.ylabel("step distance")
    plt.title(f"{marker}: step distance ({axis_name} run)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__{axis_name}__step_distance.png", dpi=200)
    plt.close()

    step_dist_clean = step_dist.copy()
    if step_dist_clean.size:
        step_dist_clean[np.isnan(step_dist_clean)] = 0.0
    cum = np.cumsum(step_dist_clean)

    plt.figure()
    if len(t_mid) and len(cum):
        plt.plot(t_mid, cum)
    plt.xlabel("time (s)")
    plt.ylabel("cumulative path length")
    plt.title(f"{marker}: cumulative path ({axis_name} run)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{marker}__{axis_name}__cumulative_path.png", dpi=200)
    plt.close()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Analyze marker motion from theta/phi fitting CSV."
    )
    ap.add_argument("--csv", required=True, help="Path to theta_fitting.csv / phi_fitting.csv / theta_phi_fitting.csv")
    ap.add_argument("--axis", choices=["theta", "phi"], required=True, help="Which axis to analyze")
    ap.add_argument("--outdir", default="plots/circular_axis", help="Directory to write plots + metrics")
    ap.add_argument("--conf-min", type=float, default=0.9, help="Threshold to count low-confidence samples")
    ap.add_argument(
        "--markers",
        nargs="*",
        default=["tooltip_marker"],
        help="Markers to analyze (default: tooltip_marker)",
    )
    args = ap.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()

    df = parse_fitting_csv(csv_path)

    metrics = []
    for marker in args.markers:
        if f"{marker}_x" not in df.columns:
            print(f"Marker '{marker}' not found. Available: {list(MARKER_LAYOUT.keys())}")
            continue

        metrics.append(analyze_marker_motion(df, marker, args.axis, args.conf_min))
        save_plots(df, marker, args.axis, outdir)

    if not metrics:
        print("No metrics produced.")
        return 2

    metrics_df = pd.DataFrame(metrics)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / f"{csv_path.stem}__{args.axis}__metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"Parsed rows: {len(df)}")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote plots to: {outdir}")
    print("\nSummary:")
    print(metrics_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())