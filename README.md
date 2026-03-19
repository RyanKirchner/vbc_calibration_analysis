# VBC Calibration Analysis

Small Python utilities for collecting and analyzing VBC calibration CSV outputs from gantry test runs.

This repo is meant for quick internal analysis of:
- axis direction runs (`x_direction.csv`, `y_direction.csv`, `z_direction.csv`)
- fitting runs (`theta_fitting.csv`, `phi_fitting.csv`, `theta_phi_fitting.csv`)

The scripts generate simple metrics and plots for marker motion, confidence, and step-to-step movement.

## Repo structure

```text
src/
  import_vbc_data.py
  analyze_axis_dir.py
  analyze_cir_test.py
  snapshot_downloader.py

data/                 # raw exported run folders
collected_csvs/       # flattened CSVs collected from data/
plots/                # generated plots and metrics