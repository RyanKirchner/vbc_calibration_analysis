#!/usr/bin/env python3

from pathlib import Path
import shutil

DIRECTION_FILES = {"x_direction.csv", "y_direction.csv", "z_direction.csv"}
FITTING_FILES = {"theta_phi_fitting.csv", "theta_fitting.csv", "phi_fitting.csv"}

EXPECTED_TEST_FILES = [
    "theta_phi_fitting.csv",
    "theta_fitting.csv",
    "phi_fitting.csv",
    "x_direction.csv",
    "y_direction.csv",
    "z_direction.csv",
]

MIN_LINES_REQUIRED = 10
MAX_LINES_DIRECTION = 179
MAX_LINES_FITTING = 379


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def should_copy(filename: str, line_count: int) -> bool:
    if line_count < MIN_LINES_REQUIRED:
        return False

    if filename in DIRECTION_FILES:
        return line_count <= MAX_LINES_DIRECTION

    if filename in FITTING_FILES:
        return line_count <= MAX_LINES_FITTING

    return True


def generate_octave_commands(data_root: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd_file = output_dir / "octave_commands.txt"

    base_path = "/home/testpc/Workspace/AccuracyTestingUtilities"
    scripts_path = f"{base_path}/scripts_for_acc_mgr"

    rig_dirs = [p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("10b-")]

    with cmd_file.open("w") as f:
        for rig_dir in rig_dirs:
            for run_dir in rig_dir.iterdir():
                if not run_dir.is_dir():
                    continue

                run_id = run_dir.name
                ts = run_id.replace("-", "_")

                f.write(f"# {rig_dir.name} | {run_id}\n")

                f.write(
                    f"octave -p {base_path} "
                    f"{scripts_path}/axis_direction_analysis.m "
                    f"acc_manager_x_direction_{ts} x false\n"
                )
                f.write(
                    f"octave -p {base_path} "
                    f"{scripts_path}/axis_direction_analysis.m "
                    f"acc_manager_y_direction_{ts} y false\n"
                )
                f.write(
                    f"octave -p {base_path} "
                    f"{scripts_path}/axis_direction_analysis.m "
                    f"acc_manager_z_direction_{ts} z false\n"
                )

                f.write(
                    f"octave -p {base_path} "
                    f"{scripts_path}/phi_analysis.m "
                    f"acc_manager_phi_fitting_{ts} phi true\n"
                )
                f.write(
                    f"octave -p {base_path} "
                    f"{scripts_path}/allaxis_data_analysis.m "
                    f"acc_manager_theta_phi_fitting_{ts} phi true\n\n"
                )

    print(f"\nOctave command file created at: {cmd_file}")



def collect_all_csvs(data_root: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    rig_dirs = [p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("10b-")]

    total_copied = 0
    total_skipped = 0

    for rig_dir in rig_dirs:
        rig_name = rig_dir.name

        for run_dir in rig_dir.iterdir():
            if not run_dir.is_dir():
                continue

            run_id = run_dir.name

            for test_file in EXPECTED_TEST_FILES:
                src_path = run_dir / test_file

                if not src_path.exists():
                    print(f"Missing: {src_path}")
                    total_skipped += 1
                    continue

                lc = count_lines(src_path)

                if not should_copy(test_file, lc):
                    if lc < MIN_LINES_REQUIRED:
                        print(f"Skipping (line_count={lc} < {MIN_LINES_REQUIRED}): {src_path}")
                    else:
                        limit = 180 if test_file in DIRECTION_FILES else 380
                        print(f"Skipping (line_count={lc} >= {limit}): {src_path}")

                    total_skipped += 1
                    continue

                new_name = f"{rig_name}__{run_id}__{test_file}"
                dst_path = output_dir / new_name

                shutil.copy2(src_path, dst_path)
                total_copied += 1

    print("\nDone.")
    print(f"  Copied : {total_copied}")
    print(f"  Skipped: {total_skipped}")
    print(f"  Output : {output_dir}")


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parent.parent
    DATA_ROOT = REPO_ROOT / "data"
    OUTPUT_DIR = REPO_ROOT / "collected_csvs"

    print(f"Looking for data in: {DATA_ROOT}")

    collect_all_csvs(DATA_ROOT, OUTPUT_DIR)
    generate_octave_commands(DATA_ROOT, OUTPUT_DIR)