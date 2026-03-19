import os
import re
import subprocess
import tarfile
import tempfile
import json
from pathlib import Path
import sys

def find_snapshot_names(file_path):
    # Look for strings starting with 10000 and build Snapshot_ names
    pattern = re.compile(r'(10000[\w\d_\-]+)')
    snapshots = set()
    with open(file_path, 'r') as f:
        for line in f:
            matches = pattern.findall(line)
            for m in matches:
                snapshots.add(f"Snapshot_{m}")
    return list(snapshots)

def download_snapshot(snapshot_name, snapshot_dir):
    # Check if tar file exists
    tar_path = os.path.join(snapshot_dir, f"{snapshot_name}.tar")
    if os.path.exists(tar_path):
        print(f"{tar_path} already exists. Skipping download.")
        return tar_path
    # Download using AWS CLI (single file, no recursive/exclude/include)
    print(f"Downloading {snapshot_name}...")
    s3_path = f"s3://10b-snapshot-backup/{snapshot_name}.tar"
    local_path = os.path.join(snapshot_dir, f"{snapshot_name}.tar")
    cmd = [
        "aws", "s3", "cp", s3_path, local_path
    ]
    subprocess.run(cmd, check=True)
    if os.path.exists(local_path):
        return local_path
    return None

def extract_json_response(tar_path, extract_dir):
    outdir = os.path.join(extract_dir, os.path.basename(tar_path)[:-4])
    if os.path.exists(outdir):
        print(f"{outdir} already exists. Skipping extraction.")
        return
    with tarfile.open(tar_path, 'r') as tar:
        try:
            member = tar.getmember('json_response.json')
        except KeyError:
            print(f"json_response.json not found in {tar_path}")
            return
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(tar.extractfile(member).read())
            tmp_path = tmp.name
        os.makedirs(outdir, exist_ok=True)
        tar.extractall(path=outdir)
    # Log tool_type if present
    with open(tmp_path, 'r') as f:
        try:
            data = json.load(f)
            tool_type = data.get('tool_type', None)
            print(f"tool_type in {tar_path}: {tool_type}")
        except Exception as e:
            print(f"Error reading json_response.json in {tar_path}: {e}")
    os.remove(tmp_path)

def main():
    if len(sys.argv) < 2:
        print("Usage: python snapshot_downloader.py <input_file1.txt> [<input_file2.txt> ...]")
        sys.exit(1)

    input_files = sys.argv[1:]
    snapshot_dir = 'snapshot'
    extract_dir = 'snapshot_extracted'
    os.makedirs(snapshot_dir, exist_ok=True)
    os.makedirs(extract_dir, exist_ok=True)

    all_snapshots = set()
    for input_file in input_files:
        snapshots = find_snapshot_names(input_file)
        print(f"Found snapshots in {input_file}: {snapshots}")
        all_snapshots.update(snapshots)

    all_snapshots = list(all_snapshots)
    print(f"Total unique snapshots: {all_snapshots}")
    total = len(all_snapshots)
    for idx, snap in enumerate(all_snapshots, 1):
        print(f"Processing {idx} out of {total}: {snap}")
        tar_path = download_snapshot(snap, snapshot_dir)
        if tar_path:
            print(f"Extracting {idx} out of {total}: {os.path.basename(tar_path)}")
            extract_json_response(tar_path, extract_dir)

if __name__ == "__main__":
    main()