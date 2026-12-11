from __future__ import annotations

"""
build_cwru_all_loads.py
=======================

Build four unified CWRU 48 kHz Drive-End datasets for cross-load
bearing-fault generalization experiments.

Expected classes (10):
    Ball_007, Ball_014, Ball_021,
    IR_007, IR_014, IR_021,
    Normal,
    OR_007, OR_014, OR_021

Important design choices:
- Drive-End signal only (*_DE_time)
- Outer-race faults use @6:00 only
- Window length = 1024 points
- Candidate stride = 128 points
- Exactly 460 windows per class per load
- Each 1024-point window is reshaped to 32 x 32
- No normalization is applied here; keep raw vibration values.
  Apply model-specific normalization later.
- Randomness is NOT used to choose windows. Windows are selected evenly
  across the full recording, so rebuilding is deterministic.

Outputs:
    processed/
      CWRU_48k_load_0_CNN_data.npz
      CWRU_48k_load_1_CNN_data.npz
      CWRU_48k_load_2_CNN_data.npz
      CWRU_48k_load_3_CNN_data.npz
      dataset_report.csv
      sample_manifest.csv

Each NPZ contains:
    data         : float32, shape (4600, 32, 32)
    labels       : unicode class labels, shape (4600,)
    label_ids    : int64 class ids, shape (4600,)
    class_names  : unicode, shape (10,)
    load_hp      : int64, shape (4600,)
    window_start : int64, shape (4600,)
    source_file  : unicode, shape (4600,)

Default folder layout:
    <script folder>/
      build_cwru_all_loads.py
      48k Drive End Bearking Fault Data/
          Load_0/
          Load_1/
          Load_2/
          Load_3/
      Normal Baseline Data/
          Normal_0.mat
          Normal_1.mat
          Normal_2.mat
          Normal_3.mat

The script searches recursively, so exact subfolder capitalization is not
important as long as the MAT filenames are unchanged.
"""

from pathlib import Path
import argparse
import csv
import sys

import numpy as np
from scipy.io import loadmat


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

WINDOW_SIZE = 1024
STEP_SIZE = 128
TARGET_WINDOWS_PER_CLASS = 460

CLASS_NAMES = [
    "Ball_007",
    "Ball_014",
    "Ball_021",
    "IR_007",
    "IR_014",
    "IR_021",
    "Normal",
    "OR_007",
    "OR_014",
    "OR_021",
]

# Map output class -> source filename pattern for each load.
SOURCE_TEMPLATE = {
    "Ball_007": "B007_{load}.mat",
    "Ball_014": "B014_{load}.mat",
    "Ball_021": "B021_{load}.mat",
    "IR_007": "IR007_{load}.mat",
    "IR_014": "IR014_{load}.mat",
    "IR_021": "IR021_{load}.mat",
    "Normal": "Normal_{load}.mat",
    "OR_007": "OR007@6_{load}.mat",
    "OR_014": "OR014@6_{load}.mat",
    "OR_021": "OR021@6_{load}.mat",
}

# Explicit keys for Normal files. Normal_2.mat may contain X098 and X099;
# force the correct load-2 signal.
NORMAL_EXPECTED_DE_KEY = {
    0: "X097_DE_time",
    1: "X098_DE_time",
    2: "X099_DE_time",
    3: "X100_DE_time",
}

# A few original CWRU MAT files contain extra Drive-End variables left in the
# MATLAB workspace. Force the correct variable instead of guessing.
DE_KEY_OVERRIDES = {
    "IR014_1.mat": "X175_DE_time",
    "IR021_3.mat": "X217_DE_time",
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def find_unique_file(root: Path, filename: str) -> Path:
    """Find exactly one file with the requested name, recursively."""
    matches = [p for p in root.rglob("*") if p.is_file() and p.name.lower() == filename.lower()]

    if not matches:
        raise FileNotFoundError(
            f"Cannot find '{filename}' under:\n  {root}"
        )

    if len(matches) > 1:
        text = "\n".join(f"  - {p}" for p in matches)
        raise RuntimeError(
            f"Found more than one '{filename}'. Please remove duplicates:\n{text}"
        )

    return matches[0]


def load_drive_end_signal(mat_path: Path, load_hp: int, class_name: str) -> tuple[np.ndarray, str]:
    """
    Load the correct Drive-End vibration channel.

    Normal_2 is handled explicitly because the provided MAT file may contain
    both X098_DE_time and X099_DE_time.
    """
    mat = loadmat(mat_path)
    data_keys = [k for k in mat.keys() if not k.startswith("__")]
    de_keys = sorted(k for k in data_keys if k.endswith("_DE_time"))

    if class_name == "Normal":
        expected = NORMAL_EXPECTED_DE_KEY[load_hp]
        if expected not in mat:
            raise KeyError(
                f"{mat_path.name}: expected key '{expected}' not found.\n"
                f"Available DE keys: {de_keys}"
            )
        selected_key = expected
    elif mat_path.name in DE_KEY_OVERRIDES:
        expected = DE_KEY_OVERRIDES[mat_path.name]
        if expected not in mat:
            raise KeyError(
                f"{mat_path.name}: expected override key '{expected}' not found.\n"
                f"Available DE keys: {de_keys}"
            )
        selected_key = expected
    else:
        if len(de_keys) == 0:
            raise KeyError(
                f"{mat_path.name}: no '*_DE_time' variable found.\n"
                f"Available variables: {data_keys}"
            )
        if len(de_keys) > 1:
            raise RuntimeError(
                f"{mat_path.name}: multiple Drive-End channels found: {de_keys}\n"
                "The script refuses to guess. Check this MAT file manually."
            )
        selected_key = de_keys[0]

    signal = np.asarray(mat[selected_key], dtype=np.float32).squeeze()

    if signal.ndim != 1:
        signal = signal.reshape(-1)

    if signal.size < WINDOW_SIZE:
        raise ValueError(
            f"{mat_path.name}: signal length {signal.size} is shorter "
            f"than WINDOW_SIZE={WINDOW_SIZE}."
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(f"{mat_path.name}: signal contains NaN or Inf.")

    return signal, selected_key


def make_candidate_starts(signal_length: int) -> np.ndarray:
    """Generate fixed-stride window starting positions."""
    last_start = signal_length - WINDOW_SIZE
    return np.arange(0, last_start + 1, STEP_SIZE, dtype=np.int64)


def select_evenly(candidate_starts: np.ndarray, target_count: int) -> np.ndarray:
    """
    Select exactly target_count candidate windows evenly over the full record.
    This is deterministic and avoids a random sampling dependency.
    """
    n = candidate_starts.size

    if n < target_count:
        raise ValueError(
            f"Only {n} candidate windows are available, but {target_count} are required.\n"
            f"Try reducing TARGET_WINDOWS_PER_CLASS or STEP_SIZE."
        )

    if n == target_count:
        return candidate_starts.copy()

    indices = np.linspace(0, n - 1, num=target_count)
    indices = np.rint(indices).astype(np.int64)

    # With n >= target_count, this should be unique. Assert instead of silently
    # allowing duplicated windows.
    if np.unique(indices).size != target_count:
        raise RuntimeError(
            "Even selection produced duplicate indices. "
            "Reduce TARGET_WINDOWS_PER_CLASS."
        )

    return candidate_starts[indices]


def extract_windows(signal: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Extract 1024-point raw windows and reshape to 32x32."""
    windows = np.empty((starts.size, WINDOW_SIZE), dtype=np.float32)

    for i, start in enumerate(starts):
        windows[i] = signal[start:start + WINDOW_SIZE]

    return windows.reshape(-1, 32, 32)


def validate_output(
    X: np.ndarray,
    labels: np.ndarray,
    label_ids: np.ndarray,
    load_hp: np.ndarray,
) -> None:
    expected_total = len(CLASS_NAMES) * TARGET_WINDOWS_PER_CLASS

    if X.shape != (expected_total, 32, 32):
        raise AssertionError(f"Unexpected data shape: {X.shape}")

    if labels.shape != (expected_total,):
        raise AssertionError(f"Unexpected labels shape: {labels.shape}")

    if label_ids.shape != (expected_total,):
        raise AssertionError(f"Unexpected label_ids shape: {label_ids.shape}")

    if load_hp.shape != (expected_total,):
        raise AssertionError(f"Unexpected load_hp shape: {load_hp.shape}")

    if not np.all(np.isfinite(X)):
        raise AssertionError("Output data contains NaN or Inf.")

    for class_id, class_name in enumerate(CLASS_NAMES):
        count_name = int(np.sum(labels == class_name))
        count_id = int(np.sum(label_ids == class_id))

        if count_name != TARGET_WINDOWS_PER_CLASS:
            raise AssertionError(
                f"{class_name}: expected {TARGET_WINDOWS_PER_CLASS}, got {count_name}"
            )

        if count_id != TARGET_WINDOWS_PER_CLASS:
            raise AssertionError(
                f"class id {class_id}: expected {TARGET_WINDOWS_PER_CLASS}, got {count_id}"
            )


# ---------------------------------------------------------------------
# Main build logic
# ---------------------------------------------------------------------

def build_one_load(
    load: int,
    fault_root: Path,
    normal_root: Path,
    output_dir: Path,
    report_rows: list[dict],
    manifest_rows: list[dict],
) -> Path:

    print()
    print("=" * 72)
    print(f"Building Load {load} HP")
    print("=" * 72)

    all_X = []
    all_labels = []
    all_label_ids = []
    all_loads = []
    all_starts = []
    all_sources = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        filename = SOURCE_TEMPLATE[class_name].format(load=load)
        search_root = normal_root if class_name == "Normal" else fault_root
        mat_path = find_unique_file(search_root, filename)

        signal, de_key = load_drive_end_signal(
            mat_path=mat_path,
            load_hp=load,
            class_name=class_name,
        )

        candidate_starts = make_candidate_starts(signal.size)
        selected_starts = select_evenly(
            candidate_starts,
            TARGET_WINDOWS_PER_CLASS,
        )
        windows = extract_windows(signal, selected_starts)

        all_X.append(windows)
        all_labels.append(
            np.full(TARGET_WINDOWS_PER_CLASS, class_name, dtype=f"<U{max(map(len, CLASS_NAMES))}")
        )
        all_label_ids.append(
            np.full(TARGET_WINDOWS_PER_CLASS, class_id, dtype=np.int64)
        )
        all_loads.append(
            np.full(TARGET_WINDOWS_PER_CLASS, load, dtype=np.int64)
        )
        all_starts.append(selected_starts)
        all_sources.append(
            np.full(TARGET_WINDOWS_PER_CLASS, mat_path.name, dtype=f"<U{len(mat_path.name)}")
        )

        print(
            f"{class_name:10s} | {mat_path.name:16s} | "
            f"{de_key:14s} | signal={signal.size:7d} | "
            f"candidates={candidate_starts.size:4d} | selected={windows.shape[0]}"
        )

        report_rows.append({
            "load_hp": load,
            "class_id": class_id,
            "class_name": class_name,
            "source_file": mat_path.name,
            "source_path": str(mat_path),
            "de_key": de_key,
            "signal_length": int(signal.size),
            "window_size": WINDOW_SIZE,
            "step_size": STEP_SIZE,
            "candidate_windows": int(candidate_starts.size),
            "selected_windows": int(selected_starts.size),
            "first_start": int(selected_starts[0]),
            "last_start": int(selected_starts[-1]),
        })

        for local_idx, start in enumerate(selected_starts):
            manifest_rows.append({
                "load_hp": load,
                "class_id": class_id,
                "class_name": class_name,
                "sample_index_within_class": local_idx,
                "source_file": mat_path.name,
                "de_key": de_key,
                "window_start": int(start),
                "window_end_exclusive": int(start + WINDOW_SIZE),
            })

    X = np.concatenate(all_X, axis=0).astype(np.float32, copy=False)
    labels = np.concatenate(all_labels, axis=0)
    label_ids = np.concatenate(all_label_ids, axis=0)
    loads = np.concatenate(all_loads, axis=0)
    starts = np.concatenate(all_starts, axis=0)
    sources = np.concatenate(all_sources, axis=0)

    validate_output(X, labels, label_ids, loads)

    out_path = output_dir / f"CWRU_48k_load_{load}_CNN_data.npz"

    np.savez_compressed(
        out_path,
        data=X,
        labels=labels,
        label_ids=label_ids,
        class_names=np.asarray(CLASS_NAMES),
        load_hp=loads,
        window_start=starts,
        source_file=sources,
        window_size=np.asarray(WINDOW_SIZE, dtype=np.int64),
        step_size=np.asarray(STEP_SIZE, dtype=np.int64),
        samples_per_class=np.asarray(TARGET_WINDOWS_PER_CLASS, dtype=np.int64),
        sampling_rate_hz=np.asarray(48000, dtype=np.int64),
        outer_race_position=np.asarray("@6:00"),
    )

    print(f"\nSaved: {out_path}")
    print(f"data.shape   = {X.shape}")
    print(f"labels.shape = {labels.shape}")
    print(f"classes      = {len(CLASS_NAMES)}")
    print(f"per class    = {TARGET_WINDOWS_PER_CLASS}")

    return out_path


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Build unified CWRU 48k Drive-End NPZ files for loads 0-3."
    )
    parser.add_argument(
        "--fault-dir",
        type=Path,
        default=base / "48k Drive End Bearking Fault Data",
        help="Root directory containing the 52 fault MAT files.",
    )
    parser.add_argument(
        "--normal-dir",
        type=Path,
        default=base / "Normal Baseline Data",
        help="Directory containing Normal_0.mat ... Normal_3.mat.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base / "processed",
        help="Output directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    fault_root = args.fault_dir.resolve()
    normal_root = args.normal_dir.resolve()
    output_dir = args.output_dir.resolve()

    print("CWRU all-load dataset builder")
    print("-" * 72)
    print(f"Fault root : {fault_root}")
    print(f"Normal root: {normal_root}")
    print(f"Output     : {output_dir}")
    print(f"Window     : {WINDOW_SIZE}")
    print(f"Stride     : {STEP_SIZE}")
    print(f"Per class  : {TARGET_WINDOWS_PER_CLASS}")
    print(f"Classes    : {len(CLASS_NAMES)}")
    print(f"Per load   : {len(CLASS_NAMES) * TARGET_WINDOWS_PER_CLASS}")

    if not fault_root.exists():
        print(f"\nERROR: Fault folder does not exist:\n  {fault_root}", file=sys.stderr)
        return 1

    if not normal_root.exists():
        print(f"\nERROR: Normal folder does not exist:\n  {normal_root}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    report_rows: list[dict] = []
    manifest_rows: list[dict] = []
    outputs = []

    try:
        for load in range(4):
            outputs.append(
                build_one_load(
                    load=load,
                    fault_root=fault_root,
                    normal_root=normal_root,
                    output_dir=output_dir,
                    report_rows=report_rows,
                    manifest_rows=manifest_rows,
                )
            )

        report_path = output_dir / "dataset_report.csv"
        manifest_path = output_dir / "sample_manifest.csv"
        write_csv(report_path, report_rows)
        write_csv(manifest_path, manifest_rows)

    except Exception as exc:
        print("\n" + "!" * 72, file=sys.stderr)
        print("BUILD FAILED", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        print("!" * 72, file=sys.stderr)
        return 1

    print()
    print("=" * 72)
    print("ALL LOADS BUILT SUCCESSFULLY")
    print("=" * 72)

    for p in outputs:
        print(f"  {p.name}")

    print(f"  {report_path.name}")
    print(f"  {manifest_path.name}")

    print()
    print("Each NPZ should contain:")
    print("  data.shape   = (4600, 32, 32)")
    print("  labels.shape = (4600,)")
    print("  460 samples x 10 classes")
    print()
    print("Next step: use these four files for cross-load generalization.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
