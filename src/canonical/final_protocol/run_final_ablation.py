from __future__ import annotations

"""
run_final_ablation.py
=====================

FINAL CLEAN PROTOCOL for CWRU cross-load generalization.

Main fixes compared with the exploratory experiments
----------------------------------------------------
1. NO random overlapping-window train/validation split.
2. Validation is blocked within each source recording using window_start.
3. A temporal gap is kept between train and validation regions.
4. The script explicitly audits raw-sample overlap between train and validation.
5. All methods share the SAME:
       - LOLO protocol
       - blocked split policy
       - seeds
       - optimizer
       - learning rate
       - batch size
       - callbacks
       - max epochs
       - GPU / TensorFlow environment
6. Parameter count is recorded for each model.
7. All final results are written into a separate final_protocol output tree.

Methods
-------
A. raw_only
B. fft_only
C. raw_fft
D. fft_only_dc
E. raw_fft_dc

IMPORTANT
---------
The full experiment is:
    5 methods × 5 seeds × 4 held-out loads = 100 trainings.

You can first run a smoke test by setting:
    SMOKE_TEST = True

Or run only selected methods by editing:
    METHODS_TO_RUN = [...]

Expected project structure
--------------------------
CWRU_Load_Generalization_Project/
├── processed/
│   ├── CWRU_48k_load_0_CNN_data.npz
│   ├── CWRU_48k_load_1_CNN_data.npz
│   ├── CWRU_48k_load_2_CNN_data.npz
│   └── CWRU_48k_load_3_CNN_data.npz
│
└── final_protocol/
    └── run_final_ablation.py

The script also works if placed directly in the project root.

Required NPZ metadata
---------------------
Each NPZ should contain:
    data
    label_ids or labels
    source_file
    window_start

The previously generated processed datasets already include these fields.

Outputs
-------
final_protocol/outputs/
├── split_audit/
│   ├── split_assignment.csv
│   └── split_audit_summary.csv
├── raw_only/
├── fft_only/
├── raw_fft/
├── fft_only_dc/
├── raw_fft_dc/
├── final_ablation_all_runs.csv
├── final_ablation_aggregate.csv
├── final_ablation_parameter_counts.csv
├── final_ablation_classwise_all_runs.csv
├── final_ablation_classwise_aggregate.csv
└── final_protocol_config.json
"""

from pathlib import Path
import json
import random
import time
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers


# =============================================================================
# CONFIGURATION
# =============================================================================

SEEDS = [1, 7, 21, 42, 123]
ALL_LOADS = [0, 1, 2, 3]

METHODS_TO_RUN = [
    "raw_only",
    "fft_only",
    "raw_fft",
    "fft_only_dc",
    "raw_fft_dc",
]

# -------------------------------------------------------------------------
# Blocked validation policy
# -------------------------------------------------------------------------
# Within EACH source recording:
#
#     early region              middle gap              late region
#     0% ---------------- 70%   70% -------- 80%       80% -------- 100%
#            TRAIN                     GAP                    VALIDATION
#
# We additionally verify that no raw sample index is shared by train and val.
#
TRAIN_REGION_END = 0.70
VAL_REGION_START = 0.80

WINDOW_SIZE = 1024

# -------------------------------------------------------------------------
# Training
# -------------------------------------------------------------------------
VAL_MONITOR = "val_loss"

EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 1e-3

EARLY_STOPPING_PATIENCE = 8
LR_PATIENCE = 3

# Reproducibility.
# Deterministic ops can be somewhat slower, but this is preferable for the
# final protocol.
ENABLE_DETERMINISM = True

# -------------------------------------------------------------------------
# Smoke test
# -------------------------------------------------------------------------
# True:
#   method = raw_only
#   seed = 42
#   held-out Load = 0
#   epochs = 3
#
# Use this once to confirm the script/environment works.
SMOKE_TEST = False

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


# =============================================================================
# PROJECT PATH
# =============================================================================

def find_project_root() -> Path:
    """
    Supports either:
        project_root/run_final_ablation.py
    or:
        project_root/final_protocol/run_final_ablation.py
    """
    here = Path(__file__).resolve().parent

    if (here / "processed").exists():
        return here

    if (here.parent / "processed").exists():
        return here.parent

    raise FileNotFoundError(
        "Could not find the project root containing 'processed/'.\n"
        f"Script location: {here}"
    )


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def configure_reproducibility() -> None:
    if ENABLE_DETERMINISM:
        try:
            tf.config.experimental.enable_op_determinism()
            print("TensorFlow deterministic ops: ENABLED")
        except Exception as exc:
            print(
                "WARNING: could not enable deterministic ops:",
                exc,
            )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# =============================================================================
# DATA LOADING
# =============================================================================

def decode_string_array(values):
    decoded = []

    for value in values:
        if isinstance(value, bytes):
            decoded.append(
                value.decode(
                    "utf-8",
                    errors="replace",
                )
            )
        else:
            decoded.append(
                str(value)
            )

    return np.asarray(
        decoded,
        dtype=object,
    )


def load_npz(npz_path: Path):
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {npz_path}"
        )

    data = np.load(
        npz_path,
        allow_pickle=False,
    )

    required = [
        "data",
        "source_file",
        "window_start",
    ]

    for key in required:
        if key not in data:
            raise KeyError(
                f"{npz_path.name}: missing required metadata '{key}'. "
                "The final clean protocol requires source_file and window_start."
            )

    X = np.asarray(
        data["data"],
        dtype=np.float32,
    )

    if "label_ids" in data:
        y = np.asarray(
            data["label_ids"],
            dtype=np.int64,
        )

    elif "labels" in data:
        labels = np.asarray(
            data["labels"]
        )

        if np.issubdtype(
            labels.dtype,
            np.number,
        ):
            y = labels.astype(
                np.int64
            )

        else:
            mapping = {
                name: i
                for i, name
                in enumerate(CLASS_NAMES)
            }

            y = np.asarray(
                [
                    mapping[str(v)]
                    for v in labels
                ],
                dtype=np.int64,
            )

    else:
        raise KeyError(
            f"{npz_path.name}: missing label_ids and labels."
        )

    source_file = decode_string_array(
        data["source_file"]
    )

    window_start = np.asarray(
        data["window_start"],
        dtype=np.int64,
    )

    n = len(y)

    if (
        len(X) != n
        or len(source_file) != n
        or len(window_start) != n
    ):
        raise ValueError(
            f"{npz_path.name}: metadata lengths do not match."
        )

    return {
        "X": X,
        "y": y,
        "source_file": source_file,
        "window_start": window_start,
    }


def load_all_datasets(processed_dir: Path):
    datasets = {}

    for load in ALL_LOADS:
        path = (
            processed_dir
            / f"CWRU_48k_load_{load}_CNN_data.npz"
        )

        ds = load_npz(
            path
        )

        datasets[load] = ds

        print(
            f"Load {load}: "
            f"X={ds['X'].shape}, "
            f"y={ds['y'].shape}, "
            f"sources={len(np.unique(ds['source_file']))}"
        )

    return datasets


# =============================================================================
# BLOCKED SPLIT
# =============================================================================

def build_blocked_assignment_for_source(
    starts: np.ndarray,
):
    """
    Assign one source recording into TRAIN / GAP / VAL using the source's
    observed start-position range.

    The split is based on window_start, not shuffled window indices.
    """
    starts = np.asarray(
        starts,
        dtype=np.int64,
    )

    min_start = int(
        starts.min()
    )

    max_start = int(
        starts.max()
    )

    span = (
        max_start
        - min_start
    )

    if span <= 0:
        raise ValueError(
            "A source recording has no usable window_start span."
        )

    train_cut = (
        min_start
        + TRAIN_REGION_END
        * span
    )

    val_cut = (
        min_start
        + VAL_REGION_START
        * span
    )

    assignment = np.full(
        len(starts),
        "gap",
        dtype=object,
    )

    assignment[
        starts <= train_cut
    ] = "train"

    assignment[
        starts >= val_cut
    ] = "val"

    return assignment


def intervals_overlap(
    start_a: int,
    start_b: int,
    window_size: int,
) -> bool:
    """
    Windows are [start, start + WINDOW_SIZE - 1].
    """
    end_a = (
        start_a
        + window_size
        - 1
    )

    end_b = (
        start_b
        + window_size
        - 1
    )

    return not (
        end_a < start_b
        or end_b < start_a
    )


def audit_source_no_overlap(
    train_starts: np.ndarray,
    val_starts: np.ndarray,
):
    if (
        len(train_starts) == 0
        or len(val_starts) == 0
    ):
        return {
            "overlap_found": True,
            "min_raw_gap_samples": np.nan,
            "last_train_start": np.nan,
            "first_val_start": np.nan,
        }

    last_train_start = int(
        np.max(train_starts)
    )

    first_val_start = int(
        np.min(val_starts)
    )

    # Raw-sample separation:
    # first validation raw sample minus the sample AFTER the last train window.
    min_raw_gap_samples = (
        first_val_start
        - (
            last_train_start
            + WINDOW_SIZE
        )
    )

    overlap_found = intervals_overlap(
        last_train_start,
        first_val_start,
        WINDOW_SIZE,
    )

    return {
        "overlap_found": bool(
            overlap_found
        ),
        "min_raw_gap_samples": int(
            min_raw_gap_samples
        ),
        "last_train_start": int(
            last_train_start
        ),
        "first_val_start": int(
            first_val_start
        ),
    }


def build_split_for_training_loads(
    datasets,
    train_loads,
    audit_rows,
    assignment_rows,
):
    """
    Return absolute indices within the concatenated source dataset.

    We split independently inside EACH source_file.
    """
    X_parts = []
    y_parts = []
    source_parts = []
    start_parts = []
    load_parts = []

    for load in train_loads:
        ds = datasets[load]

        X_parts.append(
            ds["X"]
        )

        y_parts.append(
            ds["y"]
        )

        source_parts.append(
            ds["source_file"]
        )

        start_parts.append(
            ds["window_start"]
        )

        load_parts.append(
            np.full(
                len(ds["y"]),
                load,
                dtype=np.int64,
            )
        )

    X = np.concatenate(
        X_parts,
        axis=0,
    )

    y = np.concatenate(
        y_parts,
        axis=0,
    )

    source_file = np.concatenate(
        source_parts,
        axis=0,
    )

    window_start = np.concatenate(
        start_parts,
        axis=0,
    )

    load_id = np.concatenate(
        load_parts,
        axis=0,
    )

    assignment = np.full(
        len(y),
        "unassigned",
        dtype=object,
    )

    # Important:
    # The same filename could theoretically occur in multiple load folders,
    # so group by BOTH load and source_file.
    group_keys = sorted(
        set(
            zip(
                load_id.tolist(),
                source_file.tolist(),
            )
        )
    )

    for load, source in group_keys:
        group_idx = np.where(
            (load_id == load)
            & (
                source_file
                == source
            )
        )[0]

        group_starts = window_start[
            group_idx
        ]

        group_assign = (
            build_blocked_assignment_for_source(
                group_starts
            )
        )

        assignment[
            group_idx
        ] = group_assign

        train_starts = group_starts[
            group_assign == "train"
        ]

        val_starts = group_starts[
            group_assign == "val"
        ]

        audit = audit_source_no_overlap(
            train_starts,
            val_starts,
        )

        audit_rows.append({
            "load": int(load),
            "source_file": source,
            "n_total_windows": int(
                len(group_idx)
            ),
            "n_train_windows": int(
                np.sum(
                    group_assign == "train"
                )
            ),
            "n_gap_windows": int(
                np.sum(
                    group_assign == "gap"
                )
            ),
            "n_val_windows": int(
                np.sum(
                    group_assign == "val"
                )
            ),
            "last_train_start":
                audit[
                    "last_train_start"
                ],
            "first_val_start":
                audit[
                    "first_val_start"
                ],
            "min_raw_gap_samples":
                audit[
                    "min_raw_gap_samples"
                ],
            "train_val_raw_overlap":
                audit[
                    "overlap_found"
                ],
        })

        for local_pos, absolute_idx in enumerate(
            group_idx
        ):
            assignment_rows.append({
                "load": int(load),
                "source_file": source,
                "window_start": int(
                    group_starts[
                        local_pos
                    ]
                ),
                "label_id": int(
                    y[
                        absolute_idx
                    ]
                ),
                "class_name":
                    CLASS_NAMES[
                        int(
                            y[
                                absolute_idx
                            ]
                        )
                    ],
                "assignment":
                    group_assign[
                        local_pos
                    ],
            })

    if np.any(
        assignment == "unassigned"
    ):
        raise RuntimeError(
            "Some windows were not assigned."
        )

    train_idx = np.where(
        assignment == "train"
    )[0]

    val_idx = np.where(
        assignment == "val"
    )[0]

    if (
        len(train_idx) == 0
        or len(val_idx) == 0
    ):
        raise RuntimeError(
            "Blocked split produced an empty train or validation set."
        )

    return {
        "X": X,
        "y": y,
        "source_file": source_file,
        "window_start": window_start,
        "load_id": load_id,
        "assignment": assignment,
        "train_idx": train_idx,
        "val_idx": val_idx,
    }


def verify_global_split(split_data):
    """
    Extra safety audit:
    within each (load, source_file), verify no train window overlaps any val
    window. Since split regions are ordered, checking the boundary pair is
    sufficient, but here we retain an explicit check for clarity.
    """
    problems = []

    for load in np.unique(
        split_data["load_id"]
    ):
        load_mask = (
            split_data["load_id"]
            == load
        )

        sources = np.unique(
            split_data[
                "source_file"
            ][
                load_mask
            ]
        )

        for source in sources:
            mask = (
                load_mask
                & (
                    split_data[
                        "source_file"
                    ]
                    == source
                )
            )

            starts = split_data[
                "window_start"
            ][
                mask
            ]

            assign = split_data[
                "assignment"
            ][
                mask
            ]

            train_starts = starts[
                assign == "train"
            ]

            val_starts = starts[
                assign == "val"
            ]

            if (
                len(train_starts) == 0
                or len(val_starts) == 0
            ):
                problems.append(
                    (
                        int(load),
                        source,
                        "empty train or val",
                    )
                )
                continue

            if intervals_overlap(
                int(
                    np.max(
                        train_starts
                    )
                ),
                int(
                    np.min(
                        val_starts
                    )
                ),
                WINDOW_SIZE,
            ):
                problems.append(
                    (
                        int(load),
                        source,
                        "raw overlap detected",
                    )
                )

    if problems:
        raise RuntimeError(
            "BLOCKED SPLIT AUDIT FAILED:\n"
            + "\n".join(
                str(x)
                for x in problems
            )
        )


# =============================================================================
# PREPROCESSING
# =============================================================================

def flatten_raw(X):
    return X.reshape(
        X.shape[0],
        -1,
    ).astype(
        np.float32
    )


def preprocess_raw(X):
    raw = flatten_raw(
        X
    )

    mean = raw.mean(
        axis=1,
        keepdims=True,
    )

    std = raw.std(
        axis=1,
        keepdims=True,
    )

    std[
        std < 1e-8
    ] = 1.0

    raw = (
        raw - mean
    ) / std

    return np.expand_dims(
        raw,
        axis=-1,
    ).astype(
        np.float32
    )


def preprocess_fft(
    X,
    remove_dc: bool,
):
    raw = flatten_raw(
        X
    )

    if remove_dc:
        raw = (
            raw
            - raw.mean(
                axis=1,
                keepdims=True,
            )
        )

    spectrum = np.abs(
        np.fft.rfft(
            raw,
            axis=1,
        )
    ).astype(
        np.float32
    )

    spectrum = np.log1p(
        spectrum
    )

    mean = spectrum.mean(
        axis=1,
        keepdims=True,
    )

    std = spectrum.std(
        axis=1,
        keepdims=True,
    )

    std[
        std < 1e-8
    ] = 1.0

    spectrum = (
        spectrum - mean
    ) / std

    return np.expand_dims(
        spectrum,
        axis=-1,
    ).astype(
        np.float32
    )


# =============================================================================
# MODELS
# =============================================================================

def raw_backbone(
    raw_input,
):
    x = layers.Conv1D(
        32,
        7,
        activation="relu",
        padding="same",
    )(raw_input)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        64,
        5,
        activation="relu",
        padding="same",
    )(x)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        128,
        3,
        activation="relu",
        padding="same",
    )(x)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        128,
        3,
        activation="relu",
        padding="same",
    )(x)

    x = layers.GlobalAveragePooling1D()(
        x
    )

    return x


def fft_backbone(
    fft_input,
):
    x = layers.Conv1D(
        32,
        7,
        activation="relu",
        padding="same",
    )(fft_input)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        64,
        5,
        activation="relu",
        padding="same",
    )(x)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        128,
        3,
        activation="relu",
        padding="same",
    )(x)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.GlobalAveragePooling1D()(
        x
    )

    return x


def build_raw_only_model():
    raw_input = layers.Input(
        shape=(1024, 1),
        name="raw_input",
    )

    x = raw_backbone(
        raw_input
    )

    x = layers.Dense(
        128,
        activation="relu",
    )(x)

    x = layers.Dropout(
        0.40
    )(x)

    output = layers.Dense(
        len(CLASS_NAMES),
        activation="softmax",
    )(x)

    model = models.Model(
        inputs=raw_input,
        outputs=output,
        name="RawOnly_Final",
    )

    return compile_model(
        model
    )


def build_fft_only_model(
    remove_dc: bool,
):
    fft_input = layers.Input(
        shape=(513, 1),
        name="fft_input",
    )

    x = fft_backbone(
        fft_input
    )

    # Retain the same fourth convolution used in the earlier FFT-only model.
    x_seq_input = None

    # The earlier FFT-only architecture had:
    # Conv32 -> pool -> Conv64 -> pool -> Conv128 -> pool -> Conv128 -> GAP.
    # fft_backbone above already applied GAP, so for exact architecture
    # preservation we construct this model explicitly below instead.
    del x
    del x_seq_input

    x = layers.Conv1D(
        32,
        7,
        activation="relu",
        padding="same",
    )(fft_input)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        64,
        5,
        activation="relu",
        padding="same",
    )(x)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        128,
        3,
        activation="relu",
        padding="same",
    )(x)

    x = layers.MaxPooling1D(
        2
    )(x)

    x = layers.Conv1D(
        128,
        3,
        activation="relu",
        padding="same",
    )(x)

    x = layers.GlobalAveragePooling1D()(
        x
    )

    x = layers.Dense(
        128,
        activation="relu",
    )(x)

    x = layers.Dropout(
        0.40
    )(x)

    output = layers.Dense(
        len(CLASS_NAMES),
        activation="softmax",
    )(x)

    name = (
        "FFTOnlyDC_Final"
        if remove_dc
        else "FFTOnly_Final"
    )

    model = models.Model(
        inputs=fft_input,
        outputs=output,
        name=name,
    )

    return compile_model(
        model
    )


def build_raw_fft_model(
    remove_dc: bool,
):
    raw_input = layers.Input(
        shape=(1024, 1),
        name="raw_input",
    )

    fft_input = layers.Input(
        shape=(513, 1),
        name="fft_input",
    )

    raw_features = raw_backbone(
        raw_input
    )

    fft_features = fft_backbone(
        fft_input
    )

    x = layers.Concatenate(
        name="fusion_concat"
    )(
        [
            raw_features,
            fft_features,
        ]
    )

    x = layers.Dense(
        256,
        activation="relu",
        name="fusion_dense256",
    )(x)

    x = layers.Dropout(
        0.40
    )(x)

    x = layers.Dense(
        128,
        activation="relu",
        name="fusion_dense128",
    )(x)

    x = layers.Dropout(
        0.30
    )(x)

    output = layers.Dense(
        len(CLASS_NAMES),
        activation="softmax",
        name="classifier",
    )(x)

    name = (
        "RawFFTDC_Final"
        if remove_dc
        else "RawFFT_Final"
    )

    model = models.Model(
        inputs={
            "raw_input": raw_input,
            "fft_input": fft_input,
        },
        outputs=output,
        name=name,
    )

    return compile_model(
        model
    )


def compile_model(
    model,
):
    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_model_for_method(
    method: str,
):
    if method == "raw_only":
        return build_raw_only_model()

    if method == "fft_only":
        return build_fft_only_model(
            remove_dc=False
        )

    if method == "raw_fft":
        return build_raw_fft_model(
            remove_dc=False
        )

    if method == "fft_only_dc":
        return build_fft_only_model(
            remove_dc=True
        )

    if method == "raw_fft_dc":
        return build_raw_fft_model(
            remove_dc=True
        )

    raise ValueError(
        f"Unknown method: {method}"
    )


# =============================================================================
# INPUT PREPARATION
# =============================================================================

def prepare_inputs(
    method,
    X,
):
    if method == "raw_only":
        return preprocess_raw(
            X
        )

    if method == "fft_only":
        return preprocess_fft(
            X,
            remove_dc=False,
        )

    if method == "fft_only_dc":
        return preprocess_fft(
            X,
            remove_dc=True,
        )

    if method == "raw_fft":
        return {
            "raw_input":
                preprocess_raw(X),
            "fft_input":
                preprocess_fft(
                    X,
                    remove_dc=False,
                ),
        }

    if method == "raw_fft_dc":
        return {
            "raw_input":
                preprocess_raw(X),
            "fft_input":
                preprocess_fft(
                    X,
                    remove_dc=True,
                ),
        }

    raise ValueError(
        f"Unknown method: {method}"
    )


def slice_inputs(
    inputs,
    indices,
):
    if isinstance(
        inputs,
        dict,
    ):
        return {
            key: value[
                indices
            ]
            for key, value
            in inputs.items()
        }

    return inputs[
        indices
    ]


# =============================================================================
# CALLBACKS
# =============================================================================

def make_callbacks(
    model_path: Path,
):
    return [
        callbacks.EarlyStopping(
            monitor=VAL_MONITOR,
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=0,
        ),

        callbacks.ReduceLROnPlateau(
            monitor=VAL_MONITOR,
            factor=0.5,
            patience=LR_PATIENCE,
            min_lr=1e-6,
            verbose=0,
        ),

        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor=VAL_MONITOR,
            save_best_only=True,
            verbose=0,
        ),
    ]


# =============================================================================
# OUTPUT HELPERS
# =============================================================================

def save_confusion_matrix(
    cm,
    title,
    path,
):
    fig = plt.figure(
        figsize=(10, 8)
    )

    ax = fig.add_subplot(
        111
    )

    im = ax.imshow(
        cm,
        interpolation="nearest",
    )

    fig.colorbar(
        im,
        ax=ax,
    )

    ax.set(
        xticks=np.arange(
            len(CLASS_NAMES)
        ),
        yticks=np.arange(
            len(CLASS_NAMES)
        ),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="True class",
        title=title,
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
    )

    threshold = (
        cm.max() / 2.0
        if cm.size
        else 0
    )

    for i in range(
        cm.shape[0]
    ):
        for j in range(
            cm.shape[1]
        ):
            ax.text(
                j,
                i,
                str(
                    cm[i, j]
                ),
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if cm[i, j]
                    > threshold
                    else "black"
                ),
            )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=160,
    )

    plt.close(
        fig
    )


# =============================================================================
# SINGLE RUN
# =============================================================================

def run_one(
    method,
    seed,
    held_out_load,
    datasets,
    output_root,
    parameter_rows,
    audit_rows,
    assignment_rows,
    epochs_for_this_run,
):
    tf.keras.backend.clear_session()

    set_seed(
        seed
    )

    train_loads = [
        load
        for load in ALL_LOADS
        if load != held_out_load
    ]

    split_data = (
        build_split_for_training_loads(
            datasets,
            train_loads,
            audit_rows,
            assignment_rows,
        )
    )

    verify_global_split(
        split_data
    )

    X_source = split_data[
        "X"
    ]

    y_source = split_data[
        "y"
    ]

    train_idx = split_data[
        "train_idx"
    ]

    val_idx = split_data[
        "val_idx"
    ]

    test_ds = datasets[
        held_out_load
    ]

    X_test = test_ds[
        "X"
    ]

    y_test = test_ds[
        "y"
    ]

    all_source_inputs = prepare_inputs(
        method,
        X_source,
    )

    train_inputs = slice_inputs(
        all_source_inputs,
        train_idx,
    )

    val_inputs = slice_inputs(
        all_source_inputs,
        val_idx,
    )

    test_inputs = prepare_inputs(
        method,
        X_test,
    )

    y_train = y_source[
        train_idx
    ]

    y_val = y_source[
        val_idx
    ]

    model = build_model_for_method(
        method
    )

    param_count = int(
        model.count_params()
    )

    parameter_rows.append({
        "method": method,
        "parameter_count":
            param_count,
    })

    run_dir = (
        output_root
        / method
        / f"seed_{seed}"
        / f"test_load_{held_out_load}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        run_dir
        / "best_model.keras"
    )

    print()
    print(
        f"[{method}] "
        f"Seed {seed} | "
        f"Train {train_loads} -> "
        f"Test {held_out_load}"
    )

    print(
        f"  Train windows: {len(train_idx)} | "
        f"Val windows: {len(val_idx)} | "
        f"Test windows: {len(y_test)} | "
        f"Params: {param_count:,}"
    )

    start_time = time.time()

    history = model.fit(
        train_inputs,
        y_train,
        validation_data=(
            val_inputs,
            y_val,
        ),
        epochs=epochs_for_this_run,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=make_callbacks(
            model_path
        ),
        verbose=0,
    )

    training_seconds = (
        time.time()
        - start_time
    )

    pd.DataFrame(
        history.history
    ).to_csv(
        run_dir
        / "training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_model = (
        tf.keras.models.load_model(
            model_path
        )
    )

    probabilities = (
        best_model.predict(
            test_inputs,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
    )

    y_pred = np.argmax(
        probabilities,
        axis=1,
    )

    accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    macro_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(
            len(CLASS_NAMES)
        ),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        report
    ).transpose().to_csv(
        run_dir
        / "classification_report.csv",
        encoding="utf-8-sig",
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(
            len(CLASS_NAMES)
        ),
    )

    save_confusion_matrix(
        cm,
        (
            f"{method} | Seed {seed} | "
            f"Test Load {held_out_load}"
        ),
        run_dir
        / "confusion_matrix.png",
    )

    result = {
        "method": method,
        "seed": seed,
        "train_loads":
            "+".join(
                map(
                    str,
                    train_loads,
                )
            ),
        "test_load":
            held_out_load,
        "parameter_count":
            param_count,
        "n_train":
            int(
                len(train_idx)
            ),
        "n_val":
            int(
                len(val_idx)
            ),
        "n_test":
            int(
                len(y_test)
            ),
        "accuracy":
            float(accuracy),
        "macro_f1":
            float(macro_f1),
        "weighted_f1":
            float(weighted_f1),
        "macro_precision":
            float(
                macro_precision
            ),
        "macro_recall":
            float(
                macro_recall
            ),
        "epochs_ran":
            int(
                len(
                    history.history[
                        "loss"
                    ]
                )
            ),
        "best_val_loss":
            float(
                np.min(
                    history.history[
                        "val_loss"
                    ]
                )
            ),
        "training_seconds":
            float(
                training_seconds
            ),
    }

    with (
        run_dir
        / "metrics.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    class_rows = []

    for class_name in CLASS_NAMES:
        class_rows.append({
            "method":
                method,
            "seed":
                seed,
            "test_load":
                held_out_load,
            "class_name":
                class_name,
            "precision":
                float(
                    report[
                        class_name
                    ][
                        "precision"
                    ]
                ),
            "recall":
                float(
                    report[
                        class_name
                    ][
                        "recall"
                    ]
                ),
            "f1_score":
                float(
                    report[
                        class_name
                    ][
                        "f1-score"
                    ]
                ),
            "support":
                int(
                    round(
                        report[
                            class_name
                        ][
                            "support"
                        ]
                    )
                ),
        })

    print(
        f"  Accuracy={accuracy:.4f} | "
        f"Macro-F1={macro_f1:.4f} | "
        f"Epochs={result['epochs_ran']} | "
        f"Time={training_seconds:.1f}s"
    )

    del best_model
    del model

    tf.keras.backend.clear_session()

    return (
        result,
        class_rows,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    project_root = (
        find_project_root()
    )

    processed_dir = (
        project_root
        / "processed"
    )

    # Put all final results under final_protocol/outputs.
    protocol_root = (
        project_root
        / "final_protocol"
    )

    output_root = (
        protocol_root
        / "outputs"
    )

    split_audit_dir = (
        output_root
        / "split_audit"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_audit_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_reproducibility()

    print("=" * 100)
    print("CWRU FINAL CLEAN ABLATION PROTOCOL")
    print("=" * 100)

    print(
        "Project root:",
        project_root,
    )

    print(
        "TensorFlow:",
        tf.__version__,
    )

    print(
        "Python:",
        platform.python_version(),
    )

    print(
        "GPU devices:",
        tf.config.list_physical_devices(
            "GPU"
        ),
    )

    print(
        "Methods:",
        METHODS_TO_RUN,
    )

    print(
        "Seeds:",
        SEEDS,
    )

    print(
        "Blocked split:",
        (
            f"Train <= {TRAIN_REGION_END:.0%}, "
            f"Gap {TRAIN_REGION_END:.0%}–"
            f"{VAL_REGION_START:.0%}, "
            f"Val >= {VAL_REGION_START:.0%}"
        ),
    )

    print(
        "Window size:",
        WINDOW_SIZE,
    )

    print(
        "Deterministic ops:",
        ENABLE_DETERMINISM,
    )

    datasets = load_all_datasets(
        processed_dir
    )

    if SMOKE_TEST:
        methods = [
            "raw_only"
        ]

        seeds = [
            42
        ]

        held_out_loads = [
            0
        ]

        epochs_for_run = 3

        print()
        print(
            "*** SMOKE TEST MODE ENABLED ***"
        )

    else:
        methods = (
            METHODS_TO_RUN
        )

        seeds = (
            SEEDS
        )

        held_out_loads = (
            ALL_LOADS
        )

        epochs_for_run = (
            EPOCHS
        )

    all_results = []
    all_class_rows = []

    parameter_rows = []

    # Audit is split-dependent, not method-dependent.
    # We still collect it during runs and de-duplicate at the end.
    audit_rows = []
    assignment_rows = []

    total_runs = (
        len(methods)
        * len(seeds)
        * len(held_out_loads)
    )

    completed = 0

    for method in methods:
        for seed in seeds:
            for held_out_load in held_out_loads:
                result, class_rows = run_one(
                    method=method,
                    seed=seed,
                    held_out_load=
                        held_out_load,
                    datasets=datasets,
                    output_root=
                        output_root,
                    parameter_rows=
                        parameter_rows,
                    audit_rows=
                        audit_rows,
                    assignment_rows=
                        assignment_rows,
                    epochs_for_this_run=
                        epochs_for_run,
                )

                all_results.append(
                    result
                )

                all_class_rows.extend(
                    class_rows
                )

                completed += 1

                print(
                    f"Progress: "
                    f"{completed}/{total_runs}"
                )

    # ---------------------------------------------------------------------
    # Save run-level metrics
    # ---------------------------------------------------------------------
    results_df = pd.DataFrame(
        all_results
    )

    results_df.to_csv(
        output_root
        / "final_ablation_all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------------
    # Aggregate model metrics
    # ---------------------------------------------------------------------
    aggregate_df = (
        results_df
        .groupby(
            [
                "method",
                "test_load",
            ]
        )
        .agg(
            parameter_count=(
                "parameter_count",
                "first",
            ),
            accuracy_mean=(
                "accuracy",
                "mean",
            ),
            accuracy_std=(
                "accuracy",
                "std",
            ),
            macro_f1_mean=(
                "macro_f1",
                "mean",
            ),
            macro_f1_std=(
                "macro_f1",
                "std",
            ),
            macro_precision_mean=(
                "macro_precision",
                "mean",
            ),
            macro_precision_std=(
                "macro_precision",
                "std",
            ),
            macro_recall_mean=(
                "macro_recall",
                "mean",
            ),
            macro_recall_std=(
                "macro_recall",
                "std",
            ),
            training_seconds_mean=(
                "training_seconds",
                "mean",
            ),
        )
        .reset_index()
    )

    aggregate_df.to_csv(
        output_root
        / "final_ablation_aggregate.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------------
    # Parameters
    # ---------------------------------------------------------------------
    parameter_df = (
        pd.DataFrame(
            parameter_rows
        )
        .drop_duplicates(
            subset=[
                "method",
            ]
        )
        .sort_values(
            "method"
        )
    )

    parameter_df.to_csv(
        output_root
        / "final_ablation_parameter_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------------
    # Class-wise
    # ---------------------------------------------------------------------
    class_df = pd.DataFrame(
        all_class_rows
    )

    class_df.to_csv(
        output_root
        / "final_ablation_classwise_all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    class_agg = (
        class_df
        .groupby(
            [
                "method",
                "test_load",
                "class_name",
            ]
        )
        .agg(
            precision_mean=(
                "precision",
                "mean",
            ),
            precision_std=(
                "precision",
                "std",
            ),
            recall_mean=(
                "recall",
                "mean",
            ),
            recall_std=(
                "recall",
                "std",
            ),
            f1_mean=(
                "f1_score",
                "mean",
            ),
            f1_std=(
                "f1_score",
                "std",
            ),
            support_mean=(
                "support",
                "mean",
            ),
        )
        .reset_index()
    )

    class_agg.to_csv(
        output_root
        / "final_ablation_classwise_aggregate.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------------
    # Split audit
    # ---------------------------------------------------------------------
    audit_df = (
        pd.DataFrame(
            audit_rows
        )
        .drop_duplicates()
        .sort_values(
            [
                "load",
                "source_file",
            ]
        )
    )

    audit_df.to_csv(
        split_audit_dir
        / "split_audit_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    assignment_df = (
        pd.DataFrame(
            assignment_rows
        )
        .drop_duplicates()
        .sort_values(
            [
                "load",
                "source_file",
                "window_start",
            ]
        )
    )

    assignment_df.to_csv(
        split_audit_dir
        / "split_assignment.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if audit_df[
        "train_val_raw_overlap"
    ].any():
        raise RuntimeError(
            "FINAL AUDIT FAILED: train/validation raw overlap exists."
        )

    # ---------------------------------------------------------------------
    # Config
    # ---------------------------------------------------------------------
    config = {
        "seeds":
            SEEDS,
        "all_loads":
            ALL_LOADS,
        "methods_to_run":
            METHODS_TO_RUN,
        "train_region_end":
            TRAIN_REGION_END,
        "val_region_start":
            VAL_REGION_START,
        "window_size":
            WINDOW_SIZE,
        "epochs":
            EPOCHS,
        "batch_size":
            BATCH_SIZE,
        "learning_rate":
            LEARNING_RATE,
        "early_stopping_patience":
            EARLY_STOPPING_PATIENCE,
        "lr_patience":
            LR_PATIENCE,
        "enable_determinism":
            ENABLE_DETERMINISM,
        "tensorflow_version":
            tf.__version__,
        "python_version":
            platform.python_version(),
        "gpu_devices":
            [
                str(x)
                for x
                in tf.config.list_physical_devices(
                    "GPU"
                )
            ],
        "class_names":
            CLASS_NAMES,
        "smoke_test":
            SMOKE_TEST,
    }

    with (
        output_root
        / "final_protocol_config.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ---------------------------------------------------------------------
    # Console summary
    # ---------------------------------------------------------------------
    print()
    print("=" * 120)
    print("FINAL ABLATION SUMMARY")
    print("=" * 120)

    summary_cols = [
        "method",
        "test_load",
        "parameter_count",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
    ]

    print(
        aggregate_df[
            summary_cols
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()
    print("=" * 120)
    print("SPLIT AUDIT")
    print("=" * 120)

    print(
        "Any train/validation raw overlap:",
        bool(
            audit_df[
                "train_val_raw_overlap"
            ].any()
        ),
    )

    print(
        "Minimum raw gap across sources:",
        int(
            audit_df[
                "min_raw_gap_samples"
            ].min()
        ),
        "samples",
    )

    print()
    print("=" * 120)
    print("DONE")
    print("=" * 120)

    print(
        f"Final outputs saved to:\n{output_root}"
    )


if __name__ == "__main__":
    main()
