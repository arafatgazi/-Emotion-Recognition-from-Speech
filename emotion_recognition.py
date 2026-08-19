
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SEED = 42
SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
TESS_EMOTIONS = {
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fearful",
    "fearful": "fearful",
    "disgust": "disgust",
    "ps": "surprised",
    "surprise": "surprised",
    "surprised": "surprised",
}
EMODB_EMOTIONS = {
    "N": "neutral",
    "F": "happy",
    "T": "sad",
    "W": "angry",
    "A": "fearful",
    "E": "disgust",
    "L": "boredom",
}


@dataclass(frozen=True)
class Recording:
    path: Path
    emotion: str
    speaker: str
    dataset: str


def parse_ravdess(path: Path) -> Recording | None:
    """Parse a RAVDESS filename without relying on its parent directory."""
    parts = path.stem.split("-")
    if len(parts) != 7 or parts[0] not in {"01", "02", "03"}:
        return None
    emotion = RAVDESS_EMOTIONS.get(parts[2])
    if emotion is None or not all(part.isdigit() for part in parts):
        return None
    return Recording(path, emotion, f"ravdess_actor_{parts[6]}", "ravdess")


def parse_tess(path: Path) -> Recording | None:
    """Parse TESS names such as OAF_back_angry.wav."""
    parts = path.stem.split("_")
    if len(parts) < 3:
        return None
    speaker = parts[0].upper()
    if speaker not in {"OAF", "YAF"}:
        return None
    emotion = TESS_EMOTIONS.get(parts[-1].lower())
    if emotion is None:
        return None
    return Recording(path, emotion, f"tess_{speaker.lower()}", "tess")


def parse_emodb(path: Path) -> Recording | None:
    """Parse Berlin EMO-DB names such as 03a01Fa.wav."""
    match = re.fullmatch(r"(\d{2})[a-z]\d{2}([A-Z])[a-z]?", path.stem)
    if match is None:
        return None
    emotion = EMODB_EMOTIONS.get(match.group(2))
    if emotion is None:
        return None
    return Recording(path, emotion, f"emodb_speaker_{match.group(1)}", "emodb")


def identify_recording(path: Path) -> Recording | None:
    for parser in (parse_ravdess, parse_tess, parse_emodb):
        recording = parser(path)
        if recording is not None:
            return recording
    return None


def discover_recordings(dataset_dir: Path) -> tuple[list[Recording], list[Path]]:
    recordings: list[Recording] = []
    unrecognized: list[Path] = []
    for path in sorted(dataset_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            recording = identify_recording(path)
            if recording is None:
                unrecognized.append(path)
            else:
                recordings.append(recording)
    return recordings, unrecognized


def load_dependencies() -> dict[str, Any]:
    """Import optional ML packages only when training or predicting."""
    try:
        import librosa
        import matplotlib.pyplot as plt
        import numpy as np
        import tensorflow as tf
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            classification_report,
            confusion_matrix,
        )
        from sklearn.model_selection import GroupShuffleSplit, train_test_split
        from sklearn.utils.class_weight import compute_class_weight
    except ImportError as error:
        raise SystemExit(
            "A required package is missing. Create the supported environment and "
            "run `python -m pip install -r requirements.txt`."
        ) from error
    return locals()


def seed_everything(np: Any, tf: Any) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def extract_mfcc(
    path: Path,
    librosa: Any,
    np: Any,
    sample_rate: int,
    seconds: float,
    n_mfcc: int,
) -> Any:
    """Load audio, make its length fixed, and return frames x MFCCs."""
    target_length = int(sample_rate * seconds)
    signal, _ = librosa.load(path, sr=sample_rate, mono=True)
    signal, _ = librosa.effects.trim(signal, top_db=30)
    signal = librosa.util.fix_length(signal, size=target_length)
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
    ).T
    return mfcc.astype(np.float32)


def make_feature_cache(
    recordings: list[Recording],
    cache_dir: Path,
    librosa: Any,
    np: Any,
    sample_rate: int,
    seconds: float,
    n_mfcc: int,
) -> tuple[Any, Any, Any, list[Recording]]:
    """Extract MFCC arrays, caching one file per source recording."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    features, labels, groups, valid = [], [], [], []
    failures: list[tuple[Path, str]] = []

    for index, recording in enumerate(recordings, start=1):
        cache_key = (
            f"{recording.dataset}_{recording.path.stem}_"
            f"sr{sample_rate}_s{seconds:g}_m{n_mfcc}.npy"
        )
        cache_path = cache_dir / cache_key
        try:
            if cache_path.exists():
                mfcc = np.load(cache_path)
            else:
                mfcc = extract_mfcc(
                    recording.path, librosa, np, sample_rate, seconds, n_mfcc
                )
                np.save(cache_path, mfcc)
            features.append(mfcc)
            labels.append(recording.emotion)
            groups.append(recording.speaker)
            valid.append(recording)
        except Exception as error:  # continue past a corrupt audio file
            failures.append((recording.path, str(error)))
        if index % 250 == 0 or index == len(recordings):
            print(f"MFCC extraction: {index}/{len(recordings)} files")

    if failures:
        print(f"Warning: skipped {len(failures)} unreadable audio file(s).")
        for path, message in failures[:5]:
            print(f"  {path}: {message}")
    if not features:
        raise SystemExit("No usable audio files remained after feature extraction.")
    return np.stack(features), np.asarray(labels), np.asarray(groups), valid


def split_grouped(
    labels: Any,
    groups: Any,
    np: Any,
    GroupShuffleSplit: Any,
    test_size: float,
    seed: int,
) -> tuple[Any, Any]:
    """Choose a group-exclusive split with low class-distribution drift."""
    classes = sorted(set(labels.tolist()))
    overall = Counter(labels.tolist())
    best: tuple[float, Any, Any] | None = None
    splitter = GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=seed)
    dummy = np.zeros(len(labels))

    for train_idx, test_idx in splitter.split(dummy, labels, groups):
        train_counts = Counter(labels[train_idx].tolist())
        test_counts = Counter(labels[test_idx].tolist())
        missing = sum(
            1 for name in classes if train_counts[name] == 0 or test_counts[name] == 0
        )
        drift = sum(
            abs(test_counts[name] / len(test_idx) - overall[name] / len(labels))
            for name in classes
        )
        score = missing * 100.0 + drift
        if best is None or score < best[0]:
            best = (score, train_idx, test_idx)

    if best is None or best[0] >= 100:
        raise SystemExit(
            "Could not create a speaker-independent split containing every emotion. "
            "Add more speakers per class or remove classes with insufficient coverage."
        )
    return best[1], best[2]


def prepare_splits(
    features: Any,
    labels: Any,
    groups: Any,
    np: Any,
    GroupShuffleSplit: Any,
    train_test_split: Any,
    test_size: float,
    validation_size: float,
) -> tuple[Any, ...]:
    train_val_idx, test_idx = split_grouped(
        labels, groups, np, GroupShuffleSplit, test_size, SEED
    )
    relative_validation = validation_size / (1.0 - test_size)
    remaining_groups = set(groups[train_val_idx].tolist())
    validation_is_grouped = len(remaining_groups) >= 2
    if validation_is_grouped:
        inner_train, inner_val = split_grouped(
            labels[train_val_idx],
            groups[train_val_idx],
            np,
            GroupShuffleSplit,
            relative_validation,
            SEED + 1,
        )
    else:
        # TESS contains only two speakers. Keep one wholly untouched for the
        # final test and make a stratified validation subset from the other.
        relative_indices = np.arange(len(train_val_idx))
        inner_train, inner_val = train_test_split(
            relative_indices,
            test_size=relative_validation,
            random_state=SEED + 1,
            stratify=labels[train_val_idx],
        )
    train_idx = train_val_idx[inner_train]
    validation_idx = train_val_idx[inner_val]

    train_speakers = set(groups[train_idx].tolist())
    validation_speakers = set(groups[validation_idx].tolist())
    test_speakers = set(groups[test_idx].tolist())
    if validation_is_grouped:
        assert train_speakers.isdisjoint(validation_speakers)
    assert train_speakers.isdisjoint(test_speakers)
    assert validation_speakers.isdisjoint(test_speakers)

    mean = features[train_idx].mean(axis=(0, 1), keepdims=True)
    std = features[train_idx].std(axis=(0, 1), keepdims=True)
    std = np.maximum(std, 1e-6)
    normalized = (features - mean) / std
    return (
        normalized[train_idx],
        normalized[validation_idx],
        normalized[test_idx],
        labels[train_idx],
        labels[validation_idx],
        labels[test_idx],
        groups[train_idx],
        groups[validation_idx],
        groups[test_idx],
        mean,
        std,
        train_idx,
        validation_idx,
        test_idx,
        validation_is_grouped,
    )


def build_model(tf: Any, input_shape: tuple[int, int], class_count: int) -> Any:
    inputs = tf.keras.Input(shape=input_shape, name="mfcc_sequence")
    x = tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64, return_sequences=False)
    )(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="mfcc_cnn_bilstm")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_manifest(
    path: Path,
    recordings: list[Recording],
    split_by_index: dict[int, str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "dataset", "speaker", "emotion", "split"]
        )
        writer.writeheader()
        for index, recording in enumerate(recordings):
            writer.writerow(
                {
                    "path": str(recording.path.resolve()),
                    "dataset": recording.dataset,
                    "speaker": recording.speaker,
                    "emotion": recording.emotion,
                    "split": split_by_index[index],
                }
            )


def plot_history(history: Any, output_path: Path, plt: Any) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def train(args: argparse.Namespace) -> None:
    dependencies = load_dependencies()
    np = dependencies["np"]
    tf = dependencies["tf"]
    librosa = dependencies["librosa"]
    plt = dependencies["plt"]
    GroupShuffleSplit = dependencies["GroupShuffleSplit"]
    train_test_split = dependencies["train_test_split"]
    compute_class_weight = dependencies["compute_class_weight"]
    classification_report = dependencies["classification_report"]
    confusion_matrix = dependencies["confusion_matrix"]
    ConfusionMatrixDisplay = dependencies["ConfusionMatrixDisplay"]

    seed_everything(np, tf)
    dataset_dir = args.data.resolve()
    output_dir = args.output.resolve()
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {dataset_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    recordings, unrecognized = discover_recordings(dataset_dir)
    if not recordings:
        raise SystemExit(
            "No supported dataset filenames were found. See README.md for layout examples."
        )
    print(f"Recognized {len(recordings)} recordings; ignored {len(unrecognized)}.")
    print("Datasets:", dict(Counter(item.dataset for item in recordings)))
    print("Emotions:", dict(Counter(item.emotion for item in recordings)))
    print("Speakers:", len(set(item.speaker for item in recordings)))

    features, labels, groups, recordings = make_feature_cache(
        recordings,
        output_dir / "mfcc_cache",
        librosa,
        np,
        args.sample_rate,
        args.seconds,
        args.n_mfcc,
    )
    classes = sorted(set(labels.tolist()))
    if len(classes) < 2:
        raise SystemExit("At least two emotion classes are required.")
    class_to_index = {name: index for index, name in enumerate(classes)}

    (
        x_train,
        x_validation,
        x_test,
        y_train_text,
        y_validation_text,
        y_test_text,
        train_groups,
        validation_groups,
        test_groups,
        mean,
        std,
        train_idx,
        validation_idx,
        test_idx,
        validation_is_grouped,
    ) = prepare_splits(
        features,
        labels,
        groups,
        np,
        GroupShuffleSplit,
        train_test_split,
        args.test_size,
        args.validation_size,
    )
    y_train = np.asarray([class_to_index[item] for item in y_train_text])
    y_validation = np.asarray([class_to_index[item] for item in y_validation_text])
    y_test = np.asarray([class_to_index[item] for item in y_test_text])

    print(
        "Split sizes:",
        f"train={len(y_train)}, validation={len(y_validation)}, test={len(y_test)}",
    )
    print(
        "Speaker counts:",
        f"train={len(set(train_groups))}, validation={len(set(validation_groups))}, "
        f"test={len(set(test_groups))}",
    )
    if not validation_is_grouped:
        print(
            "Note: only two speakers were available. The test speaker is fully "
            "held out, while train and validation share the other speaker."
        )

    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(classes)), y=y_train
    )
    class_weights = {index: float(weight) for index, weight in enumerate(weights)}

    model = build_model(tf, x_train.shape[1:], len(classes))
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            output_dir / "best_model.keras", monitor="val_loss", save_best_only=True
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    model = tf.keras.models.load_model(output_dir / "best_model.keras")
    probabilities = model.predict(x_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    report_text = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(classes)),
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    report_data = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    print("\nHeld-out, speaker-independent test results:\n")
    print(report_text)
    (output_dir / "classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(report_data, indent=2), encoding="utf-8"
    )

    matrix = confusion_matrix(y_test, predictions, labels=np.arange(len(classes)))
    figure, axis = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=axis, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    axis.set_title("Speaker-independent test confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    plot_history(history, output_dir / "training_history.png", plt)

    metadata = {
        "classes": classes,
        "sample_rate": args.sample_rate,
        "seconds": args.seconds,
        "n_mfcc": args.n_mfcc,
        "mfcc_mean": mean.reshape(-1).tolist(),
        "mfcc_std": std.reshape(-1).tolist(),
        "model": "Conv1D + Bidirectional LSTM",
        "seed": SEED,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    split_by_index = {
        **{int(index): "train" for index in train_idx},
        **{int(index): "validation" for index in validation_idx},
        **{int(index): "test" for index in test_idx},
    }
    save_manifest(output_dir / "data_manifest.csv", recordings, split_by_index)
    print(f"\nSaved model and evaluation artifacts to {output_dir}")


def predict(args: argparse.Namespace) -> None:
    dependencies = load_dependencies()
    np = dependencies["np"]
    tf = dependencies["tf"]
    librosa = dependencies["librosa"]
    model_dir = args.model_dir.resolve()
    audio_path = args.audio.resolve()
    if not audio_path.is_file():
        raise SystemExit(f"Audio file does not exist: {audio_path}")

    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "best_model.keras"
    if not metadata_path.is_file() or not model_path.is_file():
        raise SystemExit(
            f"{model_dir} must contain metadata.json and best_model.keras"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mfcc = extract_mfcc(
        audio_path,
        librosa,
        np,
        int(metadata["sample_rate"]),
        float(metadata["seconds"]),
        int(metadata["n_mfcc"]),
    )
    mean = np.asarray(metadata["mfcc_mean"], dtype=np.float32)
    std = np.asarray(metadata["mfcc_std"], dtype=np.float32)
    normalized = (mfcc - mean) / std

    model = tf.keras.models.load_model(model_path)
    probabilities = model.predict(normalized[np.newaxis, ...], verbose=0)[0]
    classes = metadata["classes"]
    ranked = sorted(
        zip(classes, probabilities.tolist()), key=lambda item: item[1], reverse=True
    )
    print(f"Predicted emotion: {ranked[0][0]} ({ranked[0][1]:.1%})")
    print("\nProbabilities:")
    for emotion, probability in ranked:
        print(f"  {emotion:12s} {probability:.1%}")


def inspect_dataset(args: argparse.Namespace) -> None:
    if not args.data.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {args.data}")
    recordings, unrecognized = discover_recordings(args.data)
    print(f"Recognized recordings: {len(recordings)}")
    print(f"Unrecognized audio files: {len(unrecognized)}")
    print("By dataset:", dict(sorted(Counter(x.dataset for x in recordings).items())))
    print("By emotion:", dict(sorted(Counter(x.emotion for x in recordings).items())))
    print("Unique speakers:", len(set(x.speaker for x in recordings)))
    if unrecognized:
        print("\nFirst unrecognized files:")
        for path in unrecognized[:10]:
            print(f"  {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MFCC + CNN-BiLSTM speech emotion recognition"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect", help="summarize recognized dataset files"
    )
    inspect_parser.add_argument("--data", type=Path, required=True)
    inspect_parser.set_defaults(function=inspect_dataset)

    train_parser = subparsers.add_parser("train", help="train and evaluate a model")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument(
        "--output", type=Path, default=Path("results"), help="artifact directory"
    )
    train_parser.add_argument("--epochs", type=int, default=80)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--sample-rate", type=int, default=16000)
    train_parser.add_argument("--seconds", type=float, default=4.0)
    train_parser.add_argument("--n-mfcc", type=int, default=40)
    train_parser.add_argument("--test-size", type=float, default=0.20)
    train_parser.add_argument("--validation-size", type=float, default=0.15)
    train_parser.set_defaults(function=train)

    predict_parser = subparsers.add_parser(
        "predict", help="predict emotion for one audio file"
    )
    predict_parser.add_argument("--audio", type=Path, required=True)
    predict_parser.add_argument("--model-dir", type=Path, default=Path("results"))
    predict_parser.set_defaults(function=predict)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if getattr(args, "epochs", 1) < 1 or getattr(args, "batch_size", 1) < 1:
        raise SystemExit("Epochs and batch size must be positive.")
    test_size = getattr(args, "test_size", 0.2)
    validation_size = getattr(args, "validation_size", 0.15)
    if test_size <= 0 or validation_size <= 0 or test_size + validation_size >= 0.8:
        raise SystemExit(
            "Test and validation sizes must be positive and leave at least 20% for training."
        )
    args.function(args)


if __name__ == "__main__":
    main()
