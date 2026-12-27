"""Create the requested train/eval image splits for three medical datasets.

Expected source layout (relative to --source-root)::

    Alzheimer/Alzheimer/MRI/<class>/<images>
    Chest Cancer/Chest Cancer/<class>/<images>
    Kidney Cancer/Kidney Cancer/<class>/<images>

The script copies files and leaves the source dataset unchanged. Existing files
at the destination are never overwritten.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

# Counts are the sample sizes shown in the supplied table.
SPLIT_COUNTS: dict[str, dict[str, tuple[int, int]]] = {
    "Alzheimer": {
        "MildDemented": (4174, 500),
        "ModerateDemented": (6028, 500),
        "NonDemented": (12300, 500),
        "VeryMildDemented": (10700, 500),
    },
    "Chest Cancer": {
        "Adenocarcinoma": (283, 50),
        "Large cell carcinoma": (127, 50),
        "Normal": (165, 50),
        "Squamous Cell Carcinoma": (207, 50),
    },
    "Kidney Cancer": {
        "Normal": (4000, 1000),
        "Tumor": (4000, 1000),
    },
}

SOURCE_SUBFOLDERS = {
    "Alzheimer": Path("Alzheimer") / "MRI",
    "Chest Cancer": Path("Chest Cancer"),
    "Kidney Cancer": Path("Kidney Cancer"),
}


def image_files(class_dir: Path) -> list[Path]:
    """Return supported image files directly inside a class folder."""
    if not class_dir.is_dir():
        return []
    return sorted(
        path
        for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def prepare_plan(source_root: Path, output_root: Path, seed: int):
    """Validate every class and destination before any files are copied."""
    plan: list[tuple[str, str, list[Path], int, int]] = []
    errors: list[str] = []
    rng = random.Random(seed)

    for dataset_name, classes in SPLIT_COUNTS.items():
        source_base = source_root / dataset_name / SOURCE_SUBFOLDERS[dataset_name]
        for class_name, (train_count, eval_count) in classes.items():
            class_dir = source_base / class_name
            files = image_files(class_dir)
            required = train_count + eval_count
            if not class_dir.is_dir():
                errors.append(f"Missing class folder: {class_dir}")
                continue
            if len(files) < required:
                errors.append(
                    f"{class_dir}: found {len(files)} image(s), need {required} "
                    f"({train_count} train + {eval_count} eval)"
                )
                continue

            rng.shuffle(files)
            selected = files[:required]
            plan.append((dataset_name, class_name, selected, train_count, eval_count))

    # All classes are validated before checking destination collisions.
    for dataset_name, class_name, files, train_count, eval_count in plan:
        for split, selected in (
            ("train", files[:train_count]),
            ("eval", files[train_count : train_count + eval_count]),
        ):
            destination = output_root / split / dataset_name / class_name
            for source in selected:
                target = destination / source.name
                if target.exists():
                    errors.append(f"Destination already exists: {target}")
                    break

    if errors:
        raise ValueError("Cannot create split:\n  - " + "\n  - ".join(errors))
    return plan


def create_split(source_root: Path, output_root: Path, seed: int) -> None:
    plan = prepare_plan(source_root, output_root, seed)
    for dataset_name, class_name, files, train_count, eval_count in plan:
        for split, selected in (
            ("train", files[:train_count]),
            ("eval", files[train_count : train_count + eval_count]),
        ):
            destination = output_root / split / dataset_name / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for source in selected:
                shutil.copy2(source, destination / source.name)
        print(
            f"{dataset_name} / {class_name}: "
            f"{train_count} train, {eval_count} eval"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy the requested Alzheimer and cancer classes into train/eval folders."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("dataset"),
        help="folder containing the three top-level dataset folders (default: dataset)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("dataset_split"),
        help="destination folder (default: dataset_split)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="seed for reproducible random selection"
    )
    args = parser.parse_args()

    try:
        create_split(args.source_root, args.output_root, args.seed)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Split created under: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
