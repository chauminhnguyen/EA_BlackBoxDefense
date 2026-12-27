# Paste this entire file into one Kaggle notebook code cell and run it.
# The source dataset must be attached to the notebook as a Kaggle input.

from pathlib import Path
import random
import shutil


INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working/medical_scan_split")
SEED = 42
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

SPLIT_COUNTS = {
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


def find_dataset_root(input_root):
    """Find the attached Kaggle dataset folder from the screenshot layout."""
    if not input_root.is_dir():
        raise FileNotFoundError(f"Kaggle input folder not found: {input_root}")

    candidates = [input_root]
    candidates.extend(path for path in input_root.iterdir() if path.is_dir())
    matches = [
        root
        for root in candidates
        if all((root / name).is_dir() for name in SPLIT_COUNTS)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            "Found more than one matching dataset folder: "
            + ", ".join(str(path) for path in matches)
            + ". Set SOURCE_ROOT manually to the desired folder."
        )

    raise FileNotFoundError(
        f"Could not find a folder under {input_root} containing all three folders: "
        "Alzheimer, Chest Cancer, and Kidney Cancer. Check that the dataset is added "
        "to the notebook's Input panel."
    )


SOURCE_ROOT = find_dataset_root(INPUT_ROOT)
print(f"Source: {SOURCE_ROOT}")
print(f"Output: {OUTPUT_ROOT}")

# Validate all source folders and destination paths before copying anything.
plan = []
errors = []
rng = random.Random(SEED)

for dataset_name, classes in SPLIT_COUNTS.items():
    source_base = SOURCE_ROOT / dataset_name / SOURCE_SUBFOLDERS[dataset_name]
    for class_name, (train_count, eval_count) in classes.items():
        class_dir = source_base / class_name
        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ) if class_dir.is_dir() else []
        required = train_count + eval_count

        if not class_dir.is_dir():
            errors.append(f"Missing class folder: {class_dir}")
            continue
        if len(files) < required:
            errors.append(
                f"{class_dir}: found {len(files)} images; need {required} "
                f"({train_count} train + {eval_count} eval)"
            )
            continue

        rng.shuffle(files)
        selected = files[:required]
        plan.append((dataset_name, class_name, selected, train_count, eval_count))

for dataset_name, class_name, files, train_count, eval_count in plan:
    for split, subset in (
        ("train", files[:train_count]),
        ("eval", files[train_count : train_count + eval_count]),
    ):
        destination = OUTPUT_ROOT / split / dataset_name / class_name
        for source in subset:
            target = destination / source.name
            if target.exists():
                errors.append(f"Destination file already exists: {target}")
                break

if errors:
    raise ValueError("Cannot create split:\n- " + "\n- ".join(errors))

for dataset_name, class_name, files, train_count, eval_count in plan:
    for split, subset in (
        ("train", files[:train_count]),
        ("eval", files[train_count : train_count + eval_count]),
    ):
        destination = OUTPUT_ROOT / split / dataset_name / class_name
        destination.mkdir(parents=True, exist_ok=True)
        for source in subset:
            shutil.copy2(source, destination / source.name)

    print(f"{dataset_name} / {class_name}: {train_count} train, {eval_count} eval")

print(f"Done. Split folders are in {OUTPUT_ROOT}")
