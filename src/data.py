from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, Subset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def discover_image_files(root: str) -> List[Tuple[Path, str]]:
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")

    samples: List[Tuple[Path, str]] = []
    for path in root_path.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        class_name = path.parent.name
        relative_parts = path.relative_to(root_path).parts
        if len(relative_parts) >= 3:
            # For D/disease/class/image layout, include the disease to keep
            # duplicate class names (for example Normal) distinct.
            disease = relative_parts[0]
            class_name = f"{disease}/{path.parent.name}"
        samples.append((path.resolve(), class_name))
    if not samples:
        raise RuntimeError(f"No supported images found under {root_path}")
    return samples


class MedicalImageDataset(Dataset):
    def __init__(self, root: str, image_size: Optional[int] = None):
        self.root = str(Path(root).resolve())
        self.image_size = image_size
        discovered = discover_image_files(root)
        class_names = sorted({name for _, name in discovered})
        self.classes = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.samples = [(str(path), self.class_to_idx[name]) for path, name in discovered]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.image_size is not None:
                image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            tensor = torch.from_numpy(_pil_to_chw(image)).float()
        return tensor, torch.tensor(label, dtype=torch.long)


def _pil_to_chw(image: Image.Image) -> "numpy.ndarray":
    import numpy as np

    array = np.asarray(image, dtype=np.float32) / 255.0
    return array.transpose(2, 0, 1)


def split_dataset(
    dataset: Dataset,
    train_fraction: float = 0.70,
    calibration_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0.0 <= calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in [0, 1)")
    test_fraction = 1.0 - train_fraction - calibration_fraction
    if test_fraction <= 0.0:
        raise ValueError("train_fraction + calibration_fraction must be less than 1")

    if hasattr(dataset, "samples"):
        labels = [int(sample[1]) for sample in dataset.samples]
    elif hasattr(dataset, "labels"):
        labels = [int(label.item()) if torch.is_tensor(label) else int(label) for label in dataset.labels]
    else:
        labels = [int(dataset[index][1].item()) for index in range(len(dataset))]
    by_label: Dict[int, List[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)

    generator = torch.Generator().manual_seed(seed)
    train_indices: List[int] = []
    calibration_indices: List[int] = []
    test_indices: List[int] = []
    for label in sorted(by_label):
        indices = by_label[label]
        permutation = torch.randperm(len(indices), generator=generator).tolist()
        shuffled = [indices[position] for position in permutation]
        train_end = int(round(len(shuffled) * train_fraction))
        calibration_end = train_end + int(round(len(shuffled) * calibration_fraction))
        train_indices.extend(shuffled[:train_end])
        calibration_indices.extend(shuffled[train_end:calibration_end])
        test_indices.extend(shuffled[calibration_end:])

    train_set = set(train_indices)
    calibration_set = set(calibration_indices)
    test_set = set(test_indices)
    if train_set & calibration_set or train_set & test_set or calibration_set & test_set:
        raise AssertionError("Train, calibration, and test splits overlap")

    return (
        Subset(dataset, train_indices),
        Subset(dataset, calibration_indices),
        Subset(dataset, test_indices),
    )


def partition_validation_items(
    validation_items: Sequence[Tuple[str, int]],
    calibration_fraction: float = 0.5,
    seed: int = 42,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Split only held-out validation examples into disjoint calibration/test sets."""
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1)")
    if len({str(path) for path, _ in validation_items}) != len(validation_items):
        raise ValueError("Validation items contain duplicate image paths")
    by_label: Dict[int, List[Tuple[str, int]]] = {}
    for path, label in validation_items:
        by_label.setdefault(int(label), []).append((str(path), int(label)))

    generator = torch.Generator().manual_seed(seed)
    calibration: List[Tuple[str, int]] = []
    test: List[Tuple[str, int]] = []
    for label in sorted(by_label):
        items = by_label[label]
        if len(items) < 2:
            raise ValueError(
                f"At least two held-out validation images are required for class {label}"
            )
        order = torch.randperm(len(items), generator=generator).tolist()
        shuffled = [items[index] for index in order]
        calibration_count = int(round(len(items) * calibration_fraction))
        calibration_count = min(max(calibration_count, 1), len(items) - 1)
        calibration.extend(shuffled[:calibration_count])
        test.extend(shuffled[calibration_count:])

    return calibration, test


def item_class_counts(
    items: Sequence[Tuple[str, int]],
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for _, label in items:
        name = class_names[int(label)] if class_names is not None else str(int(label))
        counts[name] = counts.get(name, 0) + 1
    if class_names is not None:
        for name in class_names:
            counts.setdefault(name, 0)
    return counts


def repeated_validation_partitions(
    validation_items: Sequence[Tuple[str, int]],
    repetitions: int = 20,
    calibration_fraction: float = 0.5,
    seed: int = 0,
) -> List[Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]]:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    return [
        partition_validation_items(validation_items, calibration_fraction, seed + index)
        for index in range(repetitions)
    ]
