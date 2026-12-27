from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class DataConfig:
    root: str = "dataset"
    image_size: Optional[int] = None
    train_fraction: float = 0.70
    calibration_fraction: float = 0.15
    # DECISION: calibration uses attacked examples by default (METHOD_SPEC D5).
    calibration_type: str = "attacked"
    seed: int = 42


@dataclass
class ClassifierConfig:
    black_box_checkpoint: Optional[str] = None
    surrogate_checkpoint: Optional[str] = None
    clamp_queries: bool = False


@dataclass
class AttackConfig:
    methods: list[str] = field(default_factory=lambda: ["fgsm", "pgd", "deepfool"])
    epsilon: float = 8.0 / 255.0
    pgd_step_size: float = 2.0 / 255.0
    pgd_steps: int = 10
    deepfool_max_iter: int = 50
    deepfool_overshoot: float = 0.02


@dataclass
class GesConfig:
    P: int = 16
    sigma: float = 0.05
    alpha: float = 0.5
    k: int = 1
    beta: float = 1.0


@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 1
    lr: float = 1e-4
    attack_ratio: float = 0.5
    recon_weight: float = 0.0


@dataclass
class ZipConfig:
    timesteps: int = 20
    diffusion_timesteps: int = 1000
    eta: float = 1.0
    scale: int = 2
    travel_length: int = 1
    travel_repeat: int = 1
    beta_start: float = 1e-4
    beta_end: float = 0.02


@dataclass
class ConformalConfig:
    alpha: float = 0.1


@dataclass
class Config:
    data: DataConfig
    ges: GesConfig
    training: TrainingConfig
    conformal: ConformalConfig
    zip: ZipConfig = field(default_factory=ZipConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)


def load_config(path: str) -> Config:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    config = Config(
        data=DataConfig(**raw.get("data", {})),
        ges=GesConfig(**raw.get("ges", {})),
        training=TrainingConfig(**raw.get("training", {})),
        conformal=ConformalConfig(**raw.get("conformal", {})),
        zip=ZipConfig(**raw.get("zip", {})),
        classifier=ClassifierConfig(**raw.get("classifier", {})),
        attack=AttackConfig(**raw.get("attack", {})),
    )
    if config.data.calibration_type not in {"clean", "attacked"}:
        raise ValueError("data.calibration_type must be 'clean' or 'attacked'")
    if not 0.0 < config.data.train_fraction < 1.0:
        raise ValueError("data.train_fraction must be in (0, 1)")
    if not 0.0 <= config.data.calibration_fraction < 1.0:
        raise ValueError("data.calibration_fraction must be in [0, 1)")
    if config.data.train_fraction + config.data.calibration_fraction >= 1.0:
        raise ValueError("train and calibration fractions must sum to less than 1")
    if not config.attack.methods or any(
        method not in {"fgsm", "pgd", "deepfool"} for method in config.attack.methods
    ):
        raise ValueError("attack.methods must contain fgsm, pgd, and/or deepfool")
    return config


def save_config(config: Config, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)
