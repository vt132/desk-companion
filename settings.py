"""Settings from config.toml, with defaults for anything missing."""
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class Settings:
    idle_start: float = 10
    lock_idle: float = 60
    device: str = "auto"
    camera: str = "auto"
    dark_below: float = 45
    looks_per_second: float = 3.0
    window: float = 30
    gone_share: float = 0.8
    countdown: float = 10
    settled_after: float = 120
    settled_every: float = 20
    settled_looks: int = 4
    blind_after: float = 60
    blind_retry: float = 60
    blind_retry_max: float = 300
    high_score: float = 0.6
    low_score: float = 0.55
    weak_score: float = 0.55
    still_motion: float = 2.5
    still_window: float = 20
    looks_like_you: float = 0.62
    looks_different: float = 0.58
    min_iou: float = 0.2
    max_lost: float = 30
    vanish_grace: float = 5
    empty_drop: int = 9
    owner_window: float = 15
    samples: str = "fixed"
    gallery_size: int = 20
    false_alarm_after: float = 15
    save_logs: bool = False
    keep_logs_days: int = 30
    debug_minutes: float = 30
    keep_debug_days: int = 3


def load(path=ROOT / "config.toml"):
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
    unknown = set(raw) - {f.name for f in fields(Settings)}
    if unknown:
        raise ValueError(f"Unknown settings in {path}: {', '.join(sorted(unknown))}")
    return Settings(**raw)
