"""Sources package initialization."""

from .scenario_types import (
    ScenarioType,
    TrackedObject,
    EgoVehicle,
    FrameData,
    ScenarioConfig,
    SCENARIO_CONFIGS
)

# Optional imports: these pull heavier dependencies through Utils/visualization.
try:
    from .data_generator import SyntheticDataGenerator
except Exception:  # pragma: no cover - optional in headless runtime
    SyntheticDataGenerator = None

try:
    from .data_loader import DataLoader
except Exception:  # pragma: no cover - optional in headless runtime
    DataLoader = None

__all__ = [
    'ScenarioType',
    'TrackedObject',
    'EgoVehicle',
    'FrameData',
    'ScenarioConfig',
    'SCENARIO_CONFIGS',
    'SyntheticDataGenerator',
    'DataLoader'
]
