"""Utils package initialization."""

from .config import (
    RiskLevel,
    ObjectClass,
    ObjectDimensions,
    SSMThresholds,
    SimulationConfig,
    DataGeneratorConfig,
    VisualizationConfig,
    EvaluationConfig,
    DEFAULT_SIMULATION_CONFIG,
    DEFAULT_DATA_GENERATOR_CONFIG,
    DEFAULT_VISUALIZATION_CONFIG,
    DEFAULT_EVALUATION_CONFIG
)

try:
    from .visualization import BEVVisualizer, InfoPanel
except Exception:  # pragma: no cover - optional in headless runtime
    BEVVisualizer = None
    InfoPanel = None

try:
    from .evaluation import Evaluator, EvaluationResults, ConfusionMatrix
except Exception:  # pragma: no cover - optional in headless runtime
    Evaluator = None
    EvaluationResults = None
    ConfusionMatrix = None

__all__ = [
    'RiskLevel',
    'ObjectClass',
    'ObjectDimensions',
    'SSMThresholds',
    'SimulationConfig',
    'DataGeneratorConfig',
    'VisualizationConfig',
    'EvaluationConfig',
    'DEFAULT_SIMULATION_CONFIG',
    'DEFAULT_DATA_GENERATOR_CONFIG',
    'DEFAULT_VISUALIZATION_CONFIG',
    'DEFAULT_EVALUATION_CONFIG',
    'BEVVisualizer',
    'InfoPanel',
    'Evaluator',
    'EvaluationResults',
    'ConfusionMatrix'
]
