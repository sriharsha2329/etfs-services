"""Data contracts for inter-agent communication.

All agents communicate through these dataclasses. Large data goes to the
artifact store; only ArtifactRef references travel between agents.
"""

from dataclasses import dataclass, field
from enum import Enum


# --- Enums ---

class TargetType(str, Enum):
    CLOSE_TO_CLOSE = "close_to_close"
    PARKINSON = "parkinson"
    GARMAN_KLASS = "garman_klass"
    EWMA = "ewma"


class EvalMetric(str, Enum):
    QLIKE = "qlike"       # PATTON2011 — robust to noisy proxy
    MSE = "mse"
    MAE = "mae"


class Horizon(str, Enum):
    D1 = "1d"
    D5 = "5d"
    D22 = "22d"


class ModelFamily(str, Enum):
    HIST_AVG = "hist_avg"
    EWMA = "ewma"
    GARCH = "garch"
    EGARCH = "egarch"
    GJR = "gjr"
    HAR = "har"


class Persistence(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Asymmetry(str, Enum):
    NONE = "none"
    MILD = "mild"
    STRONG = "strong"


class Jumpiness(str, Enum):
    CALM = "calm"
    NORMAL = "normal"
    JUMPY = "jumpy"


class VolLevel(str, Enum):
    LOW = "low_vol"
    NORMAL = "normal_vol"
    HIGH = "high_vol"


class RunStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


# --- Core contracts ---

@dataclass
class ForecastRequest:
    """User-facing request to forecast volatility."""
    ticker: str
    horizon: Horizon = Horizon.D1
    target_type: TargetType | None = None   # Auto-select if None
    eval_metric: EvalMetric = EvalMetric.QLIKE
    start_date: str = ""                    # ISO date, filled by framing agent
    end_date: str = ""                      # ISO date, filled by framing agent
    lookback_years: int = 4


@dataclass
class ArtifactRef:
    """Reference to a stored artifact — never pass raw data between agents."""
    artifact_id: str
    artifact_type: str   # "dataframe", "model", "forecast", "report", "json"
    path: str            # Relative path in artifact store
    shape: tuple | None = None
    description: str = ""


@dataclass
class AgentResult:
    """Standard return type from every agent."""
    agent_name: str
    status: RunStatus
    artifact_refs: list[ArtifactRef] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


# --- Domain-specific contracts ---

@dataclass
class RegimeProfile:
    """Output of the Literature & Regime Agent."""
    ticker: str
    persistence: Persistence
    asymmetry: Asymmetry
    jumpiness: Jumpiness
    current_level: VolLevel
    recommended_families: list[ModelFamily] = field(default_factory=list)
    avoid_families: list[ModelFamily] = field(default_factory=list)
    derived_from: list[str] = field(default_factory=list)  # Paper IDs


@dataclass
class ModelSpec:
    """Specification for a candidate model (not fitted — just config)."""
    model_id: str
    family: ModelFamily
    params: dict = field(default_factory=dict)
    source_paper: str = ""
    rationale: str = ""


@dataclass
class ModelResult:
    """Output from fitting and forecasting a single model."""
    model_id: str
    family: ModelFamily
    forecast_ref: ArtifactRef | None = None
    diagnostics_ref: ArtifactRef | None = None
    converged: bool = True
    convergence_rate: float = 1.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class EvaluationReport:
    """Output of the Evaluation & Referee Agent."""
    primary_metric: EvalMetric
    rankings: list[dict] = field(default_factory=list)     # [{model_id, qlike, mse, mae}]
    survivor_set: list[str] = field(default_factory=list)  # model_ids in MCS
    dominated: list[str] = field(default_factory=list)
    dm_tests: list[dict] = field(default_factory=list)     # pairwise DM results
    stability_notes: list[str] = field(default_factory=list)


@dataclass
class DecisionReport:
    """Output of the Decision / Ensemble Agent."""
    champion: dict = field(default_factory=dict)    # {model_id, qlike}
    fallback: dict = field(default_factory=dict)    # {model_id, qlike}
    ensemble_equal: dict = field(default_factory=dict)
    ensemble_weighted: dict = field(default_factory=dict)
    recommendation: str = ""  # "champion" | "ensemble_equal" | "ensemble_weighted"
    reason: str = ""


@dataclass
class RunState:
    """Bridge Agent's view of a complete run."""
    run_id: str
    request: ForecastRequest
    stage: str = "init"
    agent_results: dict = field(default_factory=dict)  # agent_name -> AgentResult
    created_at: str = ""
    updated_at: str = ""
