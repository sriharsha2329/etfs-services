"""File-based artifact store for inter-agent data exchange.

Each run gets a directory under ~/.volcaster/artifacts/{run_id}/.
Agents store DataFrames as parquet, metadata as JSON, models as pickle.
Only ArtifactRef references travel between agents — never raw data.
"""

import json
import pickle
import uuid
from pathlib import Path

import pandas as pd

from volcaster.config import ARTIFACT_BASE_DIR
from volcaster.contracts import ArtifactRef


class ArtifactStore:
    def __init__(self, base_dir: str = ARTIFACT_BASE_DIR):
        self.base = Path(base_dir).expanduser()
        self.base.mkdir(parents=True, exist_ok=True)

    def new_run(self) -> str:
        run_id = str(uuid.uuid4())[:12]
        (self.base / run_id).mkdir(parents=True, exist_ok=True)
        return run_id

    def _run_dir(self, run_id: str) -> Path:
        d = self.base / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_dataframe(self, run_id: str, name: str, df: pd.DataFrame) -> ArtifactRef:
        path = self._run_dir(run_id) / f"{name}.csv"
        df.to_csv(path)
        return ArtifactRef(
            artifact_id=f"{run_id}/{name}",
            artifact_type="dataframe",
            path=str(path),
            shape=(df.shape[0], df.shape[1]),
            description=f"{name}: {list(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}",
        )

    def load_dataframe(self, ref: ArtifactRef) -> pd.DataFrame:
        return pd.read_csv(ref.path, index_col=0, parse_dates=True)

    def save_json(self, run_id: str, name: str, data: dict | list) -> ArtifactRef:
        path = self._run_dir(run_id) / f"{name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return ArtifactRef(
            artifact_id=f"{run_id}/{name}",
            artifact_type="json",
            path=str(path),
            description=name,
        )

    def load_json(self, ref: ArtifactRef) -> dict | list:
        with open(ref.path) as f:
            return json.load(f)

    def save_model(self, run_id: str, name: str, model: object) -> ArtifactRef:
        path = self._run_dir(run_id) / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)
        return ArtifactRef(
            artifact_id=f"{run_id}/{name}",
            artifact_type="model",
            path=str(path),
            description=name,
        )

    def load_model(self, ref: ArtifactRef) -> object:
        with open(ref.path, "rb") as f:
            return pickle.load(f)

    def list_artifacts(self, run_id: str) -> list[ArtifactRef]:
        run_dir = self._run_dir(run_id)
        refs = []
        for p in sorted(run_dir.iterdir()):
            ext = p.suffix
            atype = {"parquet": "dataframe", ".json": "json", ".pkl": "model"}.get(
                ext, "unknown"
            )
            refs.append(
                ArtifactRef(
                    artifact_id=f"{run_id}/{p.stem}",
                    artifact_type=atype,
                    path=str(p),
                )
            )
        return refs
