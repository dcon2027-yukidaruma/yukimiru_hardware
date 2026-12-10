"""DCON2027 Phase1 設計パラメータの Pydantic スキーマ。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent


class Metadata(BaseModel):
    project: str
    phase: int
    repo_name: str
    owner: str
    last_updated: str
    status: str


class Structure(BaseModel):
    overall_width: Optional[float] = None
    overall_length: Optional[float] = None
    eave_height: Optional[float] = None
    roof_pitch_deg: Optional[float] = None
    bay_spacing: Optional[float] = None
    purlin_spacing: Optional[float] = None
    base_frame: dict[str, Any] = Field(default_factory=dict)
    roof_panel: dict[str, Any] = Field(default_factory=dict)


class Loads(BaseModel):
    dead_load_kn_m2: Optional[float] = None
    live_load_kn_m2: Optional[float] = None
    snow_load_kn_m2: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    point_test_load_kn: Optional[float] = None


class Tolerances(BaseModel):
    fabrication_mm: Optional[float] = None
    assembly_mm: Optional[float] = None
    measurement_percent: Optional[float] = None


class ProjectSpec(BaseModel):
    metadata: Metadata
    experiment: dict[str, Any]
    structure: Structure
    loads: Loads
    tolerances: Tolerances
    notes: str = ""


class Material(BaseModel):
    name: str
    density: Optional[float] = None
    young_modulus: Optional[float] = None
    yield_strength: Optional[float] = None
    thickness_mm: Optional[float] = None
    notes: str = ""


class MaterialsFile(BaseModel):
    version: str
    unit_system: dict[str, str]
    materials: dict[str, Material]


def load_project_spec(path: Optional[Path] = None) -> ProjectSpec:
    """project_spec.yaml を読み込み検証する。"""
    target = Path(path) if path else ROOT / "params" / "project_spec.yaml"
    with target.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ProjectSpec.model_validate(data)


def load_materials(path: Optional[Path] = None) -> MaterialsFile:
    """materials.yaml を読み込み検証する。"""
    target = Path(path) if path else ROOT / "params" / "materials.yaml"
    with target.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return MaterialsFile.model_validate(data)


def validate_all() -> None:
    """すべての設定ファイルを検証する。"""
    load_project_spec()
    load_materials()
    print("All parameter files are valid.")


if __name__ == "__main__":
    validate_all()
