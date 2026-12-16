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
    overall_width_mm: float = Field(..., gt=0)
    overall_length_mm: float = Field(..., gt=0)
    roof_area_m2: float = Field(..., gt=0)
    roof_pitch_deg: float = Field(..., gt=0)
    eave_height_mm: float = Field(..., ge=0)
    ridge_height_mm: float = Field(..., ge=0)
    bay_spacing_mm: float = Field(..., gt=0)
    p3_length_mm: float = Field(..., gt=0)
    p3_support_locations_x_mm: list[float] = Field(..., min_length=1)
    p3_overhang_each_end_mm: float = Field(..., ge=0)
    purlin_locations_x_mm: list[float] = Field(..., min_length=1)
    purlin_span_mm: float = Field(..., gt=0)
    purlin_load_span_mm: float = Field(..., gt=0)
    purlin_eave_overhang_mm: float = Field(..., ge=0)
    purlin_ridge_overhang_mm: float = Field(..., ge=0)
    base_frame: dict[str, Any] = Field(default_factory=dict)
    roof_panel: dict[str, Any] = Field(default_factory=dict)


class Loads(BaseModel):
    dead_load_kn_m2: Optional[float] = Field(default=None, ge=0)
    live_load_kn_m2: Optional[float] = Field(default=None, ge=0)
    snow_load_kn_m2: Optional[float] = Field(default=None, ge=0)
    wind_speed_ms: Optional[float] = Field(default=None, ge=0)
    point_test_load_kn: Optional[float] = Field(default=None)
    total_roof_load_n: Optional[float] = Field(default=None)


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
    purlin_tributary_widths_mm: list[float] = Field(..., min_length=1)
    notes: str = ""


class Material(BaseModel):
    name: str
    density: Optional[float] = None
    young_modulus: Optional[float] = None
    yield_strength: Optional[float] = None
    allowable_bending_stress_mpa: Optional[float] = Field(default=None, gt=0)
    allowable_shear_stress_mpa: Optional[float] = Field(default=None, gt=0)
    allowable_slip_force_n: Optional[float] = Field(default=None, gt=0)
    poisson_ratio: Optional[float] = Field(default=None, ge=0, le=0.5)
    rectangular_width_mm: Optional[float] = Field(default=None, gt=0)
    rectangular_height_mm: Optional[float] = Field(default=None, gt=0)
    circular_diameter_mm: Optional[float] = Field(default=None, gt=0)
    circular_thickness_mm: Optional[float] = Field(default=None, gt=0)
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
