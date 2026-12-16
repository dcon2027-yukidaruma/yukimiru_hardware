"""設定ファイル・BOM の構造検証テスト。"""
from __future__ import annotations

import csv
from pathlib import Path

import yaml

from params.schema import load_materials, load_project_spec

ROOT = Path(__file__).resolve().parent.parent


def test_project_spec_schema() -> None:
    spec = load_project_spec()
    assert spec.metadata.phase == 1
    assert spec.metadata.repo_name == "yukimiru_hardware"
    assert isinstance(spec.experiment["objectives"], list)
    assert spec.structure.overall_width_mm == 1200.0
    assert spec.structure.roof_pitch_deg == 32.0
    assert spec.loads.total_roof_load_n == 5198.0
    assert len(spec.purlin_tributary_widths_mm) == len(spec.structure.purlin_locations_x_mm)


def test_materials_schema() -> None:
    mats = load_materials()
    assert "sugi_2x4" in mats.materials
    assert "STK500" in mats.materials
    assert "clamp_orthogonal" in mats.materials
    assert mats.unit_system["length"] == "mm"
    assert mats.unit_system["force"] == "N"


def test_bom_csv_exists_and_columns() -> None:
    bom_path = ROOT / "bom" / "parts_master.csv"
    assert bom_path.exists()

    with bom_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = set(reader.fieldnames or [])

    required = {
        "part_id",
        "name",
        "material",
        "quantity",
        "unit",
        "supplier",
        "status",
        "cad_file",
        "notes",
    }
    missing = required - headers
    assert not missing, f"BOM に必要なカラムが不足しています: {missing}"


def test_yaml_files_load() -> None:
    for yaml_path in [ROOT / "params" / "project_spec.yaml", ROOT / "params" / "materials.yaml"]:
        with yaml_path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict), f"{yaml_path} は YAML マッピング（dict）を返すべきです"


def test_cad_cae_directories_have_gitkeep() -> None:
    assert (ROOT / "cad" / ".gitkeep").exists()
    assert (ROOT / "cae" / ".gitkeep").exists()
