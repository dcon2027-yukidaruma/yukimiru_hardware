"""Tests for the BOM / cut-list generator."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import yaml

from bom.generator import build_bom, generate
from params.schema import load_materials, load_project_spec

ROOT = Path(__file__).resolve().parents[1]


def _find(items, part_id: str):
    for item in items:
        if item.part_id == part_id:
            return item
    raise AssertionError(f"part {part_id} not found")


def test_bom_part_ids_are_unique():
    """All BOM rows must have a unique part_id."""
    items, _ = build_bom()
    part_ids = [item.part_id for item in items]
    assert len(part_ids) == len(set(part_ids)), f"duplicate part_ids: {part_ids}"


def test_bom_derived_counts_and_lengths():
    """BOM row counts / cut lengths must match params and the case2 frame model."""
    items, _ = build_bom()

    purlin = _find(items, "W02")
    assert purlin.qty == 4
    assert purlin.cut_length_mm == pytest.approx(1060.0, abs=0.05)

    p3 = _find(items, "P3")
    assert p3.cut_length_mm == pytest.approx(1200.0, abs=0.05)
    assert p3.qty == 2

    front_leg = _find(items, "P1")
    rear_leg = _find(items, "P2")
    assert front_leg.cut_length_mm == pytest.approx(520.0, abs=0.05)
    assert rear_leg.cut_length_mm == pytest.approx(1020.0, abs=0.05)
    assert front_leg.qty == rear_leg.qty == 2


@pytest.mark.parametrize(
    "part_id, keyword",
    [
        ("W03", "ズレ止め"),
        ("P7", "斜めブレース"),
        ("B01", "固定ベース"),
        ("TC01", "垂木止め"),
        ("C02", "自在クランプ"),
        ("B02", "基礎固定"),
        ("F01", "ネジ"),
    ],
)
def test_bom_has_mandatory_parts(part_id, keyword):
    """Mandatory design requirements must appear in the BOM with expected IDs."""
    items, _ = build_bom()
    assert any(item.part_id == part_id for item in items), f"missing {part_id}"
    names = [item.name for item in items]
    assert any(keyword in name for name in names), f"no part matching {keyword!r}"


def test_r01_quantity_matches_project_spec_without_rounding():
    """R01 roof area quantity must equal params structure.roof_area_m2 (1.272 m²) exactly."""
    spec = load_project_spec()
    items, _ = build_bom()
    r01 = _find(items, "R01")
    assert r01.qty == pytest.approx(spec.structure.roof_area_m2, abs=1e-9)
    assert r01.unit == "m2"


def test_r01_quantity_appears_exactly_in_generated_artifacts():
    """Both bom.csv and bom.md must contain R01 qty = 1.272 (not rounded to 1.3)."""
    generate()
    spec = load_project_spec()
    expected = str(spec.structure.roof_area_m2)

    bom_csv = ROOT / "artifacts" / "bom.csv"
    with open(bom_csv, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["part_id"] == "R01":
                assert row["qty"] == expected, f"R01 qty in CSV is {row['qty']!r}, expected {expected!r}"
                break
        else:
            raise AssertionError("R01 not found in bom.csv")

    bom_md = ROOT / "artifacts" / "bom.md"
    for line in bom_md.read_text(encoding="utf-8").splitlines():
        if line.startswith("| R01 "):
            cells = [cell.strip() for cell in line.split("|")]
            assert cells[6] == expected, f"R01 qty in MD is {cells[6]!r}, expected {expected!r}"
            assert cells[6] != "1.3", "R01 qty must not be rounded to 1.3 in bom.md"
            break
    else:
        raise AssertionError("R01 row not found in bom.md")


def test_bom_empty_price_fields():
    """Price / SKU estimate columns must be empty when no estimate is supplied."""
    generate()
    bom_csv = ROOT / "artifacts" / "bom.csv"
    with open(bom_csv, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            assert row["vendor"] == "", f"{row['part_id']} vendor not empty"
            assert row["sku"] == "", f"{row['part_id']} sku not empty"
            assert row["url"] == "", f"{row['part_id']} url not empty"
            assert row["unit_price_ex_tax"] == "", f"{row['part_id']} unit_price_ex_tax not empty"
            assert row["cut_fee_ex_tax"] == "", f"{row['part_id']} cut_fee_ex_tax not empty"


def test_bom_columns_include_source_and_basis():
    """Output must expose source, cae_element_id and quantity_basis."""
    generate()
    bom_csv = ROOT / "artifacts" / "bom.csv"
    with open(bom_csv, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert all(row["source"] for row in rows), "empty source column"
    assert any(row["cae_element_id"] for row in rows), "no cae_element_id present"
    assert all(row["quantity_basis"] for row in rows), "empty quantity_basis column"


def test_bom_null_shop_conditions_do_not_raise():
    """Unconfirmed stock length / kerf must be handled gracefully (TBD)."""
    items, cut_list = build_bom()
    stock_items = [i for i in items if i.stock_key]
    assert stock_items
    for item in stock_items:
        assert item.order_qty is None
        assert item.stock_length_mm is None
        assert item.cut_service == "TBD"
    assert cut_list == []


def test_bom_md_table_columns_are_consistent():
    """bom.md header, separator and data rows must have the same column count."""
    generate()
    bom_md = ROOT / "artifacts" / "bom.md"
    lines = bom_md.read_text(encoding="utf-8").splitlines()
    table_lines = [line for line in lines if line.startswith("|")]
    assert len(table_lines) >= 2, "table header and separator not found"
    counts = [len(line.split("|")) - 1 for line in table_lines]
    assert counts[0] == counts[1], f"header ({counts[0]}) vs separator ({counts[1]}) mismatch"
    for idx, count in enumerate(counts[2:], start=3):
        assert count == counts[0], f"row {idx} has {count} columns, expected {counts[0]}: {table_lines[idx - 1]}"


def test_f01_quantity_is_pending_when_pitch_is_null():
    """F01 qty must be empty when roof fastener pitch is not confirmed."""
    items, _ = build_bom()
    f01 = _find(items, "F01")
    assert f01.qty is None
    assert "未確定" in f01.quantity_basis or "要確認" in f01.quantity_basis
    assert f01.unit == "pcs"


def test_bom_order_qty_with_mock_stock():
    """Injected stock length and kerf must produce concrete order quantities."""
    overrides = {
        "wood_2x4": {
            "stock_length_mm": 3000.0,
            "kerf_mm": 3.0,
            "end_trim_mm": 0.0,
            "cut_service": "MockLumber",
        },
    }
    items, _ = build_bom(shop_overrides=overrides)
    purlin = _find(items, "W02")
    # 4 purlins of 1060 mm with kerf 3 mm need ceil(4 * 1063 / 3000) = 2 stocks
    assert purlin.order_qty == 2
    assert purlin.stock_length_mm == pytest.approx(3000.0, abs=0.05)
    assert purlin.cut_service == "MockLumber"


def test_cut_list_with_mock_stock():
    """Injected shop conditions must produce a cut list with valid remnants."""
    overrides = {
        "wood_2x4": {
            "stock_length_mm": 3000.0,
            "kerf_mm": 3.0,
            "end_trim_mm": 0.0,
            "cut_service": "MockLumber",
        },
    }
    _, cut_list = build_bom(shop_overrides=overrides)
    assert cut_list
    for row in cut_list:
        assert row.stock_length_mm is not None
        assert row.remnant_mm >= 0
        assert row.kerf_loss_mm >= 0
        assert "W02" in row.cuts_detail

    # 4 purlins of 1060 mm with kerf 3 mm into 3000 mm stock -> 2 stocks
    assert len(cut_list) == 2
    assert sum("x2" in row.cuts_detail for row in cut_list) == 2


def test_p7_length_is_geometric():
    """P7 brace length must be derived from support span and average height."""
    spec = load_project_spec()
    s = spec.structure
    dx = s.p3_support_locations_x_mm[-1] - s.p3_support_locations_x_mm[0]
    expected = math.sqrt(dx**2 + ((s.eave_height_mm + s.ridge_height_mm) / 2.0) ** 2)
    items, _ = build_bom()
    p7 = _find(items, "P7")
    assert p7.cut_length_mm == pytest.approx(expected, abs=0.1)


def test_brace_and_clamp_counts_reflect_confirmed_design():
    """Three braces and their six clamps are design quantities, not CAE elements."""
    items, _ = build_bom()
    p7 = _find(items, "P7")
    c02 = _find(items, "C02")
    assert p7.qty == 3
    assert c02.qty == 6
    assert not p7.cae_element_id
    assert not c02.cae_element_id
    assert "未" in p7.notes
    assert "側面" in p7.notes and "背面" in p7.notes


def test_b02_anchor_is_not_ordered_under_current_plan():
    items, _ = build_bom()
    b02 = _find(items, "B02")
    assert b02.qty == 0
    assert "不採用" in b02.notes


def test_wood_purchase_candidate_is_separate_from_analysis_material():
    supplement = yaml.safe_load((ROOT / "bom" / "supplement.yaml").read_text(encoding="utf-8"))
    wood = supplement["shop_conditions"]["wood_2x4"]
    assert "SPF" in wood["spec"]
    assert "再計算" in wood["status"]
    items, _ = build_bom()
    assert "スギ" in _find(items, "W02").spec


def test_supplement_quantities_follow_params():
    """Supplement quantities expressed in terms of params must follow param changes."""
    spec = load_project_spec()
    s = spec.structure
    modified_purlin_x = list(s.purlin_locations_x_mm) + [1500.0]
    modified_spec_data = yaml.safe_load(
        (ROOT / "params" / "project_spec.yaml").read_text(encoding="utf-8")
    )
    modified_spec_data["structure"]["purlin_locations_x_mm"] = modified_purlin_x

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_spec = Path(tmpdir) / "project_spec.yaml"
        tmp_spec.write_text(yaml.safe_dump(modified_spec_data), encoding="utf-8")
        items, _ = build_bom(spec_path=tmp_spec)
        tc01 = _find(items, "TC01")
        assert tc01.qty == len(modified_purlin_x) * 2
        w02 = _find(items, "W02")
        assert w02.qty == len(modified_purlin_x)


def test_cut_list_manual_example():
    """Manual FFD example: stock 3000 mm, kerf 3 mm, W02 1060 mm x4 + W03 120 mm x8.

    Assumptions (matching supplement.yaml defaults):
    - kerf_count_rule = n_minus_1: n pieces produce (n-1) kerfs.
    - end_trim_mm = 0: no end-trim loss.

    FFD sorts by length and packs long pieces first:
    - stock 1: W02(1060) + 3 + W02(1060) + 3 + W03(120)x7
               = 2120 + 840 + 8 kerfs = 2984 mm used -> remnant 16 mm
    - stock 2: W02(1060) + 3 + W02(1060) + 3 + W03(120)x1
               = 2120 + 120 + 2 kerfs = 2246 mm used -> remnant 754 mm
    Total 2 stocks.
    """
    overrides = {
        "wood_2x4": {
            "stock_length_mm": 3000.0,
            "kerf_mm": 3.0,
            "kerf_count_rule": "n_minus_1",
            "end_trim_mm": 0.0,
            "cut_service": "MockLumber",
        },
    }
    _, cut_list = build_bom(shop_overrides=overrides)
    assert len(cut_list) == 2
    for row in cut_list:
        assert row.stock_length_mm == pytest.approx(3000.0, abs=0.05)
        assert row.kerf_loss_mm >= 0
    remnants = sorted(row.remnant_mm for row in cut_list)
    assert remnants == pytest.approx([16.0, 754.0], abs=0.05)


def test_total_material_mass_matches_dead_load():
    """BOM material mass should be in the same ballpark as the CAE dead load.

    The CAE model uses a total roof load of 5198 N, of which the dead load is
    dead_load_kn_m2 * roof_area_m2 = 0.2313 * 1.272 = 0.2942 kN = 30 kg.
    The BOM excludes the roof sheeting (density unknown) but includes wood and
    steel members. We check that the computed wood+steel mass is positive and
    smaller than the total dead mass plus a generous roof sheeting allowance.
    """
    items, _ = build_bom()
    materials = load_materials()
    total_mass_kg = 0.0
    for item in items:
        if item.cut_length_mm is None or item.qty is None or item.qty <= 0:
            continue
        density = None
        width_m = None
        height_m = None
        diameter_m = None
        thickness_m = None
        if item.part_id in ("W02", "W03"):
            m = materials.materials["sugi_2x4"]
            density = m.density
            width_m = (m.rectangular_width_mm or 0.0) / 1000.0
            height_m = (m.rectangular_height_mm or 0.0) / 1000.0
        elif item.part_id in ("P3", "P1", "P2", "P7"):
            m = materials.materials["STK500"]
            density = m.density
            diameter_m = (m.circular_diameter_mm or 0.0) / 1000.0
            thickness_m = (m.circular_thickness_mm or 0.0) / 1000.0
        if density is None or density <= 0:
            continue
        length_m = item.cut_length_mm / 1000.0
        if width_m and height_m:
            volume_m3 = length_m * width_m * height_m * item.qty
        elif diameter_m and thickness_m:
            d_inner_m = diameter_m - 2.0 * thickness_m
            area_m2 = math.pi / 4.0 * (diameter_m**2 - d_inner_m**2)
            volume_m3 = length_m * area_m2 * item.qty
        else:
            continue
        total_mass_kg += volume_m3 * density

    spec = load_project_spec()
    dead_load_kn = (spec.loads.dead_load_kn_m2 or 0.0) * spec.structure.roof_area_m2
    dead_mass_kg = dead_load_kn * 1000.0 / 9.80665
    assert total_mass_kg > 0
    # Allow for roof sheeting and unknown density; BOM mass should be below dead mass + 10 kg.
    assert total_mass_kg < dead_mass_kg + 10.0
