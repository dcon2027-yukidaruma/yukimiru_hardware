"""Tests for the BOM / cut-list generator."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bom.generator import build_bom, generate

ROOT = Path(__file__).resolve().parents[1]


def _find(items, part_id: str):
    for item in items:
        if item.part_id == part_id:
            return item
    raise AssertionError(f"part {part_id} not found")


def test_bom_derived_counts_and_lengths():
    """BOM row counts / cut lengths must match params and the case2 frame model."""
    items, _ = build_bom()

    purlin = _find(items, "BOM-001")
    assert purlin.qty == 4
    assert purlin.cut_length_mm == pytest.approx(943.4, abs=0.05)

    p3_front = _find(items, "BOM-002")
    p3_rear = _find(items, "BOM-003")
    assert p3_front.cut_length_mm == pytest.approx(1200.0, abs=0.05)
    assert p3_rear.cut_length_mm == pytest.approx(1200.0, abs=0.05)
    assert p3_front.qty == p3_rear.qty == 1

    front_leg = _find(items, "BOM-004")
    rear_leg = _find(items, "BOM-005")
    assert front_leg.cut_length_mm == pytest.approx(520.0, abs=0.05)
    assert rear_leg.cut_length_mm == pytest.approx(1020.0, abs=0.05)
    assert front_leg.qty == rear_leg.qty == 2


@pytest.mark.parametrize(
    "keyword",
    [
        "ずれ止め",
        "斜めブレース",
        "固定ベース",
    ],
)
def test_bom_has_mandatory_parts(keyword):
    """The three mandatory design requirements must appear in the BOM."""
    items, _ = build_bom()
    names = [item.name for item in items]
    assert any(keyword in name for name in names), f"no part matching {keyword!r}"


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


def test_bom_order_qty_with_mock_stock():
    """Injected stock length and kerf must produce concrete order quantities."""
    overrides = {
        "wood_2x4": {"stock_length_mm": 2000.0, "kerf_mm": 2.0, "cut_service": "MockLumber"},
    }
    items, _ = build_bom(shop_overrides=overrides)
    purlin = _find(items, "BOM-001")
    assert purlin.order_qty == 2
    assert purlin.stock_length_mm == pytest.approx(2000.0, abs=0.05)
    assert purlin.cut_service == "MockLumber"


def test_cut_list_with_mock_stock():
    """Injected shop conditions must produce a cut list with valid remnants."""
    overrides = {
        "wood_2x4": {"stock_length_mm": 2000.0, "kerf_mm": 2.0, "cut_service": "MockLumber"},
    }
    _, cut_list = build_bom(shop_overrides=overrides)
    assert cut_list
    for row in cut_list:
        assert row.stock_length_mm is not None
        assert row.remnant_mm >= 0
        assert row.kerf_loss_mm >= 0
        assert "垂木" in row.cuts_detail

    # 4 purlins of 943.4 mm with kerf 2 mm into 2000 mm stock -> 2 stocks
    assert len(cut_list) == 2
    assert sum("x2" in row.cuts_detail for row in cut_list) == 2
