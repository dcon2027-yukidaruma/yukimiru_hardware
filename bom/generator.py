"""BOM and cut-list generator for the Phase1 frame (case2 / Nagaoka)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Optional

import yaml

from bom.schema import BomItem, CutListItem, ShopCondition, SupplementFile
from params.schema import load_materials, load_project_spec
from phase1.builder import build_phase1_frame_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC_PATH = ROOT / "params" / "project_spec.yaml"
DEFAULT_MATERIALS_PATH = ROOT / "params" / "materials.yaml"
DEFAULT_SUPPLEMENT_PATH = ROOT / "bom" / "supplement.yaml"
DEFAULT_OUT_DIR = ROOT / "artifacts"


def _r1(value: float) -> float:
    """Round to one decimal place."""
    return round(value, 1)


def load_supplement(path: Path | str = DEFAULT_SUPPLEMENT_PATH) -> SupplementFile:
    """Load supplementary BOM definitions."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return SupplementFile.model_validate(data)


def _element_length_mm(model, element) -> float:
    """Return element length in millimetres."""
    import numpy as np

    coords = {n.id: n.coordinates() for n in model.nodes}
    return float(np.linalg.norm(coords[element.node_j_id] - coords[element.node_i_id])) * 1000.0


def _derive_bom_items(spec, materials, model, supplement: SupplementFile) -> list[BomItem]:
    """Create BOM rows from the structural model and supplement file."""
    s = spec.structure
    mat = materials.materials

    items: list[BomItem] = []

    # Purlins (lumber)
    n_purlins = len(s.purlin_locations_x_mm)
    purlin_len = float(s.purlin_span_mm)
    items.append(
        BomItem(
            part_id="BOM-001",
            category="材木",
            name="垂木",
            spec=mat["sugi_2x4"].name,
            cut_length_mm=_r1(purlin_len),
            qty=n_purlins,
            unit="pcs",
            notes="params/project_spec.yaml の purlin_span_mm と purlin_locations_x_mm から導出。",
        )
    )

    # P3 chords (continuous pipe)
    p3_spec = mat[s.base_frame["material"]].name
    items += [
        BomItem(
            part_id="BOM-002",
            category="鋼管",
            name="P3桁（前側）",
            spec=p3_spec,
            cut_length_mm=_r1(float(s.p3_length_mm)),
            qty=1,
            unit="pcs",
            notes="P3 上弦材。params/project_spec.yaml p3_length_mm から導出。FEM要素数とは無関係に1本物。",
        ),
        BomItem(
            part_id="BOM-003",
            category="鋼管",
            name="P3桁（後側）",
            spec=p3_spec,
            cut_length_mm=_r1(float(s.p3_length_mm)),
            qty=1,
            unit="pcs",
            notes="P3 上弦材。params/project_spec.yaml p3_length_mm から導出。FEM要素数とは無関係に1本物。",
        ),
    ]

    # Legs (group by length from model)
    leg_lengths: dict[float, list[str]] = {}
    for elem in model.elements:
        if not elem.id.startswith("LEG"):
            continue
        length = _element_length_mm(model, elem)
        leg_lengths.setdefault(round(length, 1), []).append(elem.id)

    leg_index = 4
    for length in sorted(leg_lengths):
        ids = leg_lengths[length]
        row_name = "支柱（前側）" if length < 800 else "支柱（後側）"
        items.append(
            BomItem(
                part_id=f"BOM-{leg_index:03d}",
                category="鋼管",
                name=row_name,
                spec=p3_spec,
                cut_length_mm=length,
                qty=len(ids),
                unit="pcs",
                notes=f"Phase1 model の要素長から導出。対応要素: {', '.join(ids)}。",
            )
        )
        leg_index += 1

    # Orthogonal clamps and X-Z braces are taken from supplement.yaml so that
    # quantities, names and design notes remain in the single editable source.
    # Brace cut lengths are computed here from the structural model and injected.
    dx = float(s.p3_support_locations_x_mm[-1] - s.p3_support_locations_x_mm[0])
    brace_lengths = {
        "BOM-007": math.sqrt(dx**2 + float(s.eave_height_mm) ** 2),
        "BOM-008": math.sqrt(dx**2 + float(s.ridge_height_mm) ** 2),
    }

    # Supplementary parts
    for part in supplement.parts:
        cut_length = part.cut_length_mm
        if cut_length is None and part.part_id in brace_lengths:
            cut_length = brace_lengths[part.part_id]
        derived_notes = part.notes.strip() if part.notes else ""
        if part.part_id == "BOM-006" and mat["clamp_orthogonal"].allowable_slip_force_n:
            slip = mat["clamp_orthogonal"].allowable_slip_force_n / 1000
            derived_notes = derived_notes.replace("4.9 kN", f"{slip:.2f} kN")
        items.append(
            BomItem(
                part_id=part.part_id,
                category=part.category,
                name=part.name,
                spec=part.spec,
                cut_length_mm=_r1(cut_length) if cut_length is not None else None,
                qty=part.qty,
                unit=part.unit,
                processing=part.processing,
                notes=derived_notes,
            )
        )

    # Assign stock keys for cut-list grouping
    stock_map = {
        "BOM-001": "wood_2x4",
        "BOM-002": "pipe_stk500",
        "BOM-003": "pipe_stk500",
        "BOM-004": "pipe_stk500",
        "BOM-005": "pipe_stk500",
        "BOM-007": "pipe_stk500",
        "BOM-008": "pipe_stk500",
    }
    for item in items:
        item.stock_key = stock_map.get(item.part_id, "")

    return items


def _pack_one_spec(
    pieces: list[tuple[str, str, float]],
    stock_length_mm: float,
    kerf_mm: float,
    cut_service: str,
    category: str,
    spec: str,
    starting_no: int,
) -> tuple[list[CutListItem], int]:
    """First-Fit Decreasing 1D bin packing for a single material spec."""
    sorted_pieces = sorted(pieces, key=lambda x: x[2], reverse=True)

    bins: list[list[tuple[str, str, float]]] = []
    for name, pid, length in sorted_pieces:
        placed = False
        for bin_ in bins:
            used = sum(p[2] for p in bin_) + kerf_mm * (len(bin_) - 1) if bin_ else 0.0
            needed = length + (kerf_mm if bin_ else 0.0)
            if used + needed <= stock_length_mm:
                bin_.append((name, pid, length))
                placed = True
                break
        if not placed:
            bins.append([(name, pid, length)])

    rows: list[CutListItem] = []
    for idx, bin_ in enumerate(bins, start=starting_no):
        total_cut = sum(p[2] for p in bin_)
        kerf_loss = kerf_mm * (len(bin_) - 1) if len(bin_) > 1 else 0.0
        remnant = stock_length_mm - total_cut - kerf_loss

        counts: dict[tuple[str, float], int] = {}
        for name, _pid, length in bin_:
            counts[(name, length)] = counts.get((name, length), 0) + 1
        detail_parts = []
        for (name, length), count in sorted(counts.items()):
            if count > 1:
                detail_parts.append(f"{name} ({_r1(length)} mm) x{count}")
            else:
                detail_parts.append(f"{name} ({_r1(length)} mm)")

        rows.append(
            CutListItem(
                stock_no=idx,
                category=category,
                spec=spec,
                stock_length_mm=_r1(stock_length_mm),
                cuts_detail="; ".join(detail_parts),
                kerf_loss_mm=_r1(kerf_loss),
                remnant_mm=_r1(remnant),
                cut_service=cut_service,
                notes="",
            )
        )

    return rows, len(bins)


def build_bom(
    spec_path: Path | str = DEFAULT_SPEC_PATH,
    materials_path: Path | str = DEFAULT_MATERIALS_PATH,
    supplement_path: Path | str = DEFAULT_SUPPLEMENT_PATH,
    shop_overrides: Optional[dict[str, dict[str, Optional[float | str]]]] = None,
) -> tuple[list[BomItem], list[CutListItem]]:
    """Generate BOM and cut list from project parameters and supplement."""
    spec = load_project_spec(str(spec_path))
    materials = load_materials(str(materials_path))
    supplement = load_supplement(supplement_path)
    model = build_phase1_frame_model("case2")

    items = _derive_bom_items(spec, materials, model, supplement)

    conditions = dict(supplement.shop_conditions)
    if shop_overrides:
        for key, overrides in shop_overrides.items():
            if key not in conditions:
                conditions[key] = ShopCondition(spec="")
            for attr, value in overrides.items():
                setattr(conditions[key], attr, value)

    cut_list: list[CutListItem] = []
    stock_no = 1

    grouped: dict[str, list[BomItem]] = {}
    for item in items:
        if item.stock_key:
            grouped.setdefault(item.stock_key, []).append(item)

    for key, group in grouped.items():
        condition = conditions.get(key)
        if condition is None:
            for item in group:
                item.cut_service = "TBD"
                item.order_qty = None
                item.stock_length_mm = None
            continue

        for item in group:
            item.stock_length_mm = condition.stock_length_mm
            item.cut_service = condition.cut_service or "TBD"

        if condition.stock_length_mm is None or condition.kerf_mm is None:
            for item in group:
                item.order_qty = None
            continue

        pieces: list[tuple[str, str, float]] = []
        for item in group:
            if item.cut_length_mm is None:
                item.order_qty = None
                continue
            for _ in range(item.qty):
                pieces.append((item.name, item.part_id, float(item.cut_length_mm)))

        if not pieces:
            continue

        rows, n_bins = _pack_one_spec(
            pieces,
            float(condition.stock_length_mm),
            float(condition.kerf_mm),
            condition.cut_service or "TBD",
            group[0].category,
            group[0].spec,
            stock_no,
        )
        stock_no += n_bins
        cut_list.extend(rows)

        for item in group:
            if item.cut_length_mm is not None:
                item.order_qty = n_bins

    for item in items:
        if not item.stock_key:
            item.cut_service = item.cut_service or "TBD"

    return items, cut_list



def _fmt_optional(value) -> str:
    """Format an optional value for CSV output."""
    return "" if value is None else str(value)


def _write_bom_csv(path: Path, items: list[BomItem]) -> None:
    fieldnames = [
        "part_id",
        "category",
        "name",
        "spec",
        "cut_length_mm",
        "qty",
        "unit",
        "stock_length_mm",
        "order_qty",
        "cut_service",
        "processing",
        "notes",
        "vendor",
        "sku",
        "url",
        "unit_price_ex_tax",
        "cut_fee_ex_tax",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow({k: _fmt_optional(getattr(item, k)) for k in fieldnames})


def _write_bom_md(path: Path, items: list[BomItem]) -> None:
    lines = [
        "# Phase1 Frame BOM (case2 / Nagaoka)",
        "",
        "| part_id | category | name | spec | cut_length_mm | qty | unit | "
        "stock_length_mm | order_qty | cut_service | notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in items:
        lines.append(
            f"| {item.part_id} | {item.category} | {item.name} | {item.spec} | "
            f"{_fmt_optional(item.cut_length_mm)} | {item.qty} | {item.unit} | "
            f"{_fmt_optional(item.stock_length_mm)} | {_fmt_optional(item.order_qty)} | "
            f"{item.cut_service} | {item.notes} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_cut_list_csv(path: Path, rows: list[CutListItem]) -> None:
    fieldnames = [
        "stock_no",
        "category",
        "spec",
        "stock_length_mm",
        "cuts_detail",
        "kerf_loss_mm",
        "remnant_mm",
        "cut_service",
        "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt_optional(getattr(row, k)) for k in fieldnames})


def _write_cut_list_md(path: Path, rows: list[CutListItem], pending_notes: list[str]) -> None:
    lines = [
        "# Phase1 Frame Cut List (case2 / Nagaoka)",
        "",
    ]
    if pending_notes:
        lines.append("## Pending shop conditions")
        lines.append("")
        for note in pending_notes:
            lines.append(f"- {note}")
        lines.append("")
    if not rows:
        lines.append("_No cut list generated because stock length / kerf are not confirmed._")
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    lines += [
        "| stock_no | category | spec | stock_length_mm | cuts_detail | "
        "kerf_loss_mm | remnant_mm | cut_service | notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.stock_no} | {row.category} | {row.spec} | {_fmt_optional(row.stock_length_mm)} | "
            f"{row.cuts_detail} | {_r1(row.kerf_loss_mm)} | {_r1(row.remnant_mm)} | "
            f"{row.cut_service} | {row.notes} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate(
    out_dir: Path | str = DEFAULT_OUT_DIR,
    spec_path: Path | str = DEFAULT_SPEC_PATH,
    materials_path: Path | str = DEFAULT_MATERIALS_PATH,
    supplement_path: Path | str = DEFAULT_SUPPLEMENT_PATH,
    shop_overrides: Optional[dict[str, dict[str, Optional[float | str]]]] = None,
) -> tuple[list[BomItem], list[CutListItem]]:
    """Generate BOM/cut-list files and return the in-memory objects."""
    items, cut_list = build_bom(spec_path, materials_path, supplement_path, shop_overrides)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _write_bom_csv(out / "bom.csv", items)
    _write_bom_md(out / "bom.md", items)
    _write_cut_list_csv(out / "cut_list.csv", cut_list)

    supplement = load_supplement(supplement_path)
    conditions = dict(supplement.shop_conditions)
    if shop_overrides:
        for key, overrides in shop_overrides.items():
            if key not in conditions:
                conditions[key] = ShopCondition(spec="")
            for attr, value in overrides.items():
                setattr(conditions[key], attr, value)
    pending = [
        f"{key}: {cond.status}"
        for key, cond in conditions.items()
        if cond.stock_length_mm is None or cond.kerf_mm is None
    ]
    _write_cut_list_md(out / "cut_list.md", cut_list, pending)

    return items, cut_list


def main() -> None:
    """CLI entry point for ``python -m bom.generator``."""
    items, cut_list = generate()
    print(f"Generated BOM with {len(items)} rows.")
    print(f"Generated cut list with {len(cut_list)} stock pieces.")


if __name__ == "__main__":
    main()
