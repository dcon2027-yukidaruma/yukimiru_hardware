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


def _fmt_qty(value: float | None) -> str:
    """Format quantity: drop trailing zeros when it is an integer."""
    if value is None:
        return ""
    if value == int(value):
        return str(int(value))
    return str(value)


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


def _p7_brace_length_mm(spec) -> float:
    """Return the legacy provisional brace length from params.

    The support span and average height are legacy assumptions. They are not
    confirmed lengths for either the side braces or the rear brace.
    """
    s = spec.structure
    dx = float(s.p3_support_locations_x_mm[-1] - s.p3_support_locations_x_mm[0])
    height = (float(s.eave_height_mm) + float(s.ridge_height_mm)) / 2.0
    return math.sqrt(dx**2 + height**2)


def _derive_bom_items(spec, materials, model, supplement: SupplementFile) -> list[BomItem]:
    """Create BOM rows from the structural model and supplement file."""
    s = spec.structure
    mat = materials.materials
    items: list[BomItem] = []

    n_purlins = len(s.purlin_locations_x_mm)
    n_leg_positions = len(s.p3_support_locations_x_mm)

    # W02 木製垂木
    purlin_ids = [f"PURLIN_{idx + 1}" for idx in range(n_purlins)]
    items.append(
        BomItem(
            part_id="W02",
            category="材木",
            name="木製垂木",
            spec=mat["sugi_2x4"].name,
            cut_length_mm=_r1(float(s.purlin_load_span_mm)),
            qty=n_purlins,
            unit="pcs",
            notes=(
                "params/project_spec.yaml の寸法・位置から導出。"
                "購入候補はSPFだが解析は旧条件のスギ物性を使用。SPF物性確認後に再計算が必要。"
            ),
            source="params/project_spec.yaml: purlin_load_span_mm, purlin_locations_x_mm; materials.yaml: sugi_2x4",
            cae_element_id=", ".join(purlin_ids),
            quantity_basis=f"len(purlin_locations_x_mm) = {n_purlins} 本",
        )
    )

    # P3 屋根受梁（前後 2本）
    p3_spec = mat[s.base_frame["material"]].name
    p3_cae_ids = "P3F, P3R"
    items.append(
        BomItem(
            part_id="P3",
            category="鋼管",
            name="屋根受梁",
            spec=p3_spec,
            cut_length_mm=_r1(float(s.p3_length_mm)),
            qty=2,
            unit="pcs",
            notes="P3 上弦材（前後 2本）。params/project_spec.yaml p3_length_mm から導出。FEM要素数とは無関係に1本物。",
            source="params/project_spec.yaml: structure.p3_length_mm, base_frame.material",
            cae_element_id=p3_cae_ids,
            quantity_basis="前後 2本",
        )
    )

    # P1 前側支柱
    p1_ids = ["LEG_F_100", "LEG_F_1100"]
    items.append(
        BomItem(
            part_id="P1",
            category="鋼管",
            name="前側支柱",
            spec=p3_spec,
            cut_length_mm=_r1(float(s.eave_height_mm)),
            qty=2,
            unit="pcs",
            notes="前側支柱 2本。切り出し長は構造寸法 eave_height_mm とする（補正は未確認）。",
            source="params/project_spec.yaml: structure.eave_height_mm, base_frame.material",
            cae_element_id=", ".join(p1_ids),
            quantity_basis="前側支柱 2本",
        )
    )

    # P2 後側支柱
    p2_ids = ["LEG_R_100", "LEG_R_1100"]
    items.append(
        BomItem(
            part_id="P2",
            category="鋼管",
            name="後側支柱",
            spec=p3_spec,
            cut_length_mm=_r1(float(s.ridge_height_mm)),
            qty=2,
            unit="pcs",
            notes="後側支柱 2本。切り出し長は構造寸法 ridge_height_mm とする（補正は未確認）。",
            source="params/project_spec.yaml: structure.ridge_height_mm, base_frame.material",
            cae_element_id=", ".join(p2_ids),
            quantity_basis="後側支柱 2本",
        )
    )

    # R01 屋根板材
    items.append(
        BomItem(
            part_id="R01",
            category="屋根材",
            name="屋根板材",
            spec=s.roof_panel["material"],
            cut_length_mm=None,
            qty=float(s.roof_area_m2),
            unit="m2",
            notes=(
                f"屋根面積 = {s.roof_area_m2} m²。 "
                "資料：屋根幅 1,200 mm × 流れ長さ 1,060 mm = 1.272 m²。 "
                "購入量は重ね代・ロスを含めて別途決定。"
            ),
            source="params/project_spec.yaml: structure.roof_area_m2, structure.roof_panel.material",
            cae_element_id="",
            quantity_basis="structure.roof_area_m2",
        )
    )

    # Supplementary parts with derived quantities
    sup_by_id = {p.part_id: p for p in supplement.parts}

    # C01 直交クランプ：P3前後 2本 × 支柱位置数
    c01 = sup_by_id["C01"]
    c01_qty = 2 * n_leg_positions
    items.append(
        BomItem(
            part_id=c01.part_id,
            category=c01.category,
            name=c01.name,
            spec=c01.spec,
            cut_length_mm=c01.cut_length_mm,
            qty=c01_qty,
            unit=c01.unit,
            notes=c01.notes,
            source="bom/supplement.yaml + params/project_spec.yaml: p3_support_locations_x_mm",
            cae_element_id="",
            quantity_basis=f"P3前後 2本 × 支柱位置数 {n_leg_positions} = {c01_qty} 個",
        )
    )

    # C02 自在クランプ：P7 両端。数量は確認済み設計に基づく。
    c02 = sup_by_id["C02"]
    items.append(
        BomItem(
            part_id=c02.part_id,
            category=c02.category,
            name=c02.name,
            spec=c02.spec,
            cut_length_mm=c02.cut_length_mm,
            qty=c02.qty,
            unit=c02.unit,
            notes=c02.notes,
            source="bom/supplement.yaml",
            cae_element_id="",
            quantity_basis=f"bom/supplement.yaml の設計数量 {c02.qty} 個（P7両端）",
        )
    )

    # P7 斜めブレース
    p7 = sup_by_id["P7"]
    p7_length = _p7_brace_length_mm(spec)
    dx = float(s.p3_support_locations_x_mm[-1] - s.p3_support_locations_x_mm[0])
    avg_height = (float(s.eave_height_mm) + float(s.ridge_height_mm)) / 2.0
    p7_basis = (
        f"暫定：sqrt(({dx:.1f})^2 + ({avg_height:.1f})^2) = {_r1(p7_length):.1f} mm。 "
        "側面・背面の各部材への適用、取り付け位置・高さは未確認。専門家確認後に修正。"
    )
    items.append(
        BomItem(
            part_id=p7.part_id,
            category=p7.category,
            name=p7.name,
            spec=p7.spec,
            cut_length_mm=_r1(p7_length),
            qty=p7.qty,
            unit=p7.unit,
            notes=p7.notes,
            source="bom/supplement.yaml: P7数量; params/project_spec.yaml: 支持位置・柱高さ",
            cae_element_id="",
            quantity_basis=p7_basis,
        )
    )

    # B01 単管固定ベース：支柱本数 = 前後 2列 × 支柱位置数
    b01 = sup_by_id["B01"]
    b01_qty = 2 * n_leg_positions
    items.append(
        BomItem(
            part_id=b01.part_id,
            category=b01.category,
            name=b01.name,
            spec=b01.spec,
            cut_length_mm=b01.cut_length_mm,
            qty=b01_qty,
            unit=b01.unit,
            notes=b01.notes,
            source="params/project_spec.yaml: p3_support_locations_x_mm",
            cae_element_id=", ".join(p1_ids + p2_ids),
            quantity_basis=f"支柱本数 2列 × {n_leg_positions} 位置 = {b01_qty} 個",
        )
    )

    # B02 旧案の基礎固定部材（現案では不採用）
    b02 = sup_by_id["B02"]
    items.append(
        BomItem(
            part_id=b02.part_id,
            category=b02.category,
            name=b02.name,
            spec=b02.spec,
            cut_length_mm=b02.cut_length_mm,
            qty=b02.qty,
            unit=b02.unit,
            notes=b02.notes,
            source="bom/supplement.yaml",
            cae_element_id="",
            quantity_basis="現案ではB02アンカー不採用、基礎固定性能は未確認",
        )
    )

    # W03 ズレ止めブロック
    w03 = sup_by_id["W03"]
    w03_qty = 8
    items.append(
        BomItem(
            part_id=w03.part_id,
            category=w03.category,
            name=w03.name,
            spec=w03.spec,
            cut_length_mm=w03.cut_length_mm,
            qty=w03_qty,
            unit=w03.unit,
            notes=w03.notes,
            source="bom/supplement.yaml",
            cae_element_id=", ".join(p1_ids + p2_ids),
            quantity_basis="専門家指定値（要確認）",
        )
    )

    # TC01 垂木止めクランプ：垂木本数 × 2端
    tc01 = sup_by_id["TC01"]
    tc01_qty = n_purlins * 2
    items.append(
        BomItem(
            part_id=tc01.part_id,
            category=tc01.category,
            name=tc01.name,
            spec=tc01.spec,
            cut_length_mm=tc01.cut_length_mm,
            qty=tc01_qty,
            unit=tc01.unit,
            notes=tc01.notes,
            source="params/project_spec.yaml: purlin_locations_x_mm",
            cae_element_id=", ".join(purlin_ids),
            quantity_basis=f"len(purlin_locations_x_mm) × 2端 = {n_purlins} × 2 = {tc01_qty} 個",
        )
    )

    # F01 構造用木ネジ・ボルト一式
    f01 = sup_by_id["F01"]
    pitch = supplement.assumptions.fastener_pitch.pitch_m2_per_screw
    if pitch is None:
        f01_qty = None
        f01_basis = (
            "屋根板ビス本数 = 屋根面積 [m2] / ビス負担面積 [m2/本]。 "
            "bom/supplement.yaml assumptions.fastener_pitch.pitch_m2_per_screw は未確定のため数量未確定。"
        )
    else:
        roof_screws = math.ceil(float(s.roof_area_m2) / pitch)
        f01_qty = w03_qty + tc01_qty + roof_screws
        f01_basis = (
            f"W03 {w03_qty} + TC01 {tc01_qty} + 屋根板ビス {roof_screws} = {f01_qty} 本。 "
            f"屋根板ビス = 屋根面積 {s.roof_area_m2} m² / 負担面積 {pitch} m²/本 → 切り上げ {roof_screws} 本"
        )
    items.append(
        BomItem(
            part_id=f01.part_id,
            category=f01.category,
            name=f01.name,
            spec=f01.spec,
            cut_length_mm=f01.cut_length_mm,
            qty=f01_qty,
            unit=f01.unit,
            notes=f01.notes,
            source="bom/supplement.yaml",
            cae_element_id="",
            quantity_basis=f01_basis,
        )
    )

    # Assign stock keys for cut-list grouping
    stock_map = {
        "W02": "wood_2x4",
        "P3": "pipe_stk500",
        "P1": "pipe_stk500",
        "P2": "pipe_stk500",
        "P7": "pipe_stk500",
        "W03": "wood_2x4",
    }
    for item in items:
        item.stock_key = stock_map.get(item.part_id, "")

    return items


def _pack_one_spec(
    pieces: list[tuple[str, str, float]],
    stock_length_mm: float,
    kerf_mm: float,
    kerf_count_rule: str,
    end_trim_mm: float,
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
        n_cuts = len(bin_)
        if kerf_count_rule == "n":
            kerf_loss = kerf_mm * n_cuts
        else:
            # default: n-1 kerfs between cut pieces
            kerf_loss = kerf_mm * (n_cuts - 1) if n_cuts > 1 else 0.0
        remnant = stock_length_mm - total_cut - kerf_loss - end_trim_mm

        counts: dict[tuple[str, float], int] = {}
        for _name, pid, length in bin_:
            counts[(pid, length)] = counts.get((pid, length), 0) + 1
        detail_parts = []
        for (pid, length), count in sorted(counts.items()):
            if count > 1:
                detail_parts.append(f"{pid}({_r1(length)}mm) x{count}")
            else:
                detail_parts.append(f"{pid}({_r1(length)}mm)")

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
            if item.cut_length_mm is None or item.qty is None:
                item.order_qty = None
                continue
            for _ in range(int(item.qty)):
                pieces.append((item.name, item.part_id, float(item.cut_length_mm)))

        if not pieces:
            continue

        rows, n_bins = _pack_one_spec(
            pieces,
            float(condition.stock_length_mm),
            float(condition.kerf_mm),
            condition.kerf_count_rule or "n_minus_1",
            float(condition.end_trim_mm or 0.0),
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
        "source",
        "cae_element_id",
        "quantity_basis",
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
            row = {k: _fmt_optional(getattr(item, k)) for k in fieldnames}
            row["qty"] = _fmt_qty(item.qty)
            writer.writerow(row)


def _write_bom_md(path: Path, items: list[BomItem]) -> None:
    lines = [
        "# Phase1 架台 BOM（case2 / 長岡）",
        "",
        "| 部品番号 | 分類 | 名称 | 規格 | 切り出し長(mm) | 数量 | 単位 | "
        "定尺長(mm) | 発注本数 | 切断サービス | 備考 | 出所 | CAE要素ID | 数量根拠 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in items:
        notes = item.notes.replace("\n", "；")
        basis = item.quantity_basis.replace("\n", "；")
        lines.append(
            f"| {item.part_id} | {item.category} | {item.name} | {item.spec} | "
            f"{_fmt_optional(item.cut_length_mm)} | {_fmt_qty(item.qty)} | {item.unit} | "
            f"{_fmt_optional(item.stock_length_mm)} | {_fmt_optional(item.order_qty)} | "
            f"{item.cut_service} | {notes} | {item.source} | {item.cae_element_id} | "
            f"{basis} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_cut_list_csv(path: Path, rows: list[CutListItem], items: list[BomItem]) -> None:
    fieldnames = [
        "stock_no",
        "part_id",
        "category",
        "name",
        "spec",
        "cut_length_mm",
        "qty",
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

        # Always output the cut-length / qty summary, even when stock allocation is pending.
        stock_items = [item for item in items if item.stock_key and item.cut_length_mm is not None]
        for item in stock_items:
            writer.writerow(
                {
                    "stock_no": "",
                    "part_id": item.part_id,
                    "category": item.category,
                    "name": item.name,
                    "spec": item.spec,
                    "cut_length_mm": _fmt_optional(item.cut_length_mm),
                    "qty": _fmt_qty(item.qty),
                    "stock_length_mm": "",
                    "cuts_detail": "",
                    "kerf_loss_mm": "",
                    "remnant_mm": "",
                    "cut_service": "",
                    "notes": "定尺割り当て前の切り出し一覧",
                }
            )

        for row in rows:
            writer.writerow(
                {
                    "stock_no": row.stock_no,
                    "part_id": "",
                    "category": row.category,
                    "name": "",
                    "spec": row.spec,
                    "cut_length_mm": "",
                    "qty": "",
                    "stock_length_mm": _fmt_optional(row.stock_length_mm),
                    "cuts_detail": row.cuts_detail,
                    "kerf_loss_mm": _fmt_optional(row.kerf_loss_mm),
                    "remnant_mm": _fmt_optional(row.remnant_mm),
                    "cut_service": row.cut_service,
                    "notes": row.notes,
                }
            )


def _write_cut_list_md(
    path: Path,
    rows: list[CutListItem],
    items: list[BomItem],
    pending_notes: list[str],
    conditions: dict[str, ShopCondition],
) -> None:
    lines = [
        "# Phase1 架台 カットリスト（case2 / 長岡）",
        "",
    ]

    # Summary of required cuts (always shown)
    lines += [
        "## 切り出し一覧（定尺割り当て前）",
        "",
        "| 部品番号 | 名称 | 規格 | 切り出し長(mm) | 本数 | 備考 |",
        "|---|---|---|---|---|---|",
    ]
    stock_items = [item for item in items if item.stock_key and item.cut_length_mm is not None]
    for item in stock_items:
        group_display = conditions.get(item.stock_key, ShopCondition(spec="")).display_name or item.stock_key
        lines.append(
            f"| {item.part_id} | {item.name} | {item.spec} | {_fmt_optional(item.cut_length_mm)} | "
            f"{_fmt_qty(item.qty)} | 材料グループ: {group_display} |"
        )
    lines.append("")

    if pending_notes:
        lines.append("## 店舗条件未確定のため保留中")
        lines.append("")
        for note in pending_notes:
            lines.append(f"- {note}")
        lines.append("")

    if not rows:
        lines.append(
            "_定尺長・切りしろ（切断代）が未確定のため、定尺割り当ては生成されていません。"
            "店舗条件確定後に再実行してください。_"
        )
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    lines += [
        "## 定尺割り当て",
        "",
        "| 定尺No | 分類 | 規格 | 定尺長(mm) | カット内容 | "
        "切りしろ損失(mm) | 端材(mm) | 切断サービス | 備考 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        notes = row.notes.replace("\n", "；")
        lines.append(
            f"| {row.stock_no} | {row.category} | {row.spec} | {_fmt_optional(row.stock_length_mm)} | "
            f"{row.cuts_detail} | {_r1(row.kerf_loss_mm)} | {_r1(row.remnant_mm)} | "
            f"{row.cut_service} | {notes} |"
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

    supplement = load_supplement(supplement_path)
    conditions = dict(supplement.shop_conditions)
    if shop_overrides:
        for key, overrides in shop_overrides.items():
            if key not in conditions:
                conditions[key] = ShopCondition(spec="")
            for attr, value in overrides.items():
                setattr(conditions[key], attr, value)

    _write_bom_csv(out / "bom.csv", items)
    _write_bom_md(out / "bom.md", items)
    _write_cut_list_csv(out / "cut_list.csv", cut_list, items)

    pending = [
        f"{cond.display_name or key}: {cond.status}"
        for key, cond in conditions.items()
        if cond.stock_length_mm is None or cond.kerf_mm is None
    ]
    _write_cut_list_md(out / "cut_list.md", cut_list, items, pending, conditions)

    return items, cut_list


def main() -> None:
    """CLI entry point for ``python -m bom.generator``."""
    items, cut_list = generate()
    print(f"Generated BOM with {len(items)} rows.")
    print(f"Generated cut list with {len(cut_list)} stock pieces.")


if __name__ == "__main__":
    main()
