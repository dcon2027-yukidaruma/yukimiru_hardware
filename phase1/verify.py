"""Phase1 架台（代替案B）の CAE 強度検証・手計算突合レポート生成。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal

import numpy as np

from cae.checks import _global_external_force_and_moment
from cae.models import AnalysisResult, BeamElement, FrameModel
from cae.solver import solve_frame
from params.schema import load_project_spec
from phase1.builder import build_phase1_frame_model, get_allowables

RTOL = 1.0e-6


def _node_coords(model: FrameModel) -> dict[str, np.ndarray]:
    return {n.id: np.array(n.coordinates(), dtype=float) for n in model.nodes}


def _purlin_deflection_at_center(
    elem_a: BeamElement,
    elem_b: BeamElement,
    result: AnalysisResult,
    coords: dict[str, np.ndarray],
) -> float:
    """垂木スパン中央の純たわみ [m] を返す。

    前後端の剛体変位成分を差し引いた相対変位ベクトル Δu と、
    屋根面法線単位ベクトル n（垂木軸 e_x と X 軸の外積）との内積の絶対値を取る。
    """
    front_id = elem_a.node_i_id
    mid_id = elem_a.node_j_id
    rear_id = elem_b.node_j_id

    e_x = (coords[rear_id] - coords[front_id]) / float(np.linalg.norm(coords[rear_id] - coords[front_id]))
    n = np.cross(np.array([1.0, 0.0, 0.0]), e_x)
    n = n / float(np.linalg.norm(n))

    d_front = np.array(result.displacements[front_id], dtype=float)[:3]
    d_rear = np.array(result.displacements[rear_id], dtype=float)[:3]
    d_mid = np.array(result.displacements[mid_id], dtype=float)[:3]
    delta_u = d_mid - (d_front + d_rear) / 2.0

    return abs(float(np.dot(delta_u, n)))


def _hand_purlin_bending_moment(qz_n_m: float, span_m: float, pitch_rad: float) -> float:
    """等分布荷重・単純支持梁の中央最大曲げモーメント [N·m]。"""
    # qz_n_m は鉛直下向き。屋根面法線成分が曲げに寄与する。
    q_perp_n_m = abs(qz_n_m) * math.cos(pitch_rad)
    return q_perp_n_m * span_m**2 / 8.0


def _hand_purlin_deflection(
    qz_n_m: float, span_m: float, e_pa: float, i_m4: float, pitch_rad: float
) -> float:
    """等分布荷重・単純支持梁の中央たわみ [m]。"""
    q_perp_n_m = abs(qz_n_m) * math.cos(pitch_rad)
    return 5.0 * q_perp_n_m * span_m**4 / (384.0 * e_pa * i_m4)


def _collect_reactions(result: AnalysisResult, prefix: str) -> dict[str, list[float]]:
    return {k: v for k, v in result.reactions.items() if k.startswith(prefix)}


def _sum_reactions(reactions: dict[str, list[float]]) -> tuple[float, float, float]:
    fx = sum(v[0] for v in reactions.values())
    fy = sum(v[1] for v in reactions.values())
    fz = sum(v[2] for v in reactions.values())
    return fx, fy, fz


def _leg_clamp_demands(
    model: FrameModel, result: AnalysisResult, coords: dict[str, np.ndarray]
) -> list[dict]:
    """各支柱要素の P3 接続端（node_j）の局所軸力・せん断力を求め、直交クランプの伝達力とする。

    要素端力は「節点が要素に作用する力」の符号で与えられるため、
    クランプ伝達力（要素が節点に作用する力）として符号を反転する。
    局所軸成分は支柱ローカル座標系（x=軸方向 N, y=Vy, z=Vz）で出力する。
    """
    demands: list[dict] = []
    for elem in model.elements:
        if not elem.id.startswith("LEG"):
            continue
        ef = result.element_forces[elem.id]
        # 節点が要素に作用する力 → 要素が節点に作用する力に符号反転
        f_local_j = -np.array(ef.node_j[:3], dtype=float)
        demand = float(np.linalg.norm(f_local_j))
        demands.append({
            "node_id": elem.node_j_id,
            "leg_id": elem.id,
            "n_n": float(f_local_j[0]),
            "vy_n": float(f_local_j[1]),
            "vz_n": float(f_local_j[2]),
            "demand_n": demand,
        })
    return demands


def run_phase1_analysis(case: Literal["case1", "case2"]) -> dict:
    """指定ケースの FrameModel を構築・解析し、主要結果を辞書で返す。"""
    spec = load_project_spec()
    pitch_rad = math.radians(spec.structure.roof_pitch_deg)

    model = build_phase1_frame_model(case)
    result = solve_frame(model)
    coords = _node_coords(model)
    allowables = get_allowables()

    leg_reactions = _collect_reactions(result, "LEG")
    fx_r, fy_r, fz_r = _sum_reactions(leg_reactions)

    p3_elements = [e for e in model.elements if e.id.startswith("P3")]
    purlin_xs_mm = spec.structure.purlin_locations_x_mm

    purlin_summary: list[dict] = []
    for idx in range(len(purlin_xs_mm)):
        elem_a = next(e for e in model.elements if e.id == f"PURLIN_{idx + 1}_A")
        elem_b = next(e for e in model.elements if e.id == f"PURLIN_{idx + 1}_B")
        max_stress_pa = max(
            result.element_max_stress_pa[elem_a.id],
            result.element_max_stress_pa[elem_b.id],
        )
        ef_a = result.element_forces[elem_a.id]
        ef_b = result.element_forces[elem_b.id]
        vy_max = max(
            abs(ef_a.node_i[1]), abs(ef_a.node_j[1]),
            abs(ef_b.node_i[1]), abs(ef_b.node_j[1]),
        )
        # 2 分割要素には全長換算の線荷重が載るため、elem_a の値をそのまま全長荷重として使う。
        qz_full = next((dl.qz_n_m for dl in model.distributed_loads if dl.element_id == elem_a.id), 0.0)
        front_id = elem_a.node_i_id
        rear_id = elem_b.node_j_id
        L = float(np.linalg.norm(coords[rear_id] - coords[front_id]))
        deflection_m = _purlin_deflection_at_center(
            elem_a, elem_b, result, coords
        )
        hand_moment = _hand_purlin_bending_moment(qz_full, L, pitch_rad)
        hand_deflection = _hand_purlin_deflection(
            qz_full, L, elem_a.material.youngs_modulus_pa, elem_a.section.moment_of_inertia_z_m4, pitch_rad
        )
        ratio = max_stress_pa / allowables["purlin_allowable_bending_pa"]
        purlin_summary.append({
            "id": f"PURLIN_{idx + 1}",
            "max_stress_mpa": max_stress_pa / 1.0e6,
            "allowable_bending_mpa": allowables["purlin_allowable_bending_pa"] / 1.0e6,
            "stress_ratio": ratio,
            "vy_max_n": vy_max,
            "deflection_mm": deflection_m * 1000.0,
            "hand_moment_nm": hand_moment,
            "hand_deflection_mm": hand_deflection * 1000.0,
        })

    p3_summary: list[dict] = []
    for elem in p3_elements:
        max_stress_pa = result.element_max_stress_pa[elem.id]
        ef = result.element_forces[elem.id]
        axial_n = max(abs(ef.node_i[0]), abs(ef.node_j[0]))
        ratio = max_stress_pa / allowables["p3_allowable_bending_pa"]
        p3_summary.append({
            "id": elem.id,
            "max_stress_mpa": max_stress_pa / 1.0e6,
            "allowable_bending_mpa": allowables["p3_allowable_bending_pa"] / 1.0e6,
            "stress_ratio": ratio,
            "axial_force_n": axial_n,
        })

    clamp_capacity = allowables["clamp_orthogonal_n"]
    clamp_demands = _leg_clamp_demands(model, result, coords)
    clamp_results = []
    for d in clamp_demands:
        sf = clamp_capacity / d["demand_n"] if d["demand_n"] > 0.0 else float("inf")
        clamp_results.append({
            "node_id": d["node_id"],
            "leg_id": d["leg_id"],
            "n_n": round(d["n_n"], 2),
            "vy_n": round(d["vy_n"], 2),
            "vz_n": round(d["vz_n"], 2),
            "demand_n": round(d["demand_n"], 2),
            "capacity_n": round(clamp_capacity, 2),
            "sf": round(sf, 2),
            "passed": sf >= 1.0,
        })

    ext_force, ext_moment = _global_external_force_and_moment(model)

    return {
        "case": case,
        "residual": result.residual,
        "condition_number": result.condition_number,
        "leg_reactions": {k: [round(vv, 2) for vv in v] for k, v in leg_reactions.items()},
        "leg_reaction_sum": {"Fx_N": round(fx_r, 2), "Fy_N": round(fy_r, 2), "Fz_N": round(fz_r, 2)},
        "external_force_N": [round(float(x), 2) for x in ext_force],
        "external_moment_Nm": [round(float(x), 2) for x in ext_moment],
        "purlin_summary": purlin_summary,
        "p3_summary": p3_summary,
        "clamp_checks": clamp_results,
    }


def _markdown_report(data: dict) -> str:
    lines: list[str] = []
    lines.append(f"## ケース {data['case']}\n")
    lines.append("### 解析サマリー\n")
    lines.append(f"- 残差: {data['residual']:.3e}")
    lines.append(f"- 条件数: {data['condition_number']:.3e}\n")

    lines.append("### 静的釣合い\n")
    lines.append("| 項目 | 値 |")
    lines.append("|---|---|")
    lines.append(f"| 支点反力 ΣFx [N] | {data['leg_reaction_sum']['Fx_N']} |")
    lines.append(f"| 支点反力 ΣFy [N] | {data['leg_reaction_sum']['Fy_N']} |")
    lines.append(f"| 支点反力 ΣFz [N] | {data['leg_reaction_sum']['Fz_N']} |")
    lines.append(f"| 外力 ΣFx [N] | {data['external_force_N'][0]} |")
    lines.append(f"| 外力 ΣFy [N] | {data['external_force_N'][1]} |")
    lines.append(f"| 外力 ΣFz [N] | {data['external_force_N'][2]} |")
    lines.append(f"| 外力モーメント ΣMx [N·m] | {data['external_moment_Nm'][0]} |")
    lines.append(f"| 外力モーメント ΣMy [N·m] | {data['external_moment_Nm'][1]} |")
    lines.append(f"| 外力モーメント ΣMz [N·m] | {data['external_moment_Nm'][2]} |\n")

    lines.append("### 支柱反力\n")
    lines.append("| 節点 | Fx [N] | Fy [N] | Fz [N] | Mx [N·m] | My [N·m] | Mz [N·m] |")
    lines.append("|---|---|---|---|---|---|---|")
    for nid, vals in data["leg_reactions"].items():
        lines.append(f"| {nid} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    lines.append("")

    lines.append("### 垂木の応力・たわみ（2×4 材）\n")
    header = "| 要素 | σ_max [MPa] | σ_allow [MPa] | 検定比 | Vy_max [N] | δ [mm] | M_hand [N·m] | δ_hand [mm] |"
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in data["purlin_summary"]:
        lines.append(
            f"| {row['id']} | {row['max_stress_mpa']:.2f} | {row['allowable_bending_mpa']:.1f} "
            f"| {row['stress_ratio']:.4f} | {row['vy_max_n']:.1f} | {row['deflection_mm']:.3f} "
            f"| {row['hand_moment_nm']:.1f} | {row['hand_deflection_mm']:.3f} |"
        )
    lines.append("")

    lines.append("### P3 桁の応力（STK500 φ48.6×t2.4）\n")
    lines.append("| 要素 | 最大応力 [MPa] | 許容応力 [MPa] | 検定比 | 軸力 [N] |")
    lines.append("|---|---|---|---|---|")
    for row in data["p3_summary"]:
        lines.append(
            f"| {row['id']} | {row['max_stress_mpa']:.2f} | {row['allowable_bending_mpa']:.1f} "
            f"| {row['stress_ratio']:.4f} | {row['axial_force_n']:.1f} |"
        )
    lines.append("")

    lines.append("### クランプ滑り照査（支柱ローカル軸：N=軸力, Vy/Vz=せん断）\n")
    lines.append("| 支柱 | P3 節点 | N [N] | Vy [N] | Vz [N] | 伝達力 [N] | 許容 [N] | 安全率 | 合否 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in data["clamp_checks"]:
        passed_str = "OK" if row["passed"] else "NG"
        lines.append(
            f"| {row['leg_id']} | {row['node_id']} | {row['n_n']} | {row['vy_n']} | {row['vz_n']} "
            f"| {row['demand_n']} | {row['capacity_n']} | {row['sf']} | {passed_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_reports(
    output_md: str | os.PathLike[str] | None = None,
    output_json: str | os.PathLike[str] | None = None,
) -> dict:
    """case1/case2 を解析し、Markdown / JSON レポートを保存する。"""
    results = {"case1": run_phase1_analysis("case1"), "case2": run_phase1_analysis("case2")}

    lines = ["# Phase1 架台 CAE 検証レポート", ""]
    for case, data in results.items():
        lines.append(_markdown_report(data))

    md_text = "\n".join(lines)
    if output_md is not None:
        Path(output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(output_md).write_text(md_text, encoding="utf-8")

    if output_json is not None:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return results


if __name__ == "__main__":
    generate_reports(
        output_md="artifacts/phase1_report.md",
        output_json="artifacts/phase1_report.json",
    )
