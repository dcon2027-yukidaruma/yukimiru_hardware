"""破壊モード照査エンジン。"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from cae.models import AnalysisResult, BeamElement, FrameModel


class MemberAllowables(BaseModel):
    """部材の許容値。"""

    allowable_bending_stress_pa: float = Field(..., gt=0, description="許容曲げ応力 [Pa]")
    allowable_axial_stress_pa: float = Field(..., gt=0, description="許容軸方向応力 [Pa]")
    allowable_shear_stress_pa: float = Field(..., gt=0, description="許容せん断応力 [Pa]")


class JointAllowables(BaseModel):
    """接合部（クランプ）の許容値。"""

    allowable_slip_force_n: float = Field(..., gt=0, description="許容滑り荷重 [N]")


class FoundationAllowables(BaseModel):
    """基礎・支持部の許容値。"""

    friction_coefficient: float = Field(..., gt=0, description="摩擦係数")
    anchor_pullout_force_n: float = Field(..., gt=0, description="アンカー許容引き抜き力 [N]")


class SafetyCheckResult(BaseModel):
    """照査結果。"""

    mode: str = Field(..., description="照査モード名")
    target_id: str = Field(..., description="照査対象ID")
    passed: bool = Field(..., description="合否")
    safety_factor: float = Field(..., description="安全率 SF = 許容値 / 作用値")
    demand: float = Field(..., description="作用値")
    capacity: float = Field(..., description="許容値・耐力")
    unit: str = Field(..., description="単位")
    detail: str = Field(default="", description="補足")


def _rotation_matrix_from_element(element: BeamElement, coords: dict[str, np.ndarray]) -> np.ndarray:
    """要素の局所→全体回転行列を再構成する。"""
    from cae.solver import _rotation_matrix

    xi = coords[element.node_i_id]
    xj = coords[element.node_j_id]
    dx = xj - xi
    length_m = float(np.linalg.norm(dx))
    e_x = dx / length_m
    return _rotation_matrix(e_x, element.roll_rad)


def check_member_stress(
    element_id: str,
    max_stress_pa: float,
    allowables: MemberAllowables,
) -> SafetyCheckResult:
    """曲げ・軸合成応力照査。"""
    capacity = min(allowables.allowable_bending_stress_pa, allowables.allowable_axial_stress_pa)
    sf = capacity / max_stress_pa if max_stress_pa > 0.0 else float("inf")
    return SafetyCheckResult(
        mode="member_stress",
        target_id=element_id,
        passed=sf >= 1.0,
        safety_factor=sf,
        demand=max_stress_pa,
        capacity=capacity,
        unit="Pa",
        detail="合成法線応力と許容応力度の比",
    )


def check_euler_buckling(
    element_id: str,
    element: BeamElement,
    length_m: float,
    axial_force_n: float,
    effective_length_factor: float = 1.0,
) -> SafetyCheckResult:
    """オイラー座屈照査。圧縮部材（axial_force_n < 0）のみ実施。"""
    if axial_force_n >= 0.0:
        return SafetyCheckResult(
            mode="euler_buckling",
            target_id=element_id,
            passed=True,
            safety_factor=float("inf"),
            demand=0.0,
            capacity=float("inf"),
            unit="N",
            detail="引張部材のため座屈照査対象外",
        )

    E = element.material.youngs_modulus_pa
    I_min = min(
        element.section.moment_of_inertia_y_m4,
        element.section.moment_of_inertia_z_m4,
    )
    kL = effective_length_factor * length_m
    p_cr = (math.pi**2 * E * I_min) / (kL**2)
    sf = p_cr / abs(axial_force_n)
    return SafetyCheckResult(
        mode="euler_buckling",
        target_id=element_id,
        passed=sf >= 1.0,
        safety_factor=sf,
        demand=abs(axial_force_n),
        capacity=p_cr,
        unit="N",
        detail=f"P_cr = π² E I_min / (KL)², K={effective_length_factor}",
    )


def check_rectangular_shear(
    element_id: str,
    element: BeamElement,
    shear_force_n: float,
    allowables: MemberAllowables,
) -> SafetyCheckResult:
    """矩形断面の最大せん断応力照査（τ_max = 1.5 V / A）。"""
    if element.section.shape != "rectangular":
        return SafetyCheckResult(
            mode="rectangular_shear",
            target_id=element_id,
            passed=True,
            safety_factor=float("inf"),
            demand=0.0,
            capacity=0.0,
            unit="Pa",
            detail="矩形断面以外は対象外",
        )

    A = element.section.area_m2
    tau_max = 1.5 * abs(shear_force_n) / A
    sf = allowables.allowable_shear_stress_pa / tau_max if tau_max > 0.0 else float("inf")
    return SafetyCheckResult(
        mode="rectangular_shear",
        target_id=element_id,
        passed=sf >= 1.0,
        safety_factor=sf,
        demand=tau_max,
        capacity=allowables.allowable_shear_stress_pa,
        unit="Pa",
        detail="τ_max = 1.5 V / A",
    )


def _node_coordinates(model: FrameModel) -> dict[str, np.ndarray]:
    return {n.id: n.coordinates() for n in model.nodes}


def check_clamp_slip(
    model: FrameModel,
    result: AnalysisResult,
    allowables: JointAllowables,
) -> list[SafetyCheckResult]:
    """各接合節点のクランプ滑り照査。

    接合節点に作用する部材端部力の合力（全体座標、Z 成分を含む）を
    滑り方向のせん断力として求める。
    """
    coords = _node_coordinates(model)
    elem_by_node: dict[str, list[tuple[BeamElement, Literal["i", "j"]]]] = {
        n.id: [] for n in model.nodes
    }
    for elem in model.elements:
        elem_by_node[elem.node_i_id].append((elem, "i"))
        elem_by_node[elem.node_j_id].append((elem, "j"))

    results: list[SafetyCheckResult] = []
    for node_id, items in elem_by_node.items():
        if len(items) < 2:
            continue
        shear_sum = np.zeros(3, dtype=float)
        for elem, end in items:
            ef = result.element_forces[elem.id]
            f_local = np.array(ef.node_i if end == "i" else ef.node_j, dtype=float)
            # f_local は節点が要素に作用する力としての符号 → 節点に作用する力は符号反転
            force_on_node_local = -f_local
            lambda_mat = _rotation_matrix_from_element(elem, coords)
            force_on_node_global = lambda_mat.T @ force_on_node_local[:3]
            shear_sum += force_on_node_global

        shear_resultant = float(np.linalg.norm(shear_sum))
        sf = allowables.allowable_slip_force_n / shear_resultant if shear_resultant > 0.0 else float("inf")
        results.append(
            SafetyCheckResult(
                mode="clamp_slip",
                target_id=node_id,
                passed=sf >= 1.0,
                safety_factor=sf,
                demand=shear_resultant,
                capacity=allowables.allowable_slip_force_n,
                unit="N",
                detail="接合節点の3成分せん断力合力",
            )
        )
    return results


def _global_external_force_and_moment(model: FrameModel) -> tuple[np.ndarray, np.ndarray]:
    """節点荷重と分布荷重から全体座標系の合力と原点まわりの合力モーメントを求める。"""
    coords = _node_coordinates(model)
    ext_force = np.zeros(3, dtype=float)
    ext_moment = np.zeros(3, dtype=float)

    for nl in model.nodal_loads:
        f = np.array([nl.fx_n, nl.fy_n, nl.fz_n], dtype=float)
        m = np.array([nl.mx_nm, nl.my_nm, nl.mz_nm], dtype=float)
        r = coords[nl.node_id]
        ext_force += f
        ext_moment += m + np.cross(r, f)

    for dl in model.distributed_loads:
        for elem in model.elements:
            if elem.id != dl.element_id:
                continue
            r_i = coords[elem.node_i_id]
            r_j = coords[elem.node_j_id]
            L = float(np.linalg.norm(r_j - r_i))
            q_vec = np.array([dl.qx_n_m, dl.qy_n_m, dl.qz_n_m], dtype=float)
            if dl.coordinate_system == "local":
                lambda_mat = _rotation_matrix_from_element(elem, coords)
                q_vec = lambda_mat.T @ q_vec
            f_res = q_vec * L
            r_c = (r_i + r_j) / 2.0
            ext_force += f_res
            ext_moment += np.cross(r_c, f_res) + dl.tx_nm_m * L * (r_j - r_i) / L
            break

    return ext_force, ext_moment


def check_global_stability(
    model: FrameModel,
    result: AnalysisResult,
    allowables: FoundationAllowables,
) -> list[SafetyCheckResult]:
    """架台全体の転倒・水平滑動・アンカー引き抜き照査（静力学ベース）。"""
    coords = _node_coordinates(model)
    support_reactions: list[tuple[str, np.ndarray, np.ndarray]] = []
    for bc in model.boundary_conditions:
        r = coords[bc.node_id]
        react = np.array(result.reactions[bc.node_id], dtype=float)
        support_reactions.append((bc.node_id, r, react))

    ext_force, ext_moment = _global_external_force_and_moment(model)

    # 水平滑動: 水平外力に対する摩擦抵抗力
    horizontal = float(np.linalg.norm(ext_force[:2]))
    # 支点反力（上向きを正）の大きさ = 基礎に押し付ける鉛直下向き力
    foundation_downward = sum(max(0.0, float(react[2])) for _node_id, _r, react in support_reactions)
    friction_capacity = allowables.friction_coefficient * foundation_downward
    sf_slide = friction_capacity / horizontal if horizontal > 0.0 else float("inf")

    # 転倒: 各支点を回転軸候補とし、最小安全率を採用する
    sf_overturn = float("inf")
    overturning_demand = 0.0
    stabilizing_capacity = 0.0
    if len(support_reactions) >= 1:
        for pivot_id, pivot_r, _pivot_react in support_reactions:
            # 回転軸は支点を通る水平軸（x 軸・y 軸）
            for axis in (0, 1):
                # 外力モーメントの当該軸成分
                overturning = abs(float(ext_moment[axis] - np.cross(pivot_r, ext_force)[axis]))
                # 他の支点の鉛直反力による安定モーメント
                stabilizing = 0.0
                for node_id, r, react in support_reactions:
                    if node_id == pivot_id:
                        continue
                    arm = r - pivot_r
                    vertical_react = float(react[2])
                    if axis == 0:
                        stabilizing += abs(vertical_react * arm[1])
                    else:
                        stabilizing += abs(vertical_react * arm[0])
                if overturning > 1.0e-12:
                    sf = stabilizing / overturning
                    # 数値誤差で 1.0 付近が 0.999... になるのを防ぐ
                    if abs(sf - 1.0) < 1.0e-12:
                        sf = 1.0
                    if sf < sf_overturn:
                        sf_overturn = sf
                        overturning_demand = overturning
                        stabilizing_capacity = stabilizing

    anchor_results: list[SafetyCheckResult] = []
    for node_id, _r, react in support_reactions:
        # 引き抜き: 支点反力が下向き（-Z）のとき、アンカーに引き抜き力が作用
        pullout = max(0.0, -float(react[2]))
        sf_pull = allowables.anchor_pullout_force_n / pullout if pullout > 0.0 else float("inf")
        anchor_results.append(
            SafetyCheckResult(
                mode="anchor_pullout",
                target_id=node_id,
                passed=sf_pull >= 1.0,
                safety_factor=sf_pull,
                demand=pullout,
                capacity=allowables.anchor_pullout_force_n,
                unit="N",
                detail="支点の鉛直反力（上向きを引き抜き力として評価）",
            )
        )

    return [
        SafetyCheckResult(
            mode="horizontal_sliding",
            target_id="global",
            passed=sf_slide >= 1.0,
            safety_factor=sf_slide,
            demand=horizontal,
            capacity=friction_capacity,
            unit="N",
            detail="μ Σ max(0, -Rz) / √(Fx² + Fy²)",
        ),
        SafetyCheckResult(
            mode="overturning",
            target_id="global",
            passed=sf_overturn >= 1.0,
            safety_factor=sf_overturn,
            demand=overturning_demand,
            capacity=stabilizing_capacity,
            unit="N·m",
            detail="支点周りの転倒モーメントと安定モーメントの比（最小値）",
        ),
        *anchor_results,
    ]
