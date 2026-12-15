"""端解放、斜面荷重変換、破壊モード照査のテスト。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from cae.checks import (
    FoundationAllowables,
    JointAllowables,
    MemberAllowables,
    check_clamp_slip,
    check_euler_buckling,
    check_global_stability,
    check_member_stress,
    check_rectangular_shear,
)
from cae.loads import snow_load_to_distributed
from cae.models import (
    BeamElement,
    BoundaryCondition,
    FrameModel,
    Material,
    NodalLoad,
    Node,
    Section,
)
from cae.solver import solve_frame

RTOL = 1.0e-10
ATOL = 1.0e-10


def _rect_section(iy_scale: float = 1.0) -> Section:
    b = 0.10
    h = 0.20
    area = b * h
    iy = (b * h**3) / 12.0 * iy_scale
    iz = (h * b**3) / 12.0
    j = (b * h * (b**2 + h**2)) / 12.0
    return Section(
        id="rect",
        shape="rectangular",
        area_m2=area,
        moment_of_inertia_y_m4=iy,
        moment_of_inertia_z_m4=iz,
        torsional_constant_m4=j,
        section_modulus_y_m3=iy / (h / 2.0),
        section_modulus_z_m3=iz / (b / 2.0),
    )


def _steel() -> Material:
    return Material(id="steel", youngs_modulus_pa=2.0e11, shear_modulus_pa=7.92e10)


def _node(id_: str, coords: np.ndarray) -> Node:
    return Node(id=id_, x_m=float(coords[0]), y_m=float(coords[1]), z_m=float(coords[2]))


def _clamped_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)


def _pinned_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True)


# ---------------------------------------------------------------------------
# 端解放（ピン接合）
# ---------------------------------------------------------------------------
def test_simply_supported_with_pinned_boundary_conditions() -> None:
    """支点をピン支持（境界条件）とした単純支持梁。"""
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("left", np.zeros(3)),
        _node("center", np.array([L / 2.0, 0.0, 0.0])),
        _node("right", np.array([L, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="b0", node_i_id="left", node_j_id="center", material=mat, section=sec),
        BeamElement(id="b1", node_i_id="center", node_j_id="right", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="right", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="center", fy_n=-P)]})
    result = solve_frame(loaded)

    delta_theory = P * L**3 / (48.0 * mat.youngs_modulus_pa * sec.moment_of_inertia_y_m4)
    delta = -float(result.displacements["center"][1])
    assert abs(delta - delta_theory) < ATOL * max(1.0, delta_theory)

    # 端モーメントは 0
    for elem_id, end in [("b0", "node_i"), ("b1", "node_j")]:
        mz = float(getattr(result.element_forces[elem_id], end)[5])
        assert abs(mz) < ATOL * max(1.0, P * L / 4.0)


def test_beam_with_end_releases_and_center_support() -> None:
    """外側端を端解放した2要素単純支持梁。中央集中荷重の解析解を検証。"""
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("A", np.array([0.0, 0.0, 0.0])),
        _node("B", np.array([L / 2.0, 0.0, 0.0])),
        _node("C", np.array([L, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(
            id="AB",
            node_i_id="A",
            node_j_id="B",
            material=mat,
            section=sec,
            release_start_my=True,
        ),
        BeamElement(
            id="BC",
            node_i_id="B",
            node_j_id="C",
            material=mat,
            section=sec,
            release_end_my=True,
        ),
    ]
    bcs = [
        BoundaryCondition(node_id="A", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="C", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="B", fy_n=-P)]})
    result = solve_frame(loaded)

    delta_theory = P * L**3 / (48.0 * mat.youngs_modulus_pa * sec.moment_of_inertia_y_m4)
    delta = -float(result.displacements["B"][1])
    assert abs(delta - delta_theory) < ATOL * max(1.0, delta_theory)

    # 端モーメントは 0
    assert abs(float(result.element_forces["AB"].node_i[4])) < ATOL * max(1.0, P * L / 4.0)
    assert abs(float(result.element_forces["BC"].node_j[4])) < ATOL * max(1.0, P * L / 4.0)


# ---------------------------------------------------------------------------
# 斜面荷重変換
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("slope_deg", [0.0, 32.0, 45.0])
def test_snow_load_vertical_equilibrium(slope_deg) -> None:
    """水平投影面上の積雪荷重を変換したとき、鉛直合力が保存されることを確認。"""
    snow = 2000.0
    width = 1.5
    slope_rad = math.radians(slope_deg)
    q = snow_load_to_distributed(snow, slope_rad, width)

    # 鉛直成分: qx * sin + qz * cos（下向きを正）
    vertical_per_length = -(q[0] * math.sin(slope_rad) + q[2] * math.cos(slope_rad))
    expected = snow * width * math.cos(slope_rad)
    assert abs(vertical_per_length - expected) < ATOL * max(1.0, expected)


def test_snow_load_fault_injection_sign_error() -> None:
    """符号を誤れば鉛直合力が保存されなくなりテストが失敗することを確認。"""
    snow = 2000.0
    width = 1.5
    slope_rad = math.radians(32.0)
    q = snow_load_to_distributed(snow, slope_rad, width)

    # 意図的な符号反転（故障注入例）
    q_bad = q.copy()
    q_bad[0] *= -1.0
    vertical_per_length = -(q_bad[0] * math.sin(slope_rad) + q_bad[2] * math.cos(slope_rad))
    expected = snow * width * math.cos(slope_rad)
    assert abs(vertical_per_length - expected) > 1.0e-6 * max(1.0, expected)


def test_snow_load_fault_injection_cos_squared() -> None:
    """法線成分の cos² を cos¹ に誤れば鉛直合力が保存されなくなる。"""
    snow = 2000.0
    width = 1.5
    slope_rad = math.radians(32.0)
    c = math.cos(slope_rad)
    s = math.sin(slope_rad)
    qz_bad = -snow * width * c  # 誤り: cos² ではなく cos
    qx = -snow * width * c * s
    vertical_per_length = -(qx * s + qz_bad * c)
    expected = snow * width * c
    assert abs(vertical_per_length - expected) > 1.0e-6 * max(1.0, expected)


# ---------------------------------------------------------------------------
# 破壊モード照査
# ---------------------------------------------------------------------------
def test_member_stress_check() -> None:
    result = check_member_stress(
        "beam",
        max_stress_pa=150.0e6,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=235.0e6,
            allowable_axial_stress_pa=235.0e6,
            allowable_shear_stress_pa=135.0e6,
        ),
    )
    assert result.passed
    assert abs(result.safety_factor - 235.0 / 150.0) < 1.0e-9


def test_member_stress_check_transverse_y_load() -> None:
    """checks.py の check_member_stress が横荷重（y 方向）で生成された応力を正しく判定する。"""
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("left", np.zeros(3)),
        _node("center", np.array([L / 2.0, 0.0, 0.0])),
        _node("right", np.array([L, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="b0", node_i_id="left", node_j_id="center", material=mat, section=sec),
        BeamElement(id="b1", node_i_id="center", node_j_id="right", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="right", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="center", fy_n=-P)]})
    result = solve_frame(loaded)

    sigma_max = max(result.element_max_stress_pa.values())
    sigma_theory = P * L / (4.0 * sec.section_modulus_y_m3)
    assert abs(sigma_max - sigma_theory) < ATOL * max(1.0, sigma_theory)

    check = check_member_stress(
        "transverse",
        sigma_max,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=sigma_max,
            allowable_axial_stress_pa=sigma_max,
            allowable_shear_stress_pa=135.0e6,
        ),
    )
    assert check.passed
    assert abs(check.safety_factor - 1.0) < RTOL


def test_member_stress_check_fail() -> None:
    result = check_member_stress(
        "beam",
        max_stress_pa=300.0e6,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=235.0e6,
            allowable_axial_stress_pa=235.0e6,
            allowable_shear_stress_pa=135.0e6,
        ),
    )
    assert not result.passed


def test_euler_buckling_compression() -> None:
    sec = _rect_section()
    mat = _steel()
    elem = BeamElement(id="col", node_i_id="a", node_j_id="b", material=mat, section=sec)
    L = 3.0
    I_min = min(sec.moment_of_inertia_y_m4, sec.moment_of_inertia_z_m4)
    p_cr = math.pi**2 * mat.youngs_modulus_pa * I_min / L**2
    N = -0.5 * p_cr
    result = check_euler_buckling("col", elem, L, N, effective_length_factor=1.0)
    assert result.passed
    assert abs(result.safety_factor - 2.0) < RTOL


def test_euler_buckling_tension_ignored() -> None:
    sec = _rect_section()
    mat = _steel()
    elem = BeamElement(id="col", node_i_id="a", node_j_id="b", material=mat, section=sec)
    result = check_euler_buckling("col", elem, 3.0, 1000.0)
    assert result.passed
    assert result.safety_factor == float("inf")


def test_rectangular_shear_check() -> None:
    sec = _rect_section()
    mat = _steel()
    elem = BeamElement(id="beam", node_i_id="a", node_j_id="b", material=mat, section=sec)
    V = 10000.0
    tau_max = 1.5 * V / sec.area_m2
    result = check_rectangular_shear(
        "beam",
        elem,
        V,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=235.0e6,
            allowable_axial_stress_pa=235.0e6,
            allowable_shear_stress_pa=tau_max,
        ),
    )
    assert result.passed
    assert abs(result.safety_factor - 1.0) < RTOL


def test_clamp_slip_check() -> None:
    """左右対称の2柱ラーメン。水平荷重で接合部にせん断が生じ、滑り照査を検証。"""
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("L0", np.array([0.0, 0.0, 0.0])),
        _node("L1", np.array([0.0, 0.0, 2.0])),
        _node("R1", np.array([3.0, 0.0, 2.0])),
        _node("R0", np.array([3.0, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="colL", node_i_id="L0", node_j_id="L1", material=mat, section=sec),
        BeamElement(id="beam", node_i_id="L1", node_j_id="R1", material=mat, section=sec),
        BeamElement(id="colR", node_i_id="R1", node_j_id="R0", material=mat, section=sec),
    ]
    bcs = [_clamped_bc("L0"), _clamped_bc("R0")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="L1", fx_n=5000.0)]})
    result = solve_frame(loaded)

    allowables = JointAllowables(allowable_slip_force_n=1.0e6)
    slip_results = check_clamp_slip(model, result, allowables)
    for r in slip_results:
        assert r.passed


def test_end_release_preserves_mechanism_detection() -> None:
    """端解放しても、軸方向の剛体モードなど本物のメカニズムは例外となる。"""
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("a", np.array([0.0, 0.0, 0.0])),
        _node("b", np.array([2.0, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(
            id="beam",
            node_i_id="a",
            node_j_id="b",
            material=mat,
            section=sec,
            release_start_my=True,
            release_start_mz=True,
            release_end_my=True,
            release_end_mz=True,
        )
    ]
    # y/z 移動は両端で拘束するが、x 移動は一切拘束しない→軸方向剛体モード
    bcs = [
        BoundaryCondition(node_id="a", uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="b", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="b", fx_n=100.0)]})
    with pytest.raises(np.linalg.LinAlgError):
        solve_frame(loaded)


def test_global_stability_check() -> None:
    """対称単純支持梁の反力から滑動・転倒・引き抜き照査を検証。"""
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("left", np.zeros(3)),
        _node("center", np.array([L / 2.0, 0.0, 0.0])),
        _node("right", np.array([L, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="b0", node_i_id="left", node_j_id="center", material=mat, section=sec),
        BeamElement(id="b1", node_i_id="center", node_j_id="right", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="right", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="center", fz_n=-P)]})
    result = solve_frame(loaded)

    allowables = FoundationAllowables(friction_coefficient=0.5, anchor_pullout_force_n=1.0e6)
    stability = check_global_stability(model, result, allowables)
    for r in stability:
        assert r.passed
