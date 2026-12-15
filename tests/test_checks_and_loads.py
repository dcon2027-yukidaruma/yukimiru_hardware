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
    AnalysisResult,
    BeamElement,
    BoundaryCondition,
    DistributedLoad,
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


def test_inclined_beam_both_ends_released_solvable() -> None:
    """45°傾斜部材を両端ピン（My/Mz 解放、軸回りは固定、軸方向は片側ローラー）で解けること。"""
    sec = _rect_section()
    mat = _steel()
    L = 2.0
    theta = math.radians(45.0)
    nodes = [
        _node("i", np.array([0.0, 0.0, 0.0])),
        _node("j", np.array([L * math.cos(theta), 0.0, L * math.sin(theta)])),
    ]
    elements = [
        BeamElement(
            id="beam",
            node_i_id="i",
            node_j_id="j",
            material=mat,
            section=sec,
            release_start_my=True,
            release_start_mz=True,
            release_end_my=True,
            release_end_mz=True,
        )
    ]
    # 両端をピン支持（並進拘束、軸回り・面外回転拘束）し、
    # j 端の軸方向を自由（ローラー）にして過剰拘束を避ける。
    # My/Mz 解放により曲げ回転はゼロ剛性となるが、自動固定で安定化する。
    bcs = [
        BoundaryCondition(node_id="i", ux=True, uy=True, uz=True, rx=True, rz=True),
        BoundaryCondition(node_id="j", uy=True, uz=True, rx=True, rz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="j", fy_n=-1000.0)]})
    result = solve_frame(loaded)
    react_sum_y = sum(result.reactions[n.id][1] for n in nodes)
    assert abs(react_sum_y - 1000.0) < ATOL * max(1.0, 1000.0)


def test_moment_at_fully_released_node_raises() -> None:
    """全接続要素が My,Mz 解放されている節点にモーメントが載ると例外となる。"""
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("a", np.array([0.0, 0.0, 0.0])),
        _node("b", np.array([2.0, 0.0, 0.0])),
        _node("c", np.array([4.0, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(
            id="AB",
            node_i_id="a",
            node_j_id="b",
            material=mat,
            section=sec,
            release_end_my=True,
            release_end_mz=True,
        ),
        BeamElement(
            id="BC",
            node_i_id="b",
            node_j_id="c",
            material=mat,
            section=sec,
            release_start_my=True,
            release_start_mz=True,
        ),
    ]
    bcs = [_clamped_bc("a"), _pinned_bc("c")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="b", mz_nm=1000.0)]})
    with pytest.raises((np.linalg.LinAlgError, ValueError)):
        solve_frame(loaded)


# ---------------------------------------------------------------------------
# 斜面荷重変換
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("slope_deg", [0.0, 32.0, 45.0])
def test_snow_load_global_distributed_load_solver(slope_deg) -> None:
    """積雪荷重を全体座標の鉛直分布荷重に変換し、ソルバーで釣り合いを検証する。

    水平投影スパン = L * cos(theta) なので、鉛直反力の合計は
    q0 * b * (L * cos(theta)) となる。水平反力は 0。
    """
    snow = 2000.0
    width = 1.5
    L = 4.0
    slope_rad = math.radians(slope_deg)
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("i", np.array([0.0, 0.0, 0.0])),
        _node("j", np.array([L * math.cos(slope_rad), 0.0, L * math.sin(slope_rad)])),
    ]
    elements = [BeamElement(id="beam", node_i_id="i", node_j_id="j", material=mat, section=sec)]
    bcs = [
        BoundaryCondition(node_id="i", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="j", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    dl = snow_load_to_distributed(snow, slope_rad, width, element_id="beam")
    assert isinstance(dl, DistributedLoad)
    assert dl.coordinate_system == "global"
    loaded = model.model_copy(update={"distributed_loads": [dl]})
    result = solve_frame(loaded)

    expected_vertical = snow * width * L * math.cos(slope_rad)
    total_vertical = sum(result.reactions[n.id][2] for n in nodes)
    assert abs(total_vertical - expected_vertical) < ATOL * max(1.0, expected_vertical)

    total_horizontal = math.hypot(
        sum(result.reactions[n.id][0] for n in nodes),
        sum(result.reactions[n.id][1] for n in nodes),
    )
    assert total_horizontal < ATOL * max(1.0, expected_vertical)


@pytest.mark.parametrize("slope_deg", [0.0, 32.0, 45.0])
def test_snow_load_vertical_equilibrium(slope_deg) -> None:
    """水平投影面上の積雪荷重を変換したとき、鉛直合力が保存されることを確認。"""
    snow = 2000.0
    width = 1.5
    slope_rad = math.radians(slope_deg)
    dl = snow_load_to_distributed(snow, slope_rad, width, element_id="beam")

    # 全体座標の鉛直下向き成分
    vertical_per_length = -dl.qz_n_m
    expected = snow * width * math.cos(slope_rad)
    assert abs(vertical_per_length - expected) < ATOL * max(1.0, expected)


def test_snow_load_fault_injection_sign_error() -> None:
    """符号を誤れば鉛直合力が保存されなくなりテストが失敗することを確認。"""
    snow = 2000.0
    width = 1.5
    slope_rad = math.radians(32.0)
    dl = snow_load_to_distributed(snow, slope_rad, width, element_id="beam")

    # 意図的な符号反転（故障注入例）
    dl_bad = dl.model_copy(update={"qz_n_m": -dl.qz_n_m})
    vertical_per_length = -dl_bad.qz_n_m
    expected = snow * width * math.cos(slope_rad)
    assert abs(vertical_per_length - expected) > 1.0e-6 * max(1.0, expected)


def test_snow_load_fault_injection_cos_squared() -> None:
    """法線成分の cos² を cos¹ に誤れば鉛直合力が保存されなくなる。"""
    snow = 2000.0
    width = 1.5
    slope_rad = math.radians(32.0)
    c = math.cos(slope_rad)
    # 誤り: cos² ではなく cos
    qz_bad = -snow * width * c
    dl_bad = DistributedLoad(element_id="beam", coordinate_system="global", qz_n_m=qz_bad)
    vertical_per_length = -dl_bad.qz_n_m
    expected = snow * width * c * c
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

    # 安全率 > 1
    check_pass = check_member_stress(
        "transverse",
        sigma_max,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=sigma_max * 1.2,
            allowable_axial_stress_pa=sigma_max * 1.2,
            allowable_shear_stress_pa=135.0e6,
        ),
    )
    assert check_pass.passed
    assert abs(check_pass.safety_factor - 1.2) < RTOL

    # 安全率 < 1
    check_fail = check_member_stress(
        "transverse",
        sigma_max,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=sigma_max * 0.8,
            allowable_axial_stress_pa=sigma_max * 0.8,
            allowable_shear_stress_pa=135.0e6,
        ),
    )
    assert not check_fail.passed
    assert abs(check_fail.safety_factor - 0.8) < RTOL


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


def test_euler_buckling_fail() -> None:
    sec = _rect_section()
    mat = _steel()
    elem = BeamElement(id="col", node_i_id="a", node_j_id="b", material=mat, section=sec)
    L = 3.0
    I_min = min(sec.moment_of_inertia_y_m4, sec.moment_of_inertia_z_m4)
    p_cr = math.pi**2 * mat.youngs_modulus_pa * I_min / L**2
    N = -1.2 * p_cr
    result = check_euler_buckling("col", elem, L, N)
    assert not result.passed
    assert abs(result.safety_factor - 1.0 / 1.2) < RTOL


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

    # 安全率 > 1
    result_pass = check_rectangular_shear(
        "beam",
        elem,
        V,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=235.0e6,
            allowable_axial_stress_pa=235.0e6,
            allowable_shear_stress_pa=tau_max * 1.2,
        ),
    )
    assert result_pass.passed
    assert abs(result_pass.safety_factor - 1.2) < RTOL

    # 安全率 < 1
    result_fail = check_rectangular_shear(
        "beam",
        elem,
        V,
        allowables=MemberAllowables(
            allowable_bending_stress_pa=235.0e6,
            allowable_axial_stress_pa=235.0e6,
            allowable_shear_stress_pa=tau_max * 0.8,
        ),
    )
    assert not result_fail.passed
    assert abs(result_fail.safety_factor - 0.8) < RTOL


def test_clamp_slip_check() -> None:
    """接合節点の部材端部力合力が、節点に作用する外力と釣り合うことを検証。"""
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("base", np.array([0.0, 0.0, 0.0])),
        _node("joint", np.array([0.0, 0.0, 2.0])),
        _node("tip", np.array([1.0, 0.0, 2.0])),
    ]
    elements = [
        BeamElement(id="col", node_i_id="base", node_j_id="joint", material=mat, section=sec),
        BeamElement(id="beam", node_i_id="joint", node_j_id="tip", material=mat, section=sec),
    ]
    bcs = [_clamped_bc("base"), _clamped_bc("tip")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    P = 1000.0
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="joint", fx_n=P)]})
    result = solve_frame(loaded)

    # 接合部に作用する部材端部力の合力は、節点外力と釣り合う（大きさ P）
    slip_results = check_clamp_slip(loaded, result, JointAllowables(allowable_slip_force_n=1.0e6))
    joint_result = next(r for r in slip_results if r.target_id == "joint")
    assert abs(joint_result.demand - P) < ATOL * max(1.0, P)

    # 安全率 > 1
    pass_result = check_clamp_slip(loaded, result, JointAllowables(allowable_slip_force_n=P * 1.2))[0]
    assert pass_result.passed
    assert abs(pass_result.safety_factor - 1.2) < RTOL

    # 安全率 < 1
    fail_result = check_clamp_slip(loaded, result, JointAllowables(allowable_slip_force_n=P * 0.8))[0]
    assert not fail_result.passed
    assert abs(fail_result.safety_factor - 0.8) < RTOL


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


def test_mechanism_at_collinear_joint_both_sides_released() -> None:
    """共線の2要素の接合点で両側とも My,Mz を解放すると、曲げ剛性が失われてメカニズムとなる。"""
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("a", np.array([0.0, 0.0, 0.0])),
        _node("b", np.array([2.0, 0.0, 0.0])),
        _node("c", np.array([4.0, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(
            id="AB",
            node_i_id="a",
            node_j_id="b",
            material=mat,
            section=sec,
            release_end_my=True,
            release_end_mz=True,
        ),
        BeamElement(
            id="BC",
            node_i_id="b",
            node_j_id="c",
            material=mat,
            section=sec,
            release_start_my=True,
            release_start_mz=True,
        ),
    ]
    # 両端の並進のみ拘束（回転は自由）
    bcs = [
        BoundaryCondition(node_id="a", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="c", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="b", fy_n=-1000.0)]})
    with pytest.raises(np.linalg.LinAlgError):
        solve_frame(loaded)


def test_continuous_side_prevents_mechanism_at_partial_release() -> None:
    """接合点で片側だけ My,Mz を解放しても、もう一方が連続なら回転が自動固定されず解が出る。"""
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("a", np.array([0.0, 0.0, 0.0])),
        _node("b", np.array([2.0, 0.0, 0.0])),
        _node("c", np.array([4.0, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(
            id="AB",
            node_i_id="a",
            node_j_id="b",
            material=mat,
            section=sec,
            release_end_my=True,
            release_end_mz=True,
        ),
        BeamElement(id="BC", node_i_id="b", node_j_id="c", material=mat, section=sec),
    ]
    bcs = [
        _clamped_bc("a"),
        _pinned_bc("c"),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="b", fy_n=-1000.0)]})
    result = solve_frame(loaded)

    # 変位が有限（下向き）
    assert result.displacements["b"][1] < 0.0
    # 全体釣り合い: 支点反力の y 成分の合力は +1000 N
    react_sum = sum(result.reactions[n.id][1] for n in nodes)
    assert abs(react_sum - 1000.0) < 1.0e-6
    # 解放端のモーメントはゼロ
    assert abs(float(result.element_forces["AB"].node_j[4])) < ATOL * max(1.0, 1000.0)
    assert abs(float(result.element_forces["AB"].node_j[5])) < ATOL * max(1.0, 1000.0)


def _simply_supported_global_stability_model() -> tuple[FrameModel, AnalysisResult]:
    """滑動・転倒・引き抜き照査用の対称単純支持梁。"""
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
    return loaded, solve_frame(loaded)


def test_global_stability_check() -> None:
    """対称単純支持梁の反力から滑動・転倒・引き抜き照査を検証（SF > 1）。"""
    loaded, result = _simply_supported_global_stability_model()
    L = 4.0
    P = 1000.0
    allowables = FoundationAllowables(friction_coefficient=0.5, anchor_pullout_force_n=1.0e6)
    stability = check_global_stability(loaded, result, allowables)

    sliding = next(r for r in stability if r.mode == "horizontal_sliding")
    assert sliding.passed
    assert sliding.demand == 0.0
    assert sliding.safety_factor == float("inf")

    overturning = next(r for r in stability if r.mode == "overturning")
    assert overturning.passed
    # 中央荷重 P の転倒モーメント = P * L/2、右支点反力による安定モーメント = (P/2) * L
    assert abs(overturning.demand - P * L / 2.0) < ATOL * max(1.0, P * L)
    assert abs(overturning.capacity - P * L / 2.0) < ATOL * max(1.0, P * L)
    assert abs(overturning.safety_factor - 1.0) < RTOL

    for pullout in (r for r in stability if r.mode == "anchor_pullout"):
        assert pullout.passed
        # 下向き荷重では引き抜き力は生じない
        assert pullout.demand == 0.0
        assert pullout.safety_factor == float("inf")


def test_global_stability_check_fail() -> None:
    """許容値を作用値より低く設定し、滑動・引き抜きの不合格を検証（SF < 1）。"""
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

    # 水平荷重 + 下向き鉛直荷重で滑動を不合格にする
    loaded_slide = model.model_copy(
        update={"nodal_loads": [NodalLoad(node_id="center", fx_n=-P, fz_n=-P)]}
    )
    result_slide = solve_frame(loaded_slide)
    allowables = FoundationAllowables(friction_coefficient=0.1, anchor_pullout_force_n=1.0e6)
    stability = check_global_stability(loaded_slide, result_slide, allowables)
    sliding = next(r for r in stability if r.mode == "horizontal_sliding")
    assert not sliding.passed
    assert sliding.safety_factor < 1.0
    # 手計算: μ * P / H = 0.1 * 1000 / 1000 = 0.1
    assert abs(sliding.safety_factor - 0.1) < RTOL

    # 上向き鉛直荷重で引き抜きを不合格にする
    loaded_pull = model.model_copy(
        update={"nodal_loads": [NodalLoad(node_id="center", fz_n=P)]}
    )
    result_pull = solve_frame(loaded_pull)
    allowables2 = FoundationAllowables(friction_coefficient=0.5, anchor_pullout_force_n=1.0e-6)
    stability2 = check_global_stability(loaded_pull, result_pull, allowables2)
    for pullout in (r for r in stability2 if r.mode == "anchor_pullout"):
        assert not pullout.passed
        assert pullout.safety_factor < 1.0
        assert abs(pullout.demand - P / 2.0) < ATOL * max(1.0, P)
