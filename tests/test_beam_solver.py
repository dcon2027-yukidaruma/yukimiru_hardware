"""1D空間梁ソルバーの解析解ベンチマークと物理的不変条件テスト。"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from cae.models import (
    BeamElement,
    BoundaryCondition,
    DistributedLoad,
    FrameModel,
    Material,
    NodalLoad,
    Node,
    Section,
)
from cae.solver import _internal_forces_at, solve_frame

RTOL = 1.0e-10
ATOL = 1.0e-10
EQ_TOL = 1.0e-10


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------
def _rect_section(iy_scale: float = 1.0) -> Section:
    """単位幅の矩形断面（Iy != Iz に調整可）。"""
    b = 0.10
    h = 0.20
    area = b * h
    iy = (b * h**3) / 12.0 * iy_scale
    iz = (h * b**3) / 12.0
    j = (b * h * (b**2 + h**2)) / 12.0  # 概略のねじり定数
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


def _circ_section() -> Section:
    """円形断面。"""
    d = 0.10
    r = d / 2.0
    area = math.pi * r * r
    i = math.pi * r**4 / 4.0
    j = math.pi * r**4 / 2.0
    z = i / r
    return Section(
        id="circ",
        shape="circular",
        area_m2=area,
        moment_of_inertia_y_m4=i,
        moment_of_inertia_z_m4=i,
        torsional_constant_m4=j,
        section_modulus_y_m3=z,
        section_modulus_z_m3=z,
    )


def _spec_circ_section() -> Section:
    """仕様 2-3-1 の I=1e-7 m⁴ 円形断面。"""
    i = 1.0e-7
    r = (4.0 * i / math.pi) ** 0.25
    area = math.pi * r * r
    j = 2.0 * i
    z = i / r
    return Section(
        id="circ_spec",
        shape="circular",
        area_m2=area,
        moment_of_inertia_y_m4=i,
        moment_of_inertia_z_m4=i,
        torsional_constant_m4=j,
        section_modulus_y_m3=z,
        section_modulus_z_m3=z,
    )


def _steel() -> Material:
    return Material(id="steel", youngs_modulus_pa=2.0e11, shear_modulus_pa=7.92e10)


def _spec_steel() -> Material:
    """仕様 2-3-1 の検算値用材料。"""
    return Material(id="steel_spec", youngs_modulus_pa=205.0e9, shear_modulus_pa=79.2e9)


def _square_section(side_m: float) -> Section:
    """正方形断面。"""
    area = side_m * side_m
    i = side_m**4 / 12.0
    j = (side_m**4) / 6.0  # 正方形のねじり定数（概算）
    z = i / (side_m / 2.0)
    return Section(
        id="square",
        shape="rectangular",
        area_m2=area,
        moment_of_inertia_y_m4=i,
        moment_of_inertia_z_m4=i,
        torsional_constant_m4=j,
        section_modulus_y_m3=z,
        section_modulus_z_m3=z,
    )


def _node(id_: str, coords: np.ndarray) -> Node:
    return Node(id=id_, x_m=float(coords[0]), y_m=float(coords[1]), z_m=float(coords[2]))


def _clamped_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)


def _pinned_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True)


def _rot_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues の回転公式。"""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _rotation_matrix_independent(e_x: np.ndarray, roll_rad: float) -> np.ndarray:
    """solver._rotation_matrix と独立に局所→全体回転行列を構築する。"""
    e_x = np.asarray(e_x, dtype=float)
    if abs(e_x[2]) > 1.0 - 1.0e-6:
        r = np.array([1.0, 0.0, 0.0])
    else:
        r = np.array([0.0, 0.0, 1.0])

    e_y = r - np.dot(r, e_x) * e_x
    norm = float(np.linalg.norm(e_y))
    if norm < 1.0e-12:
        r = np.array([1.0, 0.0, 0.0])
        e_y = r - np.dot(r, e_x) * e_x
        norm = float(np.linalg.norm(e_y))
    e_y /= norm

    e_z = np.cross(e_x, e_y)

    if abs(roll_rad) > 0.0:
        cy, sy = math.cos(roll_rad), math.sin(roll_rad)
        e_y_rot = cy * e_y + sy * e_z
        e_z_rot = -sy * e_y + cy * e_z
        e_y, e_z = e_y_rot, e_z_rot

    return np.vstack([e_x, e_y, e_z])


def _build_cantilever(
    length_m: float = 2.0,
    direction: np.ndarray | None = None,
    section: Section | None = None,
    roll_rad: float = 0.0,
) -> FrameModel:
    """原点から direction 方向に伸びる片持ち梁を作成する。"""
    if direction is None:
        direction = np.array([1.0, 0.0, 0.0])
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)

    sec = section if section is not None else _rect_section()
    mat = _steel()

    nodes = [
        _node("fixed", np.zeros(3)),
        _node("tip", length_m * direction),
    ]
    elements = [
        BeamElement(
            id="beam",
            node_i_id="fixed",
            node_j_id="tip",
            material=mat,
            section=sec,
            roll_rad=roll_rad,
        )
    ]
    bcs = [_clamped_bc("fixed")]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)


def _model_with_loads(
    model: FrameModel,
    nodal_loads: list[NodalLoad] | None = None,
    distributed_loads: list[DistributedLoad] | None = None,
) -> FrameModel:
    return FrameModel(
        nodes=model.nodes,
        elements=model.elements,
        boundary_conditions=model.boundary_conditions,
        nodal_loads=nodal_loads or [],
        distributed_loads=distributed_loads or [],
    )


def _node_coord(model: FrameModel, node_id: str) -> np.ndarray:
    for n in model.nodes:
        if n.id == node_id:
            return n.coordinates()
    raise KeyError(node_id)


def _relative_error(actual: float, expected: float) -> float:
    if abs(expected) < 1.0e-12:
        return abs(actual)
    return abs((actual - expected) / expected)


def _assert_cantilever_result(
    result,
    model: FrameModel,
    tip_id: str,
    load_vector: np.ndarray,
    length_m: float,
    material: Material,
) -> None:
    """片持ち梁先端のたわみ・たわみ角・反力を解析解と比較する（任意方向・Iy≠Iz対応）。"""
    E = material.youngs_modulus_pa
    elem = next(e for e in model.elements if e.node_i_id == "fixed" or e.node_j_id == tip_id or e.node_j_id == "fixed")

    r_fixed = _node_coord(model, "fixed")
    r_tip = _node_coord(model, tip_id)
    e_x = (r_tip - r_fixed) / length_m
    lam = _rotation_matrix_independent(e_x, elem.roll_rad)

    f_loc = lam @ load_vector
    qx, qy, qz = f_loc
    A = elem.section.area_m2
    Iy = elem.section.moment_of_inertia_y_m4
    Iz = elem.section.moment_of_inertia_z_m4

    u_loc = np.array([
        qx * length_m / (E * A),
        qy * length_m**3 / (3.0 * E * Iz),
        qz * length_m**3 / (3.0 * E * Iy),
    ])
    # 固定端から先端への座標を用いた解析解
    theta_loc = np.array([
        0.0,
        -qz * length_m**2 / (2.0 * E * Iy),
        qy * length_m**2 / (2.0 * E * Iz),
    ])

    disp_theory = lam.T @ u_loc
    rot_theory = lam.T @ theta_loc

    tip_disp = np.array(result.displacements[tip_id][:3])
    tip_rot = np.array(result.displacements[tip_id][3:])
    assert np.linalg.norm(tip_disp - disp_theory) < ATOL * max(1.0, np.linalg.norm(disp_theory))
    assert np.linalg.norm(tip_rot - rot_theory) < ATOL * max(1.0, np.linalg.norm(rot_theory))

    fixed_react_force = np.array(result.reactions["fixed"][:3])
    assert np.linalg.norm(fixed_react_force + load_vector) < ATOL * max(1.0, np.linalg.norm(load_vector))

    r_tip = _node_coord(model, tip_id)
    react_moment = np.array(result.reactions["fixed"][3:])
    moment_theory = -np.cross(r_tip, load_vector)
    assert np.linalg.norm(react_moment - moment_theory) < ATOL * max(1.0, np.linalg.norm(moment_theory))


def _check_global_equilibrium(model: FrameModel, result) -> None:
    """外力と支点反力の釣り合いを検証（分布荷重は合力・作用重心で集計）。

    モーメントは外接箱中心を原点に平行移動して評価する（仕様 1.7）。
    """
    coords = {n.id: n.coordinates() for n in model.nodes}
    all_coords = np.vstack(list(coords.values()))
    bbox_min = np.min(all_coords, axis=0)
    bbox_max = np.max(all_coords, axis=0)
    origin = (bbox_min + bbox_max) / 2.0
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    if bbox_diag < 1.0e-12:
        bbox_diag = 1.0

    def _moment_about_center(r: np.ndarray, f: np.ndarray, m: np.ndarray) -> np.ndarray:
        return m + np.cross(r - origin, f)

    f_ext = np.zeros(3, dtype=float)
    m_ext = np.zeros(3, dtype=float)

    for nl in model.nodal_loads:
        f = np.array([nl.fx_n, nl.fy_n, nl.fz_n], dtype=float)
        m = np.array([nl.mx_nm, nl.my_nm, nl.mz_nm], dtype=float)
        r = coords[nl.node_id]
        f_ext += f
        m_ext += _moment_about_center(r, f, m)

    for dl in model.distributed_loads:
        for e in model.elements:
            if e.id == dl.element_id:
                r_i = coords[e.node_i_id]
                r_j = coords[e.node_j_id]
                L = float(np.linalg.norm(r_j - r_i))
                e_x = (r_j - r_i) / L
                q_vec = np.array([dl.qx_n_m, dl.qy_n_m, dl.qz_n_m], dtype=float)
                f_res = q_vec * L
                r_c = (r_i + r_j) / 2.0
                f_ext += f_res
                m_ext += _moment_about_center(r_c, f_res, dl.tx_nm_m * L * e_x)
                break

    f_react = np.zeros(3, dtype=float)
    m_react = np.zeros(3, dtype=float)
    for bc in model.boundary_conditions:
        r = coords[bc.node_id]
        react = np.array(result.reactions[bc.node_id])
        f_react += react[:3]
        m_react += _moment_about_center(r, react[:3], react[3:])

    f_sum = f_ext + f_react
    m_sum = m_ext + m_react

    force_scale = max(1.0, float(np.linalg.norm(f_ext)))
    moment_scale = max(1.0, float(np.linalg.norm(m_ext)), force_scale * bbox_diag)

    assert np.linalg.norm(f_sum) < EQ_TOL * force_scale
    assert np.linalg.norm(m_sum) < EQ_TOL * moment_scale


def _check_K_symmetry_and_pd(model: FrameModel, result) -> None:
    """全体剛性マトリクスの対称性と縮約後の正定値性を確認する（仕様 1.7）。"""
    K = np.array(result.global_stiffness)
    norm_K = float(np.linalg.norm(K, ord=np.inf))
    if norm_K > 0.0:
        assert float(np.linalg.norm(K - K.T, ord=np.inf)) / norm_K < 1.0e-12
    else:
        assert float(np.linalg.norm(K - K.T, ord=np.inf)) < 1.0e-12

    node_index = model.node_index()
    fixed = np.zeros(K.shape[0], dtype=bool)
    for bc in model.boundary_conditions:
        base = node_index[bc.node_id] * 6
        for i, is_fixed in enumerate(bc.fixed_dofs()):
            if is_fixed:
                fixed[base + i] = True
    free = ~fixed
    K_ff = K[np.ix_(free, free)]
    diag = np.diag(K_ff)
    assert np.all(diag > 0.0)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(diag))
    Ks = D_inv_sqrt @ K_ff @ D_inv_sqrt
    eig_min = float(np.min(np.linalg.eigvalsh(Ks)))
    assert eig_min > 1.0e-13


def _check_residual(model: FrameModel, result) -> None:
    """縮約系の相対後退誤差を確認する（仕様 1.7）。"""
    K = np.array(result.global_stiffness)
    node_index = model.node_index()
    fixed = np.zeros(K.shape[0], dtype=bool)
    for bc in model.boundary_conditions:
        base = node_index[bc.node_id] * 6
        for i, is_fixed in enumerate(bc.fixed_dofs()):
            if is_fixed:
                fixed[base + i] = True
    free = ~fixed
    K_ff = K[np.ix_(free, free)]
    u = np.array([d for n in model.nodes for d in result.displacements[n.id]])
    u_f = u[free]

    F = np.zeros(K.shape[0], dtype=float)
    for nl in model.nodal_loads:
        base = node_index[nl.node_id] * 6
        F[base : base + 6] += nl.vector()

    from cae.solver import (
        _element_dofs,
        _equivalent_nodal_load_local,
        _rotation_matrix,
        _transformation_matrix,
    )

    for elem in model.elements:
        xi = _node_coord(model, elem.node_i_id)
        xj = _node_coord(model, elem.node_j_id)
        dx = xj - xi
        L = float(np.linalg.norm(dx))
        e_x = dx / L
        lam = _rotation_matrix(e_x, elem.roll_rad)
        T = _transformation_matrix(lam)
        dofs = _element_dofs(elem, node_index)
        for dl in model.distributed_loads:
            if dl.element_id == elem.id:
                q_vec = dl.vector()
                if dl.coordinate_system == "global":
                    q_local = np.zeros(4, dtype=float)
                    q_local[:3] = lam @ q_vec[:3]
                    q_local[3] = q_vec[3]
                else:
                    q_local = q_vec.copy()
                F[dofs] += T.T @ _equivalent_nodal_load_local(L, q_local)

    f_f = F[free]
    denom = np.linalg.norm(K_ff, ord=np.inf) * np.linalg.norm(u_f, ord=np.inf) + np.linalg.norm(f_f, ord=np.inf)
    if denom > 0.0:
        resid = float(np.linalg.norm(K_ff @ u_f - f_f, ord=np.inf) / denom)
        assert resid < 1.0e-12
        assert result.residual < 1.0e-12


# ---------------------------------------------------------------------------
# 片持ち梁・先端集中荷重
# ---------------------------------------------------------------------------
_DIR_Y30 = _rot_matrix(np.array([0.0, 1.0, 0.0]), 0.3) @ np.array([1.0, 0.0, 0.0])
_DIR_ARB = _rot_matrix(np.array([1.0, 1.0, 1.0]), 0.7) @ np.array([1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("direction", "load_vector", "section_factory"),
    [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1000.0, 0.0]), _rect_section),
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1000.0]), _rect_section),
        (_DIR_Y30, np.array([0.0, -1000.0, 0.0]), _circ_section),
        (_DIR_ARB, np.array([300.0, -500.0, 200.0]), _circ_section),
    ],
)
def test_cantilever_point_load(direction, load_vector, section_factory) -> None:
    L = 2.0
    sec = section_factory()
    model = _build_cantilever(length_m=L, direction=direction, section=sec)
    loaded = _model_with_loads(
        model,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=load_vector[0], fy_n=load_vector[1], fz_n=load_vector[2])],
    )
    result = solve_frame(loaded)

    _assert_cantilever_result(result, loaded, "tip", load_vector, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)
    _check_K_symmetry_and_pd(loaded, result)
    _check_residual(loaded, result)


def test_cantilever_negative_load() -> None:
    L = 1.5
    sec = _rect_section()
    model = _build_cantilever(length_m=L, section=sec)
    load = np.array([0.0, 800.0, 0.0])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=800.0)])
    result = solve_frame(loaded)
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)


def test_cantilever_iy_not_iz() -> None:
    L = 2.0
    sec = _rect_section(iy_scale=2.0)
    model = _build_cantilever(length_m=L, direction=np.array([1.0, 0.0, 0.0]), section=sec)
    load = np.array([0.0, -1000.0, 0.0])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-1000.0)])
    result = solve_frame(loaded)
    # 全局Y荷重は局所z軸方向に投影され、Iyを使う
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)


def test_cantilever_roll() -> None:
    L = 2.0
    sec = _rect_section(iy_scale=2.0)
    model = _build_cantilever(length_m=L, section=sec, roll_rad=math.pi / 2.0)
    load = np.array([0.0, -1000.0, 0.0])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-1000.0)])
    result = solve_frame(loaded)
    # roll=π/2 で局部y/zが入れ替わるため、全局Y荷重は局部y方向→Izを使う
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)


def test_cantilever_reversed_nodes() -> None:
    L = 2.0
    sec = _rect_section()
    mat = _steel()
    nodes = [
        _node("tip", np.array([-L, 0.0, 0.0])),
        _node("fixed", np.zeros(3)),
    ]
    elements = [BeamElement(id="beam", node_i_id="tip", node_j_id="fixed", material=mat, section=sec)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("fixed")])
    load = np.array([0.0, -1000.0, 0.0])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-1000.0)])
    result = solve_frame(loaded)
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)


def test_cantilever_vertical() -> None:
    L = 2.0
    sec = _rect_section()
    model = _build_cantilever(length_m=L, direction=np.array([0.0, 0.0, 1.0]), section=sec)
    load = np.array([1000.0, 0.0, 0.0])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fx_n=1000.0)])
    result = solve_frame(loaded)
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)


def test_cantilever_near_vertical() -> None:
    L = 2.0
    sec = _circ_section()
    direction = _rot_matrix(np.array([0.0, 1.0, 0.0]), 0.02) @ np.array([0.0, 0.0, 1.0])
    model = _build_cantilever(length_m=L, direction=direction, section=sec)
    load = np.array([0.0, 1000.0, 0.0])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=1000.0)])
    result = solve_frame(loaded)
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)
    _check_global_equilibrium(loaded, result)


# ---------------------------------------------------------------------------
# 片持ち梁・等分布荷重
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("direction", "section_factory"), [
    (np.array([1.0, 0.0, 0.0]), _rect_section),
    (np.array([1.0, 0.0, 0.0]), _circ_section),
])
def test_cantilever_uniform_load(direction, section_factory) -> None:
    L = 2.0
    sec = section_factory()
    mat = _steel()
    model = _build_cantilever(length_m=L, direction=direction, section=sec)
    q = -5000.0  # N/m, 全局-Y方向（下向き）
    loaded = _model_with_loads(
        model,
        distributed_loads=[DistributedLoad(element_id="beam", qy_n_m=q)],
    )
    result = solve_frame(loaded)

    # 先端たわみ：|w| L^4 / (8 EI_y)（全局-Y荷重は局部+z→Iy）
    tip_disp = np.array(result.displacements["tip"][:3])
    e_unit = np.array([0.0, -1.0, 0.0])
    delta = float(np.dot(tip_disp, e_unit))
    delta_theory = abs(q) * L**4 / (8.0 * mat.youngs_modulus_pa * sec.moment_of_inertia_y_m4)
    assert _relative_error(delta, delta_theory) < RTOL

    # 固定端曲げモーメント：|w| L^2 / 2（全局z方向正）
    react_moment = np.array(result.reactions["fixed"][3:])
    moment_theory = np.array([0.0, 0.0, abs(q) * L * L / 2.0])
    assert np.linalg.norm(react_moment - moment_theory) < ATOL * max(1.0, q * L * L)

    _check_global_equilibrium(loaded, result)
    _check_K_symmetry_and_pd(loaded, result)
    _check_residual(loaded, result)


# ---------------------------------------------------------------------------
# 両端単純支持梁
# ---------------------------------------------------------------------------
def _simply_supported_beam(length_m: float, num_elements: int, section: Section | None = None) -> FrameModel:
    sec = section if section is not None else _rect_section()
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([length_m * i / num_elements, 0.0, 0.0])) for i in range(num_elements + 1)]
    elements = [
        BeamElement(
            id=f"b{i}",
            node_i_id=f"n{i}",
            node_j_id=f"n{i+1}",
            material=mat,
            section=sec,
        )
        for i in range(num_elements)
    ]
    # 直線上の梁ではrxの剛体回転モードを拘束するため、左支点でrxも固定する
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc(f"n{num_elements}"),
    ]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)


@pytest.mark.parametrize("n", [2, 8])
def test_simply_supported_point_load(n) -> None:
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    model = _simply_supported_beam(L, n, section=sec)
    center_id = f"n{n // 2}"
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id=center_id, fy_n=-P)])
    result = solve_frame(loaded)

    center_disp = np.array(result.displacements[center_id][:3])
    delta = float(np.dot(center_disp, np.array([0.0, -1.0, 0.0])))
    delta_theory = P * L**3 / (48.0 * mat.youngs_modulus_pa * sec.moment_of_inertia_y_m4)
    assert _relative_error(delta, delta_theory) < RTOL

    # 中央曲げモーメントを反力から復元：M = |R_left| * L/2
    left_react = np.array(result.reactions["n0"][:3])
    R_left = abs(float(np.dot(left_react, np.array([0.0, 1.0, 0.0]))))
    moment_theory = P * L / 4.0
    assert _relative_error(R_left * L / 2.0, moment_theory) < RTOL

    _check_global_equilibrium(loaded, result)
    _check_residual(loaded, result)


@pytest.mark.parametrize("n", [2, 8])
def test_simply_supported_uniform_load(n) -> None:
    L = 4.0
    q = -2000.0  # N/m, 下向き
    sec = _rect_section()
    mat = _steel()
    model = _simply_supported_beam(L, n, section=sec)
    loaded = _model_with_loads(
        model,
        distributed_loads=[DistributedLoad(element_id=f"b{i}", qy_n_m=q) for i in range(n)],
    )
    result = solve_frame(loaded)

    center_id = f"n{n // 2}"
    center_disp = np.array(result.displacements[center_id][:3])
    delta = float(np.dot(center_disp, np.array([0.0, -1.0, 0.0])))
    delta_theory = 5.0 * abs(q) * L**4 / (384.0 * mat.youngs_modulus_pa * sec.moment_of_inertia_y_m4)
    assert _relative_error(delta, delta_theory) < RTOL

    # 中央曲げモーメント：|q| L^2 / 8
    left_react = np.array(result.reactions["n0"][:3])
    R_left = abs(float(np.dot(left_react, np.array([0.0, 1.0, 0.0]))))
    moment_theory = abs(q) * L * L / 8.0
    assert _relative_error(R_left * L / 2.0 - abs(q) * (L / 2.0) * (L / 2.0) / 2.0, moment_theory) < RTOL

    _check_global_equilibrium(loaded, result)
    _check_residual(loaded, result)



# ---------------------------------------------------------------------------
# 仕様 2-3-1 の検算値（テストに直接記載）
# ---------------------------------------------------------------------------
def test_spec_2_3_1_cantilever_point_load() -> None:
    """E=205e9, I=1e-7, L=2, P=1000 の片持ち梁。"""
    L = 2.0
    P = 1000.0
    sec = _spec_circ_section()
    mat = _spec_steel()
    nodes = [_node("fixed", np.zeros(3)), _node("tip", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="fixed", node_j_id="tip", material=mat, section=sec)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("fixed")])
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-P)])
    result = solve_frame(loaded)

    # たわみ = 0.13008130081300814 m
    delta = -float(result.displacements["tip"][1])
    assert _relative_error(delta, 0.13008130081300814) < RTOL

    # たわみ角 = 0.0975609756097561 rad（大きさ）
    theta = abs(float(result.displacements["tip"][5]))
    assert _relative_error(theta, 0.0975609756097561) < RTOL

    # 固定端モーメント = 2000 N·m
    react_mz = float(result.reactions["fixed"][5])
    assert _relative_error(react_mz, P * L) < RTOL

    _check_residual(loaded, result)


def test_spec_2_3_1_cantilever_uniform_load() -> None:
    """E=205e9, I=1e-7, L=2, w=1000 の片持ち梁。"""
    L = 2.0
    w = 1000.0
    sec = _spec_circ_section()
    mat = _spec_steel()
    nodes = [_node("fixed", np.zeros(3)), _node("tip", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="fixed", node_j_id="tip", material=mat, section=sec)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("fixed")])
    loaded = _model_with_loads(model, distributed_loads=[DistributedLoad(element_id="beam", qy_n_m=-w)])
    result = solve_frame(loaded)

    # たわみ = 0.0975609756097561 m
    delta = -float(result.displacements["tip"][1])
    assert _relative_error(delta, 0.0975609756097561) < RTOL

    _check_residual(loaded, result)


def test_spec_2_3_1_simply_supported_uniform_one_element() -> None:
    """1要素の等分布単純支持梁：端モーメント 0、最大応力 wL^2/(8W)。"""
    L = 2.0
    w = 1000.0
    sec = _spec_circ_section()
    mat = _spec_steel()
    nodes = [_node("n0", np.zeros(3)), _node("n1", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="n0", node_j_id="n1", material=mat, section=sec)]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="n1", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, distributed_loads=[DistributedLoad(element_id="beam", qy_n_m=-w)])
    result = solve_frame(loaded)

    # 端モーメントが 0
    mz_i = float(result.element_forces["beam"].node_i[5])
    mz_j = float(result.element_forces["beam"].node_j[5])
    scale = max(1.0, w * L * L / 8.0)
    assert abs(mz_i) < ATOL * scale
    assert abs(mz_j) < ATOL * scale

    # 最大応力 = w L^2 / (8 W)
    sigma_theory = w * L * L / (8.0 * sec.section_modulus_z_m3)
    assert _relative_error(result.element_max_stress_pa["beam"], sigma_theory) < RTOL

    _check_residual(loaded, result)


def test_spec_2_3_1_circular_stress() -> None:
    """円形断面、My=300, Mz=400, N=0 の合成応力 = 500/Z。"""
    sec = _spec_circ_section()
    mat = _spec_steel()
    nodes = [_node("fixed", np.zeros(3)), _node("tip", np.array([1.0, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="fixed", node_j_id="tip", material=mat, section=sec)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("fixed")])
    loaded = _model_with_loads(
        model,
        nodal_loads=[NodalLoad(node_id="tip", my_nm=300.0, mz_nm=400.0)],
    )
    result = solve_frame(loaded)

    sigma_theory = 500.0 / sec.section_modulus_z_m3
    assert _relative_error(result.element_max_stress_pa["beam"], sigma_theory) < RTOL

    _check_residual(loaded, result)


# ---------------------------------------------------------------------------
# 軸力・ねじり
# ---------------------------------------------------------------------------
def test_axial_tension_and_torsion() -> None:
    L = 3.0
    sec = _circ_section()
    mat = _steel()
    nodes = [_node("a", np.zeros(3)), _node("b", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="bar", node_i_id="a", node_j_id="b", material=mat, section=sec)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("a")])

    N = 10000.0
    T = 500.0
    loaded = _model_with_loads(
        model,
        nodal_loads=[NodalLoad(node_id="b", fx_n=N, mx_nm=T)],
    )
    result = solve_frame(loaded)

    delta_theory = N * L / (mat.youngs_modulus_pa * sec.area_m2)
    assert _relative_error(result.displacements["b"][0], delta_theory) < RTOL

    twist_theory = T * L / (mat.shear_modulus_pa * sec.torsional_constant_m4)
    assert _relative_error(result.displacements["b"][3], twist_theory) < RTOL

    react = np.array(result.reactions["a"])
    assert np.linalg.norm(react[:3] + np.array([N, 0.0, 0.0])) < ATOL
    assert np.linalg.norm(react[3:] + np.array([T, 0.0, 0.0])) < ATOL

    _check_global_equilibrium(loaded, result)
    _check_residual(loaded, result)



# ---------------------------------------------------------------------------
# 門型ラーメン（傾斜梁を含む）と対称性
# ---------------------------------------------------------------------------
def test_portal_frame_inclined_beam() -> None:
    """左右対称の門型ラーメン。左右支点反力・変位が対称であることを確認する。"""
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
    bcs = [
        BoundaryCondition(node_id="L0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
        BoundaryCondition(node_id="R0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model,
        nodal_loads=[NodalLoad(node_id="L1", fy_n=-2000.0), NodalLoad(node_id="R1", fy_n=-2000.0)],
    )
    result = solve_frame(loaded)

    react_L = np.array(result.reactions["L0"])
    react_R = np.array(result.reactions["R0"])
    assert np.linalg.norm(react_L[:3] - react_R[:3]) < ATOL
    assert np.linalg.norm(react_L[3:] - react_R[3:]) < ATOL

    disp_L1 = np.array(result.displacements["L1"])
    disp_R1 = np.array(result.displacements["R1"])
    assert abs(disp_L1[1] - disp_R1[1]) < ATOL

    _check_global_equilibrium(loaded, result)
    _check_K_symmetry_and_pd(loaded, result)
    _check_residual(loaded, result)


def test_portal_frame_gable_32deg() -> None:
    """屋根勾配 32° の門型ラーメン。頂点荷重に対して左右支点反力が対称。"""
    sec = _rect_section()
    mat = _steel()
    span = 6.0
    half_span = span / 2.0
    eave_height = 2.0
    theta = math.radians(32.0)
    rise = half_span * math.tan(theta)
    apex_height = eave_height + rise
    P = 2000.0
    nodes = [
        _node("L0", np.array([0.0, 0.0, 0.0])),
        _node("L1", np.array([0.0, 0.0, eave_height])),
        _node("apex", np.array([half_span, 0.0, apex_height])),
        _node("R1", np.array([span, 0.0, eave_height])),
        _node("R0", np.array([span, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="colL", node_i_id="L0", node_j_id="L1", material=mat, section=sec),
        BeamElement(id="roofL", node_i_id="L1", node_j_id="apex", material=mat, section=sec),
        BeamElement(id="roofR", node_i_id="apex", node_j_id="R1", material=mat, section=sec),
        BeamElement(id="colR", node_i_id="R1", node_j_id="R0", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="L0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
        BoundaryCondition(node_id="R0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="apex", fz_n=-P)])
    result = solve_frame(loaded)

    # 左右鉛直反力は対称で、合計が P
    react_Lz = result.reactions["L0"][2]
    react_Rz = result.reactions["R0"][2]
    assert abs(react_Lz - react_Rz) < ATOL * max(1.0, P)
    assert abs(react_Lz + react_Rz - P) < ATOL * max(1.0, P)

    _check_global_equilibrium(loaded, result)
    _check_K_symmetry_and_pd(loaded, result)
    _check_residual(loaded, result)


def test_cantilever_roll_sign_sensitivity() -> None:
    """roll の符号を反転すると _assert_cantilever_result の解析解が合わなくなる。"""
    L = 2.0
    sec = _rect_section(iy_scale=2.0)
    load = np.array([0.0, -1000.0, 0.0])
    # 鉛直梁かつ roll=π/4 にすると、roll 符号で局所軸が異なり変位が変わる
    model = _build_cantilever(length_m=L, direction=np.array([0.0, 0.0, 1.0]), section=sec, roll_rad=math.pi / 4.0)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-1000.0)])
    result = solve_frame(loaded)
    _assert_cantilever_result(result, loaded, "tip", load, L, loaded.elements[0].material)

    # roll 符号を反転した仮想期待値を作ると、実際の変位と一致しない
    elem = loaded.elements[0]
    r_fixed = _node_coord(loaded, "fixed")
    r_tip = _node_coord(loaded, "tip")
    e_x = (r_tip - r_fixed) / L
    lam_bad = _rotation_matrix_independent(e_x, -elem.roll_rad)
    f_loc_bad = lam_bad @ load
    E = elem.material.youngs_modulus_pa
    Iy = elem.section.moment_of_inertia_y_m4
    Iz = elem.section.moment_of_inertia_z_m4
    u_loc_bad = np.array([
        0.0,
        f_loc_bad[1] * L**3 / (3.0 * E * Iz),
        f_loc_bad[2] * L**3 / (3.0 * E * Iy),
    ])
    disp_theory_bad = lam_bad.T @ u_loc_bad
    tip_disp = np.array(result.displacements["tip"][:3])
    assert np.linalg.norm(tip_disp - disp_theory_bad) > 1.0e-6


def test_rotation_matrix_vertical_threshold_inside() -> None:
    """鉛直閾値（|e·Z| > 1-1e-6）内側では座標変換が破綻しない。"""
    eps = 1.0e-7
    e_z = np.array([0.0, 0.0, 1.0])
    # ほぼ鉛直（内側）
    e_x = _rot_matrix(np.array([0.0, 1.0, 0.0]), math.asin(1.0 - 1.0e-6 - eps)) @ e_z
    lam = _rotation_matrix_independent(e_x, 0.0)
    assert np.all(np.isfinite(lam))
    assert abs(np.linalg.det(lam) - 1.0) < 1.0e-9


def test_rotation_matrix_vertical_threshold_outside() -> None:
    """鉛直閾値外側では通常の基準ベクトル選択が使われる。"""
    eps = 1.0e-7
    e_z = np.array([0.0, 0.0, 1.0])
    # 閾値より離れた傾斜
    e_x = _rot_matrix(np.array([0.0, 1.0, 0.0]), math.asin(1.0 - 1.0e-6 + eps)) @ e_z
    lam = _rotation_matrix_independent(e_x, 0.0)
    assert np.all(np.isfinite(lam))
    assert abs(np.linalg.det(lam) - 1.0) < 1.0e-9


# ---------------------------------------------------------------------------
# 拘束不足・メカニズム
# ---------------------------------------------------------------------------
def test_mechanism_exception() -> None:
    sec = _rect_section()
    mat = _steel()
    nodes = [_node("a", np.zeros(3)), _node("b", np.array([1.0, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="a", node_j_id="b", material=mat, section=sec)]
    bcs = [BoundaryCondition(node_id="a", ux=True, uy=True, uz=True)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="b", fy_n=-100.0)])
    with pytest.raises(np.linalg.LinAlgError):
        solve_frame(loaded)


def test_singular_stiffness_exception_class() -> None:
    """拘束不足時は専用の SingularStiffnessError が送出される。"""
    from cae.solver import SingularStiffnessError

    sec = _rect_section()
    mat = _steel()
    nodes = [_node("a", np.zeros(3)), _node("b", np.array([1.0, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="a", node_j_id="b", material=mat, section=sec)]
    bcs = [BoundaryCondition(node_id="a", ux=True, uy=True, uz=True)]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="b", fy_n=-100.0)])
    with pytest.raises(SingularStiffnessError):
        solve_frame(loaded)


def test_circular_section_unequal_moduli_error() -> None:
    """円形断面で y/z の断面係数が異なる場合は入力エラー。"""
    with pytest.raises(ValueError):
        Section(
            id="bad",
            shape="circular",
            area_m2=1.0e-3,
            moment_of_inertia_y_m4=1.0e-6,
            moment_of_inertia_z_m4=1.0e-6,
            torsional_constant_m4=2.0e-6,
            section_modulus_y_m3=1.0e-4,
            section_modulus_z_m3=2.0e-4,
        )


@pytest.mark.parametrize(("a", "b"), [(0.3, 1.7), (1.7, 0.3), (0.5, 1.5)])
def test_pin_rotational_mechanism(a, b) -> None:
    """三点を結んだ直線上のピン支持骨格（中間点が面外へ変位可能なメカニズム）。"""
    sec = _rect_section()
    mat = _steel()
    total = a + b
    nodes = [
        _node("left", np.array([0.0, 0.0, 0.0])),
        _node("mid", np.array([a, 0.0, 0.0])),
        _node("right", np.array([total, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="l", node_i_id="left", node_j_id="mid", material=mat, section=sec),
        BeamElement(id="r", node_i_id="mid", node_j_id="right", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True),
        BoundaryCondition(node_id="right", ux=True, uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="mid", fz_n=-10.0)])
    with pytest.raises(np.linalg.LinAlgError):
        solve_frame(loaded)


# ---------------------------------------------------------------------------
# 断面形状と応力
# ---------------------------------------------------------------------------
def test_circular_section_stress() -> None:
    L = 2.0
    sec = _circ_section()
    P = 1000.0
    model = _build_cantilever(length_m=L, direction=np.array([1.0, 0.0, 0.0]), section=sec)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-P, fz_n=-P)])
    result = solve_frame(loaded)

    M = P * L
    sigma_theory = np.sqrt(M**2 + M**2) / sec.section_modulus_z_m3
    assert _relative_error(result.element_max_stress_pa["beam"], sigma_theory) < RTOL


def test_circular_biaxial_internal_max() -> None:
    """円形断面で y/z 両方向の等分布荷重を受ける単純支持梁。合成モーメントの内部最大を評価。"""
    L = 4.0
    qy = 1500.0
    qz = 2000.0
    sec = _circ_section()
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([L * i / 4.0, 0.0, 0.0])) for i in range(5)]
    elements = [
        BeamElement(id=f"b{i}", node_i_id=f"n{i}", node_j_id=f"n{i+1}", material=mat, section=sec)
        for i in range(4)
    ]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc("n4"),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model,
        distributed_loads=[
            DistributedLoad(element_id=f"b{i}", qy_n_m=-qy, qz_n_m=-qz) for i in range(4)
        ],
    )
    result = solve_frame(loaded)

    # 中央の合成モーメント: M_y = qz L²/8, M_z = qy L²/8
    My_center = qz * L * L / 8.0
    Mz_center = qy * L * L / 8.0
    M_comb = math.sqrt(My_center**2 + Mz_center**2)
    sigma_theory = M_comb / sec.section_modulus_z_m3
    sigma_max = max(result.element_max_stress_pa.values())
    assert _relative_error(sigma_max, sigma_theory) < RTOL


def test_circular_biaxial_internal_max_one_element() -> None:
    """1要素の円形断面単純支持梁。端点モーメントがゼロなので内部極値点が必須。"""
    L = 4.0
    qy = 1500.0
    qz = 2000.0
    sec = _circ_section()
    mat = _steel()
    nodes = [_node("left", np.zeros(3)), _node("right", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="left", node_j_id="right", material=mat, section=sec)]
    bcs = [
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc("right"),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model,
        distributed_loads=[DistributedLoad(element_id="beam", qy_n_m=-qy, qz_n_m=-qz)],
    )
    result = solve_frame(loaded)

    My_center = qz * L * L / 8.0
    Mz_center = qy * L * L / 8.0
    M_comb = math.sqrt(My_center**2 + Mz_center**2)
    sigma_theory = M_comb / sec.section_modulus_z_m3
    sigma_max = max(result.element_max_stress_pa.values())
    assert _relative_error(sigma_max, sigma_theory) < RTOL


def test_circular_biaxial_internal_max_nonproportional() -> None:
    """2要素の円形断面単純支持梁。要素ごとに y/z 荷重比が異なり、
    合成曲げモーメント sqrt(My²+Mz²) の最大が要素内部に現れる。

    期待値は solver の内部関数を使わず、断面力の解析式と scipy.optimize の
    有界最適化で求める。
    """
    L = 4.0
    sec = _circ_section()
    mat = _steel()
    nodes = [
        _node("n0", np.zeros(3)),
        _node("n1", np.array([L / 2.0, 0.0, 0.0])),
        _node("n2", np.array([L, 0.0, 0.0])),
    ]
    elements = [
        BeamElement(id="b0", node_i_id="n0", node_j_id="n1", material=mat, section=sec),
        BeamElement(id="b1", node_i_id="n1", node_j_id="n2", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc("n2"),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model,
        distributed_loads=[
            DistributedLoad(element_id="b0", qy_n_m=-2000.0, qz_n_m=-1000.0, coordinate_system="local"),
            DistributedLoad(element_id="b1", qy_n_m=-2000.0, qz_n_m=-3000.0, coordinate_system="local"),
        ],
    )
    result = solve_frame(loaded)

    A = sec.area_m2
    Z = sec.section_modulus_z_m3
    Le = L / 2.0

    for elem_id, qy, qz in [("b0", 2000.0, 1000.0), ("b1", 2000.0, 3000.0)]:
        ef = result.element_forces[elem_id]
        fj = np.array(ef.node_j)

        # 分布荷重はモデル入力で負向き（-qy, -qz）なので、解析式にもその符号を入れる
        qy_loc = -qy
        qz_loc = -qz

        def _My(s: float) -> float:
            return -fj[4] + fj[2] * s + 0.5 * qz_loc * s * s

        def _Mz(s: float) -> float:
            return -fj[5] - fj[1] * s - 0.5 * qy_loc * s * s

        def _sigma(x: float) -> float:
            s = Le - x
            return abs(-float(ef.node_i[0])) / A + math.sqrt(_My(s) ** 2 + _Mz(s) ** 2) / Z

        res = minimize_scalar(lambda x: -_sigma(x), bounds=(0.0, Le), method="bounded")
        sigma_expected = max(_sigma(0.0), _sigma(Le), _sigma(float(res.x)))
        sigma_solver = result.element_max_stress_pa[elem_id]
        assert _relative_error(sigma_solver, sigma_expected) < RTOL


def test_rectangular_internal_max_with_axial_qx() -> None:
    """正方形断面単純支持梁で軸方向等分布荷重と横荷重が同時作用する場合の内部最大応力。"""
    L = 2.0
    b = 0.1
    qx = -30000.0
    qy = -1000.0
    sec = _square_section(b)
    mat = _steel()
    nodes = [_node("i", np.zeros(3)), _node("j", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="i", node_j_id="j", material=mat, section=sec)]
    # 軸方向等分布荷重を入れたとき、j 端の軸方向は自由にしておく（単純支持）
    bcs = [
        BoundaryCondition(node_id="i", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="j", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model,
        distributed_loads=[DistributedLoad(element_id="beam", qx_n_m=qx, qy_n_m=qy, coordinate_system="local")],
    )
    result = solve_frame(loaded)

    A = b * b
    Z = b**3 / 6.0
    xs = np.linspace(0.0, L, 10001)
    sigma_dense = max(
        abs(qx * (L - x)) / A + abs(qy / 2.0 * x * (L - x)) / Z for x in xs
    )
    assert _relative_error(result.element_max_stress_pa["beam"], sigma_dense) < RTOL
    # 手計算で最大点 x=0.5、値 6.75 MPa
    assert _relative_error(result.element_max_stress_pa["beam"], 6.75e6) < RTOL


def test_circular_internal_max_with_axial_qx() -> None:
    """円形断面単純支持梁で軸方向等分布荷重と横荷重が同時作用する場合の内部最大応力。"""
    L = 2.0
    r = 0.05
    qx = -40000.0
    qy = -1000.0
    sec = _circ_section()
    mat = _steel()
    nodes = [_node("i", np.zeros(3)), _node("j", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="i", node_j_id="j", material=mat, section=sec)]
    bcs = [
        BoundaryCondition(node_id="i", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id="j", uy=True, uz=True),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model,
        distributed_loads=[DistributedLoad(element_id="beam", qx_n_m=qx, qy_n_m=qy, coordinate_system="local")],
    )
    result = solve_frame(loaded)

    A = math.pi * r * r
    Z = math.pi * r**3 / 4.0
    xs = np.linspace(0.0, L, 10001)
    sigma_dense = max(
        abs(qx * (L - x)) / A + abs(qy / 2.0 * x * (L - x)) / Z for x in xs
    )
    assert _relative_error(result.element_max_stress_pa["beam"], sigma_dense) < RTOL
    # 手計算値: N(0.5)=60 kN, M(0.5)=375 N·m → 11.4591559 MPa
    sigma_hand = 60000.0 / A + 375.0 / Z
    assert _relative_error(result.element_max_stress_pa["beam"], sigma_hand) < RTOL


# ---------------------------------------------------------------------------
# 内部曲げモーメント・応力の符号と分布（My/Mz 公式検証用）
# ---------------------------------------------------------------------------
def _simply_supported_beam_z_load_stress() -> tuple[FrameModel, float]:
    """単純支持梁、中央 z 方向集中荷重。局所 y 方向→Mz、最大曲げ応力 = P L / (4 Zz)。"""
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([L * i / 2.0, 0.0, 0.0])) for i in range(3)]
    elements = [
        BeamElement(id="b0", node_i_id="n0", node_j_id="n1", material=mat, section=sec),
        BeamElement(id="b1", node_i_id="n1", node_j_id="n2", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc("n2"),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="n1", fz_n=-P)])
    sigma_theory = P * L / (4.0 * sec.section_modulus_z_m3)
    return loaded, sigma_theory


def _fixed_fixed_beam_z_load_stress() -> tuple[FrameModel, float]:
    """両端固定梁、全長 z 方向等分布荷重。局所 y 方向→Mz、最大曲げ応力 = q L² / (12 Zz)。"""
    L = 4.0
    q = 2000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([L * i / 4.0, 0.0, 0.0])) for i in range(5)]
    elements = [
        BeamElement(id=f"b{i}", node_i_id=f"n{i}", node_j_id=f"n{i+1}", material=mat, section=sec)
        for i in range(4)
    ]
    bcs = [_clamped_bc("n0"), _clamped_bc("n4")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model, distributed_loads=[DistributedLoad(element_id=f"b{i}", qz_n_m=-q) for i in range(4)]
    )
    sigma_theory = q * L * L / (12.0 * sec.section_modulus_z_m3)
    return loaded, sigma_theory


def _cantilever_j_fixed_z_load_stress() -> tuple[FrameModel, float]:
    """固定端が j 側の片持ち梁、先端 i に z 方向集中荷重。局所 y 方向→Mz、最大曲げ応力 = P L / Zz。"""
    L = 2.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [_node("tip", np.zeros(3)), _node("fixed", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="tip", node_j_id="fixed", material=mat, section=sec)]
    bcs = [_clamped_bc("fixed")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fz_n=-P)])
    sigma_theory = P * L / sec.section_modulus_z_m3
    return loaded, sigma_theory


@pytest.mark.parametrize(
    "model_factory",
    [_simply_supported_beam_z_load_stress, _fixed_fixed_beam_z_load_stress, _cantilever_j_fixed_z_load_stress],
)
def test_internal_moment_my_z_load_cases(model_factory) -> None:
    """z 方向荷重（z 軸回り曲げ Mz）の内部最大応力を検証。"""
    loaded, sigma_theory = model_factory()
    result = solve_frame(loaded)
    sigma_max = max(result.element_max_stress_pa.values())
    assert _relative_error(sigma_max, sigma_theory) < RTOL


def _simply_supported_beam_y_load_stress() -> tuple[FrameModel, float]:
    """単純支持梁、中央 y 方向集中荷重。局所 -z 方向→My、最大曲げ応力 = P L / (4 Zy)。"""
    L = 4.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([L * i / 2.0, 0.0, 0.0])) for i in range(3)]
    elements = [
        BeamElement(id="b0", node_i_id="n0", node_j_id="n1", material=mat, section=sec),
        BeamElement(id="b1", node_i_id="n1", node_j_id="n2", material=mat, section=sec),
    ]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc("n2"),
    ]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="n1", fy_n=-P)])
    sigma_theory = P * L / (4.0 * sec.section_modulus_y_m3)
    return loaded, sigma_theory


def _fixed_fixed_beam_y_load_stress() -> tuple[FrameModel, float]:
    """両端固定梁、全長 y 方向等分布荷重。局所 -z 方向→My、最大曲げ応力 = q L² / (12 Zy)。"""
    L = 4.0
    q = 2000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([L * i / 4.0, 0.0, 0.0])) for i in range(5)]
    elements = [
        BeamElement(id=f"b{i}", node_i_id=f"n{i}", node_j_id=f"n{i+1}", material=mat, section=sec)
        for i in range(4)
    ]
    bcs = [_clamped_bc("n0"), _clamped_bc("n4")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(
        model, distributed_loads=[DistributedLoad(element_id=f"b{i}", qy_n_m=-q) for i in range(4)]
    )
    sigma_theory = q * L * L / (12.0 * sec.section_modulus_y_m3)
    return loaded, sigma_theory


def _cantilever_j_fixed_y_load_stress() -> tuple[FrameModel, float]:
    """固定端が j 側の片持ち梁、先端 i に y 方向集中荷重。局所 -z 方向→My、最大曲げ応力 = P L / Zy。"""
    L = 2.0
    P = 1000.0
    sec = _rect_section()
    mat = _steel()
    nodes = [_node("tip", np.zeros(3)), _node("fixed", np.array([L, 0.0, 0.0]))]
    elements = [BeamElement(id="beam", node_i_id="tip", node_j_id="fixed", material=mat, section=sec)]
    bcs = [_clamped_bc("fixed")]
    model = FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)
    loaded = _model_with_loads(model, nodal_loads=[NodalLoad(node_id="tip", fy_n=-P)])
    sigma_theory = P * L / sec.section_modulus_y_m3
    return loaded, sigma_theory


@pytest.mark.parametrize(
    "model_factory",
    [_simply_supported_beam_y_load_stress, _fixed_fixed_beam_y_load_stress, _cantilever_j_fixed_y_load_stress],
)
def test_internal_moment_mz_y_load_cases(model_factory) -> None:
    """y 方向荷重（y 軸回り曲げ My）の内部最大応力を検証。"""
    loaded, sigma_theory = model_factory()
    result = solve_frame(loaded)
    sigma_max = max(result.element_max_stress_pa.values())
    assert _relative_error(sigma_max, sigma_theory) < RTOL
