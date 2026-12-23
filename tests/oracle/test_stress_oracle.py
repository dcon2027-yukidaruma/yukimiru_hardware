"""最大応力オラクル C。"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from cae.models import BeamElement, BoundaryCondition, DistributedLoad, FrameModel, Material, NodalLoad, Node, Section
from cae.solver import solve_frame

from ._reference import free_body_section_forces, local_axes, reference_max_stress


def _steel() -> Material:
    return Material(id="steel", youngs_modulus_pa=205.0e9, shear_modulus_pa=79.2e9)


def _node(id_: str, coords: np.ndarray) -> Node:
    return Node(id=id_, x_m=float(coords[0]), y_m=float(coords[1]), z_m=float(coords[2]))


def _circ_section(radius_m: float) -> Section:
    area = math.pi * radius_m * radius_m
    i = math.pi * radius_m**4 / 4.0
    j = 2.0 * i
    z = i / radius_m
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


def _rect_section(width_m: float, height_m: float) -> Section:
    area = width_m * height_m
    iy = width_m * height_m**3 / 12.0
    iz = height_m * width_m**3 / 12.0
    j = width_m * height_m * (width_m**2 + height_m**2) / 12.0
    return Section(
        id="rect",
        shape="rectangular",
        area_m2=area,
        moment_of_inertia_y_m4=iy,
        moment_of_inertia_z_m4=iz,
        torsional_constant_m4=j,
        section_modulus_y_m3=iy / (height_m / 2.0),
        section_modulus_z_m3=iz / (width_m / 2.0),
    )


def _build_model(
    length_m: float,
    e_x: np.ndarray,
    roll_rad: float,
    section: Section,
    boundary: str,
    num_elements: int,
    qx: float,
    qy: float,
    qz: float,
    coordinate_system: str,
    mx_n: float,
    my_n: float,
    mz_n: float,
) -> tuple[FrameModel, np.ndarray]:
    """直線梁モデルを作成し、(model, q_local) を返す。"""
    e_x = np.asarray(e_x, dtype=float)
    e_x = e_x / np.linalg.norm(e_x)
    material = _steel()
    nodes = [_node(f"n{i}", length_m * e_x * i / num_elements) for i in range(num_elements + 1)]
    elements = [
        BeamElement(
            id=f"b{i}",
            node_i_id=f"n{i}",
            node_j_id=f"n{i+1}",
            material=material,
            section=section,
            roll_rad=roll_rad,
        )
        for i in range(num_elements)
    ]

    if boundary == "cantilever_i":
        bcs = [BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
        free_nodes = [f"n{num_elements}"]
    elif boundary == "cantilever_j":
        bcs = [BoundaryCondition(node_id=f"n{num_elements}", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
        free_nodes = ["n0"]
    elif boundary == "simply_supported":
        # 一端の並進3成分で剛体並進を除去する。他端は部材軸の絶対値が
        # 最大の全体並進成分だけを解放し、残り2成分で剛体曲げ回転を除く。
        # 同じ軸の回転を一端で拘束すると、部材軸回りの剛体ねじりも除ける。
        # 最大成分を選ぶことで、いずれの方向でも拘束が直交に近づきすぎない。
        axis = int(np.argmax(np.abs(e_x)))
        translations = ("ux", "uy", "uz")
        rotations = ("rx", "ry", "rz")
        bcs = [
            BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, **{rotations[axis]: True}),
            BoundaryCondition(
                node_id=f"n{num_elements}",
                **{name: True for index, name in enumerate(translations) if index != axis},
            ),
        ]
        free_nodes = ["n0", f"n{num_elements}"]
    elif boundary == "fixed_both":
        bcs = [
            BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
            BoundaryCondition(node_id=f"n{num_elements}", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
        ]
        free_nodes = ["n0", f"n{num_elements}"]
    else:
        raise ValueError(boundary)

    lam = local_axes(e_x, roll_rad)
    if coordinate_system == "global":
        q_global = np.array([qx, qy, qz], dtype=float)
        q_local = lam @ q_global
        distributed_loads = [
            DistributedLoad(
                element_id=f"b{i}",
                coordinate_system="global",
                qx_n_m=qx,
                qy_n_m=qy,
                qz_n_m=qz,
            )
            for i in range(num_elements)
        ]
    else:
        q_local = np.array([qx, qy, qz], dtype=float)
        distributed_loads = [
            DistributedLoad(
                element_id=f"b{i}",
                coordinate_system="local",
                qx_n_m=qx,
                qy_n_m=qy,
                qz_n_m=qz,
            )
            for i in range(num_elements)
        ]

    nodal_loads = [NodalLoad(node_id=nid, mx_nm=mx_n, my_nm=my_n, mz_nm=mz_n) for nid in free_nodes]

    model = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        nodal_loads=nodal_loads,
        distributed_loads=distributed_loads,
    )
    return model, q_local


@st.composite
def _frame_and_qlocal(draw):
    length_m = draw(st.floats(min_value=0.5, max_value=6.0, allow_nan=False, allow_infinity=False))
    shape = draw(st.sampled_from(["circular", "rectangular"]))
    if shape == "circular":
        radius_m = draw(st.floats(min_value=0.01, max_value=0.10, allow_nan=False, allow_infinity=False))
        section = _circ_section(radius_m)
    else:
        width_m = draw(st.floats(min_value=0.02, max_value=0.20, allow_nan=False, allow_infinity=False))
        height_m = draw(st.floats(min_value=0.02, max_value=0.20, allow_nan=False, allow_infinity=False))
        assume(abs(width_m - height_m) > 0.01 * max(width_m, height_m))
        section = _rect_section(width_m, height_m)

    theta = draw(st.floats(min_value=0.0, max_value=math.pi / 2, allow_nan=False, allow_infinity=False))
    phi = draw(st.floats(min_value=0.0, max_value=2.0 * math.pi, allow_nan=False, allow_infinity=False))
    e_x = np.array(
        [math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), math.sin(theta)],
        dtype=float,
    )

    roll_rad = draw(st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False))
    boundary = draw(st.sampled_from(["cantilever_i", "cantilever_j", "simply_supported", "fixed_both"]))
    qx = draw(st.floats(min_value=-5.0e4, max_value=5.0e4, allow_nan=False, allow_infinity=False))
    qy = draw(st.floats(min_value=-5.0e4, max_value=5.0e4, allow_nan=False, allow_infinity=False))
    qz = draw(st.floats(min_value=-5.0e4, max_value=5.0e4, allow_nan=False, allow_infinity=False))
    coordinate_system = draw(st.sampled_from(["global", "local"]))
    mx = draw(st.floats(min_value=-1.0e4, max_value=1.0e4, allow_nan=False, allow_infinity=False))
    my = draw(st.floats(min_value=-1.0e4, max_value=1.0e4, allow_nan=False, allow_infinity=False))
    mz = draw(st.floats(min_value=-1.0e4, max_value=1.0e4, allow_nan=False, allow_infinity=False))
    num_elements = draw(st.sampled_from([1, 3]))
    assume(not (boundary == "fixed_both" and num_elements == 1))

    model, q_local = _build_model(
        length_m,
        e_x,
        roll_rad,
        section,
        boundary,
        num_elements,
        qx,
        qy,
        qz,
        coordinate_system,
        mx,
        my,
        mz,
    )
    return model, section, q_local, length_m



# ---------------------------------------------------------------------------
# C1: 参照実装との比較
# ---------------------------------------------------------------------------
@settings(max_examples=100, derandomize=True, deadline=None, database=None)
@given(_frame_and_qlocal())
def test_max_stress_vs_reference(frame_and_qlocal) -> None:
    model, section, q_local, length_m = frame_and_qlocal
    result = solve_frame(model)

    for element in model.elements:
        f_i = np.array(result.element_forces[element.id].node_i, dtype=float)
        f_j = np.array(result.element_forces[element.id].node_j, dtype=float)
        solver_stress = result.element_max_stress_pa[element.id]
        ref_stress = reference_max_stress(section, f_i, f_j, q_local, length_m / len(model.elements))

        lower = ref_stress * (1.0 - 1.0e-10)
        upper = ref_stress * (1.0 + 1.0e-9)
        assert lower <= solver_stress <= upper, (
            f"elem={element.id}: solver={solver_stress:.6e} not in [{lower:.6e}, {upper:.6e}]"
        )



# ---------------------------------------------------------------------------
# C2: 端部釣り合い
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("coordinate_system", ["global", "local"])
def test_end_equilibrium(coordinate_system: str) -> None:
    L = 2.5
    section = _rect_section(0.12, 0.18)
    e_x = np.array([1.0, 0.2, 0.3], dtype=float)
    e_x = e_x / np.linalg.norm(e_x)
    q_input = np.array([-20000.0, -1500.0, -800.0], dtype=float)

    model, q_local = _build_model(
        L,
        e_x,
        roll_rad=0.4,
        section=section,
        boundary="cantilever_i",
        num_elements=1,
        qx=q_input[0],
        qy=q_input[1],
        qz=q_input[2],
        coordinate_system=coordinate_system,
        mx_n=300.0,
        my_n=200.0,
        mz_n=-100.0,
    )
    result = solve_frame(model)

    f_i = np.array(result.element_forces["b0"].node_i, dtype=float)
    node_j = np.array(result.element_forces["b0"].node_j, dtype=float)
    internal_at_j = free_body_section_forces(f_i, q_local, 0.0, L)

    scale = max(1.0, float(np.linalg.norm(node_j)))
    assert np.linalg.norm(internal_at_j - node_j) / scale < 1.0e-10


# ---------------------------------------------------------------------------
# C3: 手計算の固定ケース
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "direction",
    [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0e-8, -2.0e-8),
        (1.0e-8, 1.0, -2.0e-8),
        (1.0e-8, -2.0e-8, 1.0),
        (1.0, 2.0, 3.0),
        (-3.0, 2.0, 1.0),
    ],
)
@pytest.mark.parametrize("shape", ["circular", "rectangular"])
@pytest.mark.parametrize("num_elements", [1, 2, 8])
def test_simply_supported_directions_analytical_stress(
    direction: tuple[float, float, float], shape: str, num_elements: int,
) -> None:
    length_m = 2.0
    load_n_m = 1000.0
    roll_rad = 0.4
    e_x = np.asarray(direction, dtype=float)
    e_x /= np.linalg.norm(e_x)
    axis = int(np.argmax(np.abs(e_x)))
    support_axis = np.eye(3)[axis]
    transverse = np.cross(e_x, support_axis)
    if np.linalg.norm(transverse) == 0.0:
        transverse = np.cross(e_x, np.eye(3)[(axis + 1) % 3])
    transverse /= np.linalg.norm(transverse)
    # 荷重を部材軸と解放した全体並進方向の両方に直交させる。
    # この場合、斜め支持の軸反力はゼロで、単純支持の解析解を使える。
    q_local = local_axes(e_x, roll_rad) @ (load_n_m * transverse)
    section = _circ_section(0.05) if shape == "circular" else _rect_section(0.10, 0.18)
    model, _ = _build_model(
        length_m, e_x, roll_rad, section, "simply_supported", num_elements,
        0.0, float(q_local[1]), float(q_local[2]), "local", 0.0, 0.0, 0.0,
    )
    result = solve_frame(model)

    # 仕様 2-3: 中央曲げモーメントは w L^2 / 8、両端はゼロ。
    moment_scale_nm = load_n_m * length_m**2
    f_i = result.element_forces["b0"].node_i
    f_j = result.element_forces[f"b{num_elements - 1}"].node_j
    for component in (3, 4, 5):
        assert abs(f_i[component]) / moment_scale_nm <= 1.0e-10
        assert abs(f_j[component]) / moment_scale_nm <= 1.0e-10

    if shape == "circular":
        expected_pa = load_n_m * length_m**2 / (8.0 * section.section_modulus_y_m3)
    else:
        expected_pa = length_m**2 / 8.0 * (
            abs(q_local[2]) / section.section_modulus_y_m3
            + abs(q_local[1]) / section.section_modulus_z_m3
        )
    actual_pa = max(result.element_max_stress_pa.values())
    assert abs(actual_pa - expected_pa) / expected_pa <= 1.0e-10


def test_hand_calculated_rectangular() -> None:
    """矩形 b=h=0.1, L=2, 単純支持, qx=-30000, qy=-1000 → 最大応力 6.75e6 Pa。"""
    L = 2.0
    section = _rect_section(0.1, 0.1)
    model, _ = _build_model(
        L,
        np.array([1.0, 0.0, 0.0]),
        roll_rad=0.0,
        section=section,
        boundary="simply_supported",
        num_elements=1,
        qx=-30000.0,
        qy=-1000.0,
        qz=0.0,
        coordinate_system="local",
        mx_n=0.0,
        my_n=0.0,
        mz_n=0.0,
    )
    result = solve_frame(model)
    solver_stress = result.element_max_stress_pa["b0"]
    expected = 6.75e6
    assert abs(solver_stress - expected) / max(1.0, expected) < 1.0e-10


def test_hand_calculated_circular() -> None:
    """円形 r=0.05, L=2, 単純支持, qx=-40000, qy=-1000 → 1125/Z。"""
    L = 2.0
    section = _circ_section(0.05)
    model, _ = _build_model(
        L,
        np.array([1.0, 0.0, 0.0]),
        roll_rad=0.0,
        section=section,
        boundary="simply_supported",
        num_elements=1,
        qx=-40000.0,
        qy=-1000.0,
        qz=0.0,
        coordinate_system="local",
        mx_n=0.0,
        my_n=0.0,
        mz_n=0.0,
    )
    result = solve_frame(model)
    solver_stress = result.element_max_stress_pa["b0"]
    Z = math.pi * 0.05**3 / 4.0
    expected = 1125.0 / Z
    assert abs(solver_stress - expected) / max(1.0, expected) < 1.0e-10


# ---------------------------------------------------------------------------
# C4: 分割収束
# ---------------------------------------------------------------------------
def test_mesh_convergence_stress() -> None:
    L = 3.0
    section = _rect_section(0.10, 0.18)
    direction = np.array([1.0, 0.1, 0.2], dtype=float)
    direction = direction / np.linalg.norm(direction)

    def _model(num_elements: int) -> FrameModel:
        material = _steel()
        nodes = [_node(f"n{i}", L * direction * i / num_elements) for i in range(num_elements + 1)]
        elements = [
            BeamElement(
                id=f"b{i}",
                node_i_id=f"n{i}",
                node_j_id=f"n{i+1}",
                material=material,
                section=section,
            )
            for i in range(num_elements)
        ]
        bcs = [BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
        dls = [
            DistributedLoad(element_id=f"b{i}", coordinate_system="local", qy_n_m=-2000.0, qz_n_m=-1500.0)
            for i in range(num_elements)
        ]
        return FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs, distributed_loads=dls)

    res1 = solve_frame(_model(1))
    res200 = solve_frame(_model(200))

    max1 = max(res1.element_max_stress_pa.values())
    max200 = max(res200.element_max_stress_pa.values())
    assert abs(max1 - max200) / max(1.0, max200) < 1.0e-4

