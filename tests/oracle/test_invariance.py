"""不変性オラクル B。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from cae.models import BeamElement, BoundaryCondition, DistributedLoad, FrameModel, Material, NodalLoad, Node, Section
from cae.solver import solve_frame

from ._reference import local_axes


def _rect_section(iy_scale: float = 1.0) -> Section:
    b = 0.10
    h = 0.20
    area = b * h
    iy = b * h**3 / 12.0 * iy_scale
    iz = h * b**3 / 12.0
    j = b * h * (b**2 + h**2) / 12.0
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


def _square_section() -> Section:
    side = 0.15
    area = side * side
    i = side**4 / 12.0
    j = side**4 / 6.0
    z = i / (side / 2.0)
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


def _circ_section() -> Section:
    d = 0.12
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


def _steel() -> Material:
    return Material(id="steel", youngs_modulus_pa=205.0e9, shear_modulus_pa=79.2e9)


def _node(id_: str, coords: np.ndarray) -> Node:
    return Node(id=id_, x_m=float(coords[0]), y_m=float(coords[1]), z_m=float(coords[2]))


def _clamped_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)


def _cantilever(
    length_m: float,
    direction: np.ndarray,
    section: Section,
    roll_rad: float = 0.0,
    reverse: bool = False,
) -> FrameModel:
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    nodes = [_node("fixed", np.zeros(3)), _node("tip", length_m * direction)]
    if reverse:
        elements = [
            BeamElement(
                id="beam",
                node_i_id="tip",
                node_j_id="fixed",
                material=_steel(),
                section=section,
                roll_rad=roll_rad,
            )
        ]
    else:
        elements = [
            BeamElement(
                id="beam",
                node_i_id="fixed",
                node_j_id="tip",
                material=_steel(),
                section=section,
                roll_rad=roll_rad,
            )
        ]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("fixed")])


def _relative_vector_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(1.0, float(np.linalg.norm(b)))
    return float(np.linalg.norm(a - b)) / denom


# ---------------------------------------------------------------------------
# B1: roll 不変（円形断面）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("roll_rad", [0.2, 0.7, math.pi / 3, -1.0, 2.5])
@pytest.mark.parametrize(
    "direction",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3),
    ],
)
def test_roll_invariance_circular(direction: np.ndarray, roll_rad: float) -> None:
    L = 2.0
    load = np.array([300.0, -500.0, 200.0])
    model0 = _cantilever(L, direction, _circ_section(), roll_rad=0.0)
    model1 = _cantilever(L, direction, _circ_section(), roll_rad=roll_rad)
    loaded0 = FrameModel(
        nodes=model0.nodes,
        elements=model0.elements,
        boundary_conditions=model0.boundary_conditions,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=load[0], fy_n=load[1], fz_n=load[2])],
    )
    loaded1 = FrameModel(
        nodes=model1.nodes,
        elements=model1.elements,
        boundary_conditions=model1.boundary_conditions,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=load[0], fy_n=load[1], fz_n=load[2])],
    )
    res0 = solve_frame(loaded0)
    res1 = solve_frame(loaded1)

    disp0 = np.array(res0.displacements["tip"])
    disp1 = np.array(res1.displacements["tip"])
    react0 = np.array(res0.reactions["fixed"])
    react1 = np.array(res1.reactions["fixed"])

    assert _relative_vector_error(disp1, disp0) < 1.0e-10
    assert _relative_vector_error(react1, react0) < 1.0e-10


# ---------------------------------------------------------------------------
# B2: i/j 反転不変（対称断面、roll=0）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "direction",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, 1.0]) / math.sqrt(6),
    ],
)
@pytest.mark.parametrize("section", [_circ_section(), _square_section()])
def test_node_reversal_invariance(direction: np.ndarray, section: Section) -> None:
    L = 2.0
    load = np.array([0.0, -1000.0, 0.0])
    model_fwd = _cantilever(L, direction, section, roll_rad=0.0, reverse=False)
    model_rev = _cantilever(L, direction, section, roll_rad=0.0, reverse=True)
    loaded_fwd = FrameModel(
        nodes=model_fwd.nodes,
        elements=model_fwd.elements,
        boundary_conditions=model_fwd.boundary_conditions,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=load[0], fy_n=load[1], fz_n=load[2])],
    )
    loaded_rev = FrameModel(
        nodes=model_rev.nodes,
        elements=model_rev.elements,
        boundary_conditions=model_rev.boundary_conditions,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=load[0], fy_n=load[1], fz_n=load[2])],
    )
    res_fwd = solve_frame(loaded_fwd)
    res_rev = solve_frame(loaded_rev)

    assert _relative_vector_error(
        np.array(res_rev.displacements["fixed"]), np.array(res_fwd.displacements["fixed"])
    ) < 1.0e-10
    assert _relative_vector_error(
        np.array(res_rev.displacements["tip"]), np.array(res_fwd.displacements["tip"])
    ) < 1.0e-10
    assert _relative_vector_error(
        np.array(res_rev.reactions["fixed"]), np.array(res_fwd.reactions["fixed"])
    ) < 1.0e-10


# ---------------------------------------------------------------------------
# B3: 剛体回転不変（円形断面）
# ---------------------------------------------------------------------------
def _rot_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def test_rigid_body_rotation_invariance() -> None:
    L = 2.0
    direction = np.array([1.0, 0.2, 0.3])
    direction = direction / np.linalg.norm(direction)
    load = np.array([200.0, -600.0, 300.0])
    R = _rot_matrix(np.array([1.0, 1.0, 1.0]), 0.7)

    base_model = _cantilever(L, direction, _circ_section())
    base_loaded = FrameModel(
        nodes=base_model.nodes,
        elements=base_model.elements,
        boundary_conditions=base_model.boundary_conditions,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=load[0], fy_n=load[1], fz_n=load[2])],
    )
    base_res = solve_frame(base_loaded)

    rotated_nodes = [_node(n.id, R @ n.coordinates()) for n in base_model.nodes]
    rotated_load = R @ load
    rot_loaded = FrameModel(
        nodes=rotated_nodes,
        elements=base_model.elements,
        boundary_conditions=base_model.boundary_conditions,
        nodal_loads=[NodalLoad(node_id="tip", fx_n=rotated_load[0], fy_n=rotated_load[1], fz_n=rotated_load[2])],
    )
    rot_res = solve_frame(rot_loaded)

    for node in base_model.nodes:
        base_disp = np.array(base_res.displacements[node.id])
        expected_disp = np.concatenate([R @ base_disp[:3], R @ base_disp[3:]])
        actual_disp = np.array(rot_res.displacements[node.id])
        assert _relative_vector_error(actual_disp, expected_disp) < 1.0e-10

        expected_force = R @ np.array(base_res.reactions[node.id][:3])
        expected_moment = R @ np.array(base_res.reactions[node.id][3:])
        actual_force = np.array(rot_res.reactions[node.id][:3])
        actual_moment = np.array(rot_res.reactions[node.id][3:])
        assert _relative_vector_error(actual_force, expected_force) < 1.0e-10
        assert _relative_vector_error(actual_moment, expected_moment) < 1.0e-10



# ---------------------------------------------------------------------------
# B4: 局所/全体荷重の等価
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "direction",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.5]) / math.sqrt(1.25),
        np.array([0.2, 0.8, 0.4]) / math.sqrt(0.84),
    ],
)
def test_global_local_load_equivalence(direction: np.ndarray) -> None:
    L = 2.5
    section = _rect_section(iy_scale=2.0)
    material = _steel()
    direction = direction / np.linalg.norm(direction)
    nodes = [_node("a", np.zeros(3)), _node("b", L * direction)]
    elements = [BeamElement(id="beam", node_i_id="a", node_j_id="b", material=material, section=section)]
    bcs = [_clamped_bc("a")]

    q_global = np.array([1500.0, -3000.0, -2000.0])
    lam = local_axes(direction)
    q_local = lam @ q_global

    model_global = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        distributed_loads=[
            DistributedLoad(
                element_id="beam",
                coordinate_system="global",
                qx_n_m=q_global[0],
                qy_n_m=q_global[1],
                qz_n_m=q_global[2],
            )
        ],
    )
    model_local = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        distributed_loads=[
            DistributedLoad(
                element_id="beam",
                coordinate_system="local",
                qx_n_m=q_local[0],
                qy_n_m=q_local[1],
                qz_n_m=q_local[2],
            )
        ],
    )

    res_global = solve_frame(model_global)
    res_local = solve_frame(model_local)

    assert _relative_vector_error(
        np.array(res_global.displacements["b"]), np.array(res_local.displacements["b"])
    ) < 1.0e-10
    assert _relative_vector_error(
        np.array(res_global.reactions["a"]), np.array(res_local.reactions["a"])
    ) < 1.0e-10
    rel_stress = abs(res_global.element_max_stress_pa["beam"] - res_local.element_max_stress_pa["beam"])
    rel_stress /= max(1.0, abs(res_local.element_max_stress_pa["beam"]))
    assert rel_stress < 1.0e-10


# ---------------------------------------------------------------------------
# B5: 分割不変
# ---------------------------------------------------------------------------
def _divided_cantilever(num_elements: int, section: Section) -> FrameModel:
    L = 3.0
    direction = np.array([1.0, 0.3, 0.2])
    direction = direction / np.linalg.norm(direction)
    material = _steel()
    nodes = [_node(f"n{i}", L * direction * i / num_elements) for i in range(num_elements + 1)]
    elements = [
        BeamElement(id=f"b{i}", node_i_id=f"n{i}", node_j_id=f"n{i+1}", material=material, section=section)
        for i in range(num_elements)
    ]
    bcs = [_clamped_bc("n0")]
    return FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        nodal_loads=[NodalLoad(node_id=f"n{num_elements}", fx_n=500.0, fy_n=-800.0, fz_n=300.0)],
    )


def test_mesh_division_invariance() -> None:
    section = _rect_section(iy_scale=2.0)
    res1 = solve_frame(_divided_cantilever(1, section))
    res2 = solve_frame(_divided_cantilever(2, section))
    res8 = solve_frame(_divided_cantilever(8, section))

    assert _relative_vector_error(np.array(res1.displacements["n0"]), np.zeros(6)) < 1.0e-10
    assert _relative_vector_error(np.array(res2.displacements["n0"]), np.zeros(6)) < 1.0e-10
    assert _relative_vector_error(np.array(res8.displacements["n0"]), np.zeros(6)) < 1.0e-10

    assert _relative_vector_error(
        np.array(res2.displacements["n2"]), np.array(res1.displacements["n1"])
    ) < 1.0e-10
    assert _relative_vector_error(
        np.array(res8.displacements["n8"]), np.array(res1.displacements["n1"])
    ) < 1.0e-10

    assert _relative_vector_error(
        np.array(res8.displacements["n4"]), np.array(res2.displacements["n1"])
    ) < 1.0e-10

