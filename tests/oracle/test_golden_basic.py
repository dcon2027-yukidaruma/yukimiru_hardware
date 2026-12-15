"""解析解オラクル D。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from cae.models import BeamElement, BoundaryCondition, DistributedLoad, FrameModel, Material, NodalLoad, Node, Section
from cae.solver import solve_frame


def _spec_steel() -> Material:
    return Material(id="steel_spec", youngs_modulus_pa=205.0e9, shear_modulus_pa=79.2e9)


def _spec_section() -> Section:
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


RTOL = 1.0e-10


# ---------------------------------------------------------------------------
# 片持ち梁・先端集中荷重
# ---------------------------------------------------------------------------
def test_cantilever_point_load() -> None:
    L = 2.0
    P = 1000.0
    mat = _spec_steel()
    sec = _spec_section()
    nodes = [Node(id="fixed", x_m=0.0, y_m=0.0, z_m=0.0), Node(id="tip", x_m=L, y_m=0.0, z_m=0.0)]
    elements = [BeamElement(id="beam", node_i_id="fixed", node_j_id="tip", material=mat, section=sec)]
    bcs = [BoundaryCondition(node_id="fixed", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
    loaded = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        nodal_loads=[NodalLoad(node_id="tip", fy_n=-P)],
    )
    result = solve_frame(loaded)

    delta = -float(result.displacements["tip"][1])
    assert abs(delta - 0.13008130081300814) / 0.13008130081300814 < RTOL

    theta = abs(float(result.displacements["tip"][5]))
    assert abs(theta - 0.0975609756097561) / 0.0975609756097561 < RTOL

    react_mz = float(result.reactions["fixed"][5])
    assert abs(react_mz - P * L) / (P * L) < RTOL


# ---------------------------------------------------------------------------
# 片持ち梁・等分布荷重
# ---------------------------------------------------------------------------
def test_cantilever_uniform_load() -> None:
    L = 2.0
    w = 1000.0
    mat = _spec_steel()
    sec = _spec_section()
    nodes = [Node(id="fixed", x_m=0.0, y_m=0.0, z_m=0.0), Node(id="tip", x_m=L, y_m=0.0, z_m=0.0)]
    elements = [BeamElement(id="beam", node_i_id="fixed", node_j_id="tip", material=mat, section=sec)]
    bcs = [BoundaryCondition(node_id="fixed", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
    loaded = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        distributed_loads=[DistributedLoad(element_id="beam", qy_n_m=-w)],
    )
    result = solve_frame(loaded)

    delta = -float(result.displacements["tip"][1])
    assert abs(delta - 0.0975609756097561) / 0.0975609756097561 < RTOL


# ---------------------------------------------------------------------------
# 単純支持梁・等分布荷重
# ---------------------------------------------------------------------------
def _simply_supported_beam(length_m: float, num_elements: int) -> FrameModel:
    mat = _spec_steel()
    sec = _spec_section()
    nodes = [Node(id=f"n{i}", x_m=length_m * i / num_elements, y_m=0.0, z_m=0.0) for i in range(num_elements + 1)]
    elements = [
        BeamElement(id=f"b{i}", node_i_id=f"n{i}", node_j_id=f"n{i+1}", material=mat, section=sec)
        for i in range(num_elements)
    ]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        BoundaryCondition(node_id=f"n{num_elements}", uy=True, uz=True),
    ]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)


@pytest.mark.parametrize("num_elements", [2, 8])
def test_simply_supported_uniform_load(num_elements: int) -> None:
    L = 2.0
    w = 1000.0
    model = _simply_supported_beam(L, num_elements)
    loaded = FrameModel(
        nodes=model.nodes,
        elements=model.elements,
        boundary_conditions=model.boundary_conditions,
        distributed_loads=[DistributedLoad(element_id=f"b{i}", qy_n_m=-w) for i in range(num_elements)],
    )
    result = solve_frame(loaded)

    center_id = f"n{num_elements // 2}"
    center_disp = np.array(result.displacements[center_id][:3])
    delta = float(np.dot(center_disp, np.array([0.0, -1.0, 0.0])))
    assert abs(delta - 0.010162601626016261) / 0.010162601626016261 < RTOL

    left_react = np.array(result.reactions["n0"][:3])
    R_left = abs(float(np.dot(left_react, np.array([0.0, 1.0, 0.0]))))
    moment_center = R_left * L / 2.0 - w * (L / 2.0) * (L / 2.0) / 2.0
    assert abs(moment_center - 500.0) / 500.0 < RTOL


# ---------------------------------------------------------------------------
# 軸力・ねじり
# ---------------------------------------------------------------------------
def test_axial_and_torsion() -> None:
    L = 3.0
    mat = _spec_steel()
    sec = _spec_section()
    nodes = [Node(id="a", x_m=0.0, y_m=0.0, z_m=0.0), Node(id="b", x_m=L, y_m=0.0, z_m=0.0)]
    elements = [BeamElement(id="bar", node_i_id="a", node_j_id="b", material=mat, section=sec)]
    bcs = [BoundaryCondition(node_id="a", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
    N_force = 10000.0
    T_torque = 500.0
    loaded = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=bcs,
        nodal_loads=[NodalLoad(node_id="b", fx_n=N_force, mx_nm=T_torque)],
    )
    result = solve_frame(loaded)

    delta_theory = N_force * L / (mat.youngs_modulus_pa * sec.area_m2)
    assert abs(result.displacements["b"][0] - delta_theory) / delta_theory < RTOL

    twist_theory = T_torque * L / (mat.shear_modulus_pa * sec.torsional_constant_m4)
    assert abs(result.displacements["b"][3] - twist_theory) / twist_theory < RTOL

