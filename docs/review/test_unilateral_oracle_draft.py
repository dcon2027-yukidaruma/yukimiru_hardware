"""人手レビュー用の独立解析解案。未実装 API のため現時点では失敗する。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cae.models import BeamElement, BoundaryCondition, Material, NodalLoad, Node, Section
from cae.solver import SingularStiffnessError

RTOL = 1.0e-10
FORCE_SCALE_N = 1000.0
DISPLACEMENT_SCALE_M = 0.002


def _api():
    # Import inside each test so collection remains possible before implementation.
    from cae.unilateral import (  # noqa: PLC0415
        CompressionSupport,
        TrussElement,
        UnilateralFrameModel,
        solve_unilateral,
        truss_stiffness_global,
    )

    return CompressionSupport, TrussElement, UnilateralFrameModel, solve_unilateral, truss_stiffness_global


def _close(actual: float, expected: float, scale: float) -> None:
    assert abs(actual - expected) / scale <= RTOL


def _beam_section() -> Section:
    return Section(
        id="beam_section",
        shape="rectangular",
        area_m2=0.01,
        moment_of_inertia_y_m4=1.0e-5,
        moment_of_inertia_z_m4=1.0e-5,
        torsional_constant_m4=1.0e-5,
        section_modulus_y_m3=2.0e-4,
        section_modulus_z_m3=2.0e-4,
    )


def _beam_nodes_and_elements():
    nodes = [
        Node(id="A", x_m=0.0, y_m=0.0, z_m=0.0),
        Node(id="M", x_m=0.5, y_m=0.0, z_m=0.0),
        Node(id="B", x_m=1.0, y_m=0.0, z_m=0.0),
        Node(id="C", x_m=2.0, y_m=0.0, z_m=0.0),
    ]
    material = Material(id="steel", youngs_modulus_pa=200.0e9, shear_modulus_pa=80.0e9)
    section = _beam_section()
    beams = [
        BeamElement(id=f"{i}{j}", node_i_id=i, node_j_id=j, material=material, section=section)
        for i, j in [("A", "M"), ("M", "B"), ("B", "C")]
    ]
    # Restrict the beam to x-z bending: uz and ry remain free.
    boundaries = [BoundaryCondition(node_id=n.id, ux=True, uy=True, rx=True, rz=True) for n in nodes]
    return nodes, beams, boundaries


def test_symmetric_two_wire_hanger_and_pure_axial_stiffness() -> None:
    _, TrussElement, Model, solve, stiffness = _api()
    nodes = [
        Node(id="top", x_m=0.0, y_m=0.0, z_m=1.0),
        Node(id="left", x_m=-1.0, y_m=0.0, z_m=0.0),
        Node(id="right", x_m=1.0, y_m=0.0, z_m=0.0),
    ]
    trusses = [
        TrussElement(id=side, node_i_id="top", node_j_id=side, ea_n=500_000.0, tension_only=True)
        for side in ("left", "right")
    ]
    boundary_conditions = [
        BoundaryCondition(node_id="top", uy=True, rx=True, ry=True, rz=True),
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
        BoundaryCondition(node_id="right", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
    ]
    model = Model(
        nodes=nodes,
        beam_elements=[],
        truss_elements=trusses,
        boundary_conditions=boundary_conditions,
        compression_supports=[],
        nodal_loads=[NodalLoad(node_id="top", fz_n=1000.0)],
    )
    result = solve(model, max_iterations=10)
    _close(result.displacements["top"][2], 0.002 * math.sqrt(2), DISPLACEMENT_SCALE_M)
    _close(result.displacements["top"][0], 0.0, DISPLACEMENT_SCALE_M)
    for side in ("left", "right"):
        force_n = result.truss_axial_forces_n[side]
        _close(force_n, 500.0 * math.sqrt(2), FORCE_SCALE_N)
        index = 1 if side == "left" else 2
        direction = (nodes[index].coordinates() - nodes[0].coordinates()) / math.sqrt(2)
        relative_displacement = np.asarray(result.displacements[side][:3]) - np.asarray(result.displacements["top"][:3])
        _close(float(direction @ relative_displacement), 0.002, DISPLACEMENT_SCALE_M)
        _close(result.reactions[side][2], -500.0, FORCE_SCALE_N)

    k = np.asarray(stiffness(nodes[0], nodes[1], 500_000.0))
    assert k.shape == (12, 12)
    rotations = [3, 4, 5, 9, 10, 11]
    assert np.max(np.abs(k[rotations, :])) / 500_000.0 <= RTOL
    assert np.max(np.abs(k[:, rotations])) / 500_000.0 <= RTOL
    # Y is transverse to this member and must have no stiffness.
    assert np.max(np.abs(k[[1, 7], :])) / 500_000.0 <= RTOL


def test_opposing_wires_remove_compression_member() -> None:
    _, TrussElement, Model, solve, _ = _api()
    nodes = [
        Node(id="center", x_m=0.0, y_m=0.0, z_m=0.0),
        Node(id="left", x_m=-1.0, y_m=0.0, z_m=0.0),
        Node(id="right", x_m=1.0, y_m=0.0, z_m=0.0),
    ]
    trusses = [
        TrussElement(id=side, node_i_id="center", node_j_id=side, ea_n=500_000.0, tension_only=True)
        for side in ("left", "right")
    ]
    boundary_conditions = [
        BoundaryCondition(node_id="center", uy=True, uz=True, rx=True, ry=True, rz=True),
        BoundaryCondition(node_id="left", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
        BoundaryCondition(node_id="right", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
    ]
    result = solve(
        Model(
            nodes=nodes,
            beam_elements=[],
            truss_elements=trusses,
            boundary_conditions=boundary_conditions,
            compression_supports=[],
            nodal_loads=[NodalLoad(node_id="center", fx_n=1000.0)],
        ),
        max_iterations=10,
    )
    _close(result.displacements["center"][0], 0.002, DISPLACEMENT_SCALE_M)
    _close(result.truss_axial_forces_n["left"], 1000.0, FORCE_SCALE_N)
    _close(result.truss_axial_forces_n["right"], 0.0, FORCE_SCALE_N)
    _close(result.reactions["left"][0], -1000.0, FORCE_SCALE_N)
    _close(result.reactions["right"][0], 0.0, FORCE_SCALE_N)


@pytest.mark.parametrize(
    "load_node, reaction_a_n, reaction_b_n, wire_force_n, displacement_a_m",
    [("C", 0.0, 2000.0, 1000.0, 0.002), ("M", 500.0, 500.0, 0.0, 0.0)],
)
def test_beam_contact_and_wire(load_node, reaction_a_n, reaction_b_n, wire_force_n, displacement_a_m) -> None:
    Support, TrussElement, Model, solve, _ = _api()
    nodes, beams, boundaries = _beam_nodes_and_elements()
    nodes.append(Node(id="D", x_m=0.0, y_m=0.0, z_m=-1.0))
    boundaries.append(BoundaryCondition(node_id="D", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True))
    result = solve(
        Model(
            nodes=nodes,
            beam_elements=beams,
            truss_elements=[TrussElement(id="wire", node_i_id="A", node_j_id="D", ea_n=500_000.0,
                                        tension_only=True)],
            boundary_conditions=boundaries,
            compression_supports=[Support(node_id="A"), Support(node_id="B")],
            nodal_loads=[NodalLoad(node_id=load_node, fz_n=-1000.0)],
        ),
        max_iterations=10,
    )
    _close(result.reactions["A"][2], reaction_a_n, FORCE_SCALE_N)
    _close(result.reactions["B"][2], reaction_b_n, FORCE_SCALE_N)
    _close(result.truss_axial_forces_n["wire"], wire_force_n, FORCE_SCALE_N)
    _close(result.displacements["A"][2], displacement_a_m, DISPLACEMENT_SCALE_M)
    _close(result.reactions["D"][2], -wire_force_n, FORCE_SCALE_N)


def test_lift_off_mechanism_raises() -> None:
    Support, _, Model, solve, _ = _api()
    nodes, beams, boundaries = _beam_nodes_and_elements()
    model = Model(
        nodes=nodes,
        beam_elements=beams,
        truss_elements=[],
        boundary_conditions=boundaries,
        compression_supports=[Support(node_id="A"), Support(node_id="B")],
        nodal_loads=[NodalLoad(node_id="B", fz_n=1000.0)],
    )
    with pytest.raises(SingularStiffnessError):
        solve(model, max_iterations=10)


@pytest.mark.parametrize("vertical_load_n, expected_rx_n, expected_rz_n", [(-1000.0, -1000.0, 1000.0),
                                                                           (1000.0, 0.0, 0.0)])
def test_horizontal_restraint_only_when_contact_active(vertical_load_n, expected_rx_n, expected_rz_n) -> None:
    Support, TrussElement, Model, solve, _ = _api()
    nodes = [
        Node(id="contact", x_m=0.0, y_m=0.0, z_m=1.0),
        Node(id="left", x_m=-1.0, y_m=0.0, z_m=1.0),
        Node(id="down", x_m=0.0, y_m=0.0, z_m=0.0),
    ]
    boundaries = [BoundaryCondition(node_id="contact", uy=True, rx=True, ry=True, rz=True)]
    boundaries.extend(
        BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)
        for node_id in ("left", "down")
    )
    model = Model(
        nodes=nodes,
        beam_elements=[],
        truss_elements=[
            TrussElement(id=side, node_i_id="contact", node_j_id=side, ea_n=500_000.0, tension_only=True)
            for side in ("left", "down")
        ],
        boundary_conditions=boundaries,
        compression_supports=[Support(node_id="contact", restrain_horizontal_when_active=True)],
        nodal_loads=[NodalLoad(node_id="contact", fx_n=1000.0, fz_n=vertical_load_n)],
    )
    result = solve(model, max_iterations=10)
    _close(result.reactions["contact"][0], expected_rx_n, FORCE_SCALE_N)
    _close(result.reactions["contact"][2], expected_rz_n, FORCE_SCALE_N)
    _close(result.truss_axial_forces_n["left"], 1000.0 + expected_rx_n, FORCE_SCALE_N)
    _close(result.truss_axial_forces_n["down"], max(0.0, vertical_load_n), FORCE_SCALE_N)
