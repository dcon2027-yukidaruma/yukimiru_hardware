"""CAE audit 指摘事項の回帰テスト。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from cae.checks import MemberAllowables, check_member_stress
from cae.models import BeamElement, BoundaryCondition, DistributedLoad, FrameModel, Material, Node, Section
from cae.solver import solve_frame

RTOL = 1.0e-10
ATOL = 1.0e-10


def _circ_section(diameter_m: float) -> Section:
    r = diameter_m / 2.0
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


def test_global_tx_is_projected_onto_element_axis() -> None:
    """全体座標系の tx は要素軸方向成分に射影されねじり変形を生じる。"""
    mat = _steel()
    sec = _circ_section(0.10)
    J = sec.torsional_constant_m4
    G = mat.shear_modulus_pa

    L = 2.0
    # X-Y 面内で 45° 傾いた部材
    e_x = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    nodes = [
        Node(id="a", x_m=0.0, y_m=0.0, z_m=0.0),
        Node(id="b", x_m=L * e_x[0], y_m=L * e_x[1], z_m=0.0),
    ]
    elem = BeamElement(id="bar", node_i_id="a", node_j_id="b", material=mat, section=sec)
    bcs = [BoundaryCondition(node_id="a", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]

    T_global = 1000.0  # N*m/m, global X 周りトルク密度
    model = FrameModel(
        nodes=nodes,
        elements=[elem],
        boundary_conditions=bcs,
        distributed_loads=[DistributedLoad(element_id="bar", coordinate_system="global", tx_nm_m=T_global)],
    )
    result = solve_frame(model)

    # global X 周りトルクを要素軸に射影
    t_local = T_global * e_x[0]
    twist_axis = t_local * L / (G * J)
    # global X 周り回転は軸方向ねじれ角の global X 成分
    expected_rx = twist_axis * e_x[0]
    actual_rx = float(result.displacements["b"][3])

    assert actual_rx == pytest.approx(expected_rx, abs=1.0e-8)


def test_member_stress_uses_bending_allowable_for_pure_bending() -> None:
    """純曲げ部材の合成法線応力照査は許容曲げ応力を容量とする。"""
    sigma = 150.0e6  # Pa
    allowables = MemberAllowables(
        allowable_bending_stress_pa=235.0e6,
        allowable_axial_stress_pa=100.0e6,
        allowable_shear_stress_pa=135.0e6,
    )
    result = check_member_stress("beam", sigma, allowables)

    expected_sf = 235.0e6 / sigma
    assert result.passed
    assert result.capacity == allowables.allowable_bending_stress_pa
    assert result.safety_factor == pytest.approx(expected_sf, abs=1.0e-9)
    assert "曲げ" in result.detail


def test_axis_aligned_global_and_local_tx_are_equivalent() -> None:
    """global X 軸と一致する部材では global/local の tx 指定が同じねじれを生じる。"""
    mat = _steel()
    sec = _circ_section(0.10)
    G = mat.shear_modulus_pa
    J = sec.torsional_constant_m4
    L = 2.0

    nodes = [
        Node(id="a", x_m=0.0, y_m=0.0, z_m=0.0),
        Node(id="b", x_m=L, y_m=0.0, z_m=0.0),
    ]
    elem = BeamElement(id="bar", node_i_id="a", node_j_id="b", material=mat, section=sec)
    bcs = [BoundaryCondition(node_id="a", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]

    T = 1000.0  # N*m/m
    model_global = FrameModel(
        nodes=nodes,
        elements=[elem],
        boundary_conditions=bcs,
        distributed_loads=[DistributedLoad(element_id="bar", coordinate_system="global", tx_nm_m=T)],
    )
    model_local = model_global.model_copy(
        update={
            "distributed_loads": [DistributedLoad(element_id="bar", coordinate_system="local", tx_nm_m=T)]
        }
    )

    result_global = solve_frame(model_global)
    result_local = solve_frame(model_local)

    expected_rx = T * L / (G * J)
    assert float(result_global.displacements["b"][3]) == pytest.approx(expected_rx, rel=RTOL, abs=ATOL)
    assert float(result_local.displacements["b"][3]) == pytest.approx(expected_rx, rel=RTOL, abs=ATOL)
