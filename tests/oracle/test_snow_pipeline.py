"""結合オラクル A: 積雪荷重 → ソルバー。"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from cae.loads import snow_load_to_distributed
from cae.models import BeamElement, BoundaryCondition, FrameModel, Material, Node, Section
from cae.solver import solve_frame


def _rect_section() -> Section:
    b = 0.10
    h = 0.20
    area = b * h
    iy = b * h**3 / 12.0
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


def _circ_section() -> Section:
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


def _make_model(
    length_m: float,
    theta_deg: float,
    phi_deg: float,
    mode: str,
    roll_rad: float,
    num_elements: int,
    section: Section,
    snow_load_pa: float,
    tributary_width_m: float,
) -> tuple[FrameModel, float]:
    """固定端片持ち梁（全 6 自由度）と積雪荷重を作成する。"""
    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    base = np.array(
        [math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), math.sin(theta)],
        dtype=float,
    )

    if mode == "uphill":
        direction = base
        swap = False
    elif mode == "downhill":
        direction = -base
        swap = False
    elif mode == "reversed":
        direction = base
        swap = True
    else:
        raise ValueError(mode)

    material = Material(id="steel", youngs_modulus_pa=205.0e9, shear_modulus_pa=79.2e9)
    nodes = [
        Node(
            id=f"n{i}",
            x_m=float(direction[0] * length_m * i / num_elements),
            y_m=float(direction[1] * length_m * i / num_elements),
            z_m=float(direction[2] * length_m * i / num_elements),
        )
        for i in range(num_elements + 1)
    ]

    if swap:
        elements = [
            BeamElement(
                id=f"b{i}",
                node_i_id=f"n{i+1}",
                node_j_id=f"n{i}",
                material=material,
                section=section,
                roll_rad=roll_rad,
            )
            for i in range(num_elements)
        ]
    else:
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

    boundary_conditions = [BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)]
    distributed_loads = [
        snow_load_to_distributed(snow_load_pa, theta, tributary_width_m, f"b{i}")
        for i in range(num_elements)
    ]

    model = FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=boundary_conditions,
        distributed_loads=distributed_loads,
    )
    horizontal_length = length_m * math.cos(theta)
    return model, horizontal_length


_LENGTHS = [0.5, 6.0]
_NUM_ELEMENTS = [1, 4]
_PHI_DEGS = [0, 37, 90, 200]
_MODES = ["uphill", "downhill", "reversed"]
_ROLL_RADS = [0.0, 0.3, math.pi / 2.0, -1.1]
_SNOW_LOADS = [500.0, 1000.0]
_TRIBUTARY_WIDTHS = [0.5, 1.0]


@pytest.mark.parametrize(
    "section",
    [_rect_section(), _circ_section()],
    ids=lambda s: s.id,
)
@pytest.mark.parametrize(
    "theta_deg",
    [0, 10, 32, 60, 80],
    ids=lambda t: f"theta{t}",
)
def test_snow_load_equilibrium(theta_deg: float, section: Section) -> None:
    """積雪荷重下の片持ち梁について、全 3,840 パターンをループ検証する。"""
    for length_m, num_elements, phi_deg, mode, roll_rad, snow_load_pa, tributary_width_m in itertools.product(
        _LENGTHS,
        _NUM_ELEMENTS,
        _PHI_DEGS,
        _MODES,
        _ROLL_RADS,
        _SNOW_LOADS,
        _TRIBUTARY_WIDTHS,
    ):
        model, horizontal_length = _make_model(
            length_m,
            theta_deg,
            phi_deg,
            mode,
            roll_rad,
            num_elements,
            section,
            snow_load_pa,
            tributary_width_m,
        )
        result = solve_frame(model)

        W = snow_load_pa * tributary_width_m * horizontal_length
        force_scale = max(W, 1.0)
        moment_scale = max(W * length_m, 1.0)
        force_tol = 1.0e-10 * force_scale
        moment_tol = 1.0e-10 * moment_scale

        coords = {n.id: n.coordinates() for n in model.nodes}

        reaction_force_sum = np.zeros(3, dtype=float)
        reaction_moment_sum = np.zeros(3, dtype=float)
        for node in model.nodes:
            r = coords[node.id]
            rf = np.array(result.reactions[node.id][:3], dtype=float)
            rm = np.array(result.reactions[node.id][3:], dtype=float)
            reaction_force_sum += rf
            reaction_moment_sum += rm + np.cross(r, rf)

        # 積雪荷重は要素中点に作用する鉛直下向き合力として集計
        external_moment = np.zeros(3, dtype=float)
        for element in model.elements:
            r_i = coords[element.node_i_id]
            r_j = coords[element.node_j_id]
            r_c = (r_i + r_j) / 2.0
            le = float(np.linalg.norm(r_j - r_i))
            we = snow_load_pa * tributary_width_m * le * math.cos(math.radians(theta_deg))
            external_moment += np.cross(r_c, np.array([0.0, 0.0, -we], dtype=float))

        label = (
            f"L={length_m}, N={num_elements}, phi={phi_deg}, mode={mode}, "
            f"roll={roll_rad:.4f}, q0={snow_load_pa}, b={tributary_width_m}"
        )

        # 1) 反力 Z 成分の合計 = +W
        assert abs(reaction_force_sum[2] - W) <= force_tol, (
            f"Z reaction {reaction_force_sum[2]} != W {W} ({label})"
        )
        # 2) 反力 X, Y 成分の合計 = 0
        assert abs(reaction_force_sum[0]) <= force_tol, f"X reaction != 0 ({label})"
        assert abs(reaction_force_sum[1]) <= force_tol, f"Y reaction != 0 ({label})"
        # 3) モーメント釣り合い
        assert np.linalg.norm(reaction_moment_sum + external_moment) <= moment_tol, (
            f"moment equilibrium ({label})"
        )
        # 4) 固定端の反力 X, Y は 0
        fixed_reaction = np.array(result.reactions["n0"][:3], dtype=float)
        assert abs(fixed_reaction[0]) <= force_tol, f"fixed X reaction != 0 ({label})"
        assert abs(fixed_reaction[1]) <= force_tol, f"fixed Y reaction != 0 ({label})"

