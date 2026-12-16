"""Phase1 架台（代替案B）の FrameModel ビルダー。"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from cae.models import (
    BeamElement,
    BoundaryCondition,
    DistributedLoad,
    FrameModel,
    Material,
    Node,
    Section,
)
from params.schema import load_materials, load_project_spec


def _node_id(prefix: str, x_mm: float) -> str:
    return f"{prefix}_{x_mm:.1f}".replace(".", "_")


def _rectangular_2x4_section(mat: object) -> Section:
    """2×4 材の断面特性をサン・ヴナン近似式で計算する。

    2×4 材は「縦使い（高さ h 方向が屋根面法線）」とし、
    屋根面法線方向の曲げに強軸（bh^3/12）を効かせる。
    cae/solver.py の局所座標系では、垂木の屋根面法線変位は
    x-y 面曲げに対応し Iz を使うため、Iz に強軸、Iy に弱軸を割り当てる。
    """
    b_m = mat.rectangular_width_mm / 1000.0
    h_m = mat.rectangular_height_mm / 1000.0

    area_m2 = b_m * h_m
    i_strong_m4 = b_m * h_m**3 / 12.0
    i_weak_m4 = h_m * b_m**3 / 12.0

    # サン・ヴナンねじり定数近似式（b <= h）
    ratio = b_m / h_m
    j_m4 = h_m * b_m**3 * (1.0 / 3.0 - 0.21 * ratio * (1.0 - ratio**4 / 12.0))

    return Section(
        id="sugi_2x4_section",
        shape="rectangular",
        area_m2=area_m2,
        moment_of_inertia_y_m4=i_weak_m4,
        moment_of_inertia_z_m4=i_strong_m4,
        torsional_constant_m4=j_m4,
        section_modulus_y_m3=i_weak_m4 / (b_m / 2.0),
        section_modulus_z_m3=i_strong_m4 / (h_m / 2.0),
    )


def _circular_pipe_section(d_mm: float, t_mm: float) -> Section:
    """円形鋼管の断面特性を計算する。"""
    d_m = d_mm / 1000.0
    t_m = t_mm / 1000.0
    d_inner_m = d_m - 2.0 * t_m

    area_m2 = math.pi / 4.0 * (d_m**2 - d_inner_m**2)
    i_m4 = math.pi / 64.0 * (d_m**4 - d_inner_m**4)
    j_m4 = math.pi / 32.0 * (d_m**4 - d_inner_m**4)

    return Section(
        id="STK500_section",
        shape="circular",
        area_m2=area_m2,
        moment_of_inertia_y_m4=i_m4,
        moment_of_inertia_z_m4=i_m4,
        torsional_constant_m4=j_m4,
        section_modulus_y_m3=i_m4 / (d_m / 2.0),
        section_modulus_z_m3=i_m4 / (d_m / 2.0),
    )


def _create_material(mat: object, id_: str) -> Material:
    e_pa = (mat.young_modulus or 0.0) * 1.0e6
    nu = mat.poisson_ratio or 0.0
    if nu <= 0.0:
        g_pa = e_pa / 2.0
    else:
        g_pa = e_pa / (2.0 * (1.0 + nu))
    return Material(
        id=id_,
        youngs_modulus_pa=e_pa,
        shear_modulus_pa=g_pa,
        density_kg_m3=mat.density,
    )


def _p3_node_ids(x_locations_mm: list[float], suffix: str) -> list[str]:
    return [_node_id(f"P3{suffix}", x) for x in x_locations_mm]


def get_allowables() -> dict[str, float]:
    """照査用の許容値を params/ から取得する。"""
    mats = load_materials()
    return {
        "purlin_allowable_bending_pa": (
            mats.materials["sugi_2x4"].allowable_bending_stress_mpa or 0.0
        ) * 1.0e6,
        "purlin_allowable_shear_pa": (
            mats.materials["sugi_2x4"].allowable_shear_stress_mpa or 0.0
        ) * 1.0e6,
        "p3_allowable_bending_pa": (
            mats.materials["STK500"].allowable_bending_stress_mpa or 0.0
        ) * 1.0e6,
        "p3_allowable_shear_pa": (
            mats.materials["STK500"].allowable_shear_stress_mpa or 0.0
        ) * 1.0e6,
        "clamp_orthogonal_n": mats.materials["clamp_orthogonal"].allowable_slip_force_n
        or 0.0,
        "clamp_free_n": mats.materials["clamp_free"].allowable_slip_force_n or 0.0,
    }


def build_phase1_frame_model(case: Literal["case1", "case2"]) -> FrameModel:
    """params/ から代替案Bの FrameModel を構築する。"""
    spec = load_project_spec()
    mats = load_materials()
    struct = spec.structure
    loads = spec.loads

    sugi_mat = mats.materials["sugi_2x4"]
    stk_mat = mats.materials["STK500"]
    purlin_material = _create_material(sugi_mat, "sugi_2x4")
    p3_material = _create_material(stk_mat, "STK500")

    purlin_section = _rectangular_2x4_section(sugi_mat)
    p3_section = _circular_pipe_section(
        stk_mat.circular_diameter_mm or 0.0,
        stk_mat.circular_thickness_mm or 0.0,
    )

    eave_z_m = struct.eave_height_mm / 1000.0
    ridge_z_m = struct.ridge_height_mm / 1000.0
    bay_m = struct.bay_spacing_mm / 1000.0
    p3_xs_mm = sorted(dict.fromkeys(
        [0.0] + struct.p3_support_locations_x_mm + struct.purlin_locations_x_mm + [struct.p3_length_mm]
    ))
    support_xs_mm = struct.p3_support_locations_x_mm
    purlin_xs_mm = struct.purlin_locations_x_mm

    nodes: list[Node] = []
    p3f_ids = _p3_node_ids(p3_xs_mm, "F")
    p3r_ids = _p3_node_ids(p3_xs_mm, "R")
    for x_mm, nid in zip(p3_xs_mm, p3f_ids):
        nodes.append(Node(id=nid, x_m=x_mm / 1000.0, y_m=0.0, z_m=eave_z_m))
    for x_mm, nid in zip(p3_xs_mm, p3r_ids):
        nodes.append(Node(id=nid, x_m=x_mm / 1000.0, y_m=bay_m, z_m=ridge_z_m))
    nodes.extend([
        Node(id="LEG_F_100", x_m=support_xs_mm[0] / 1000.0, y_m=0.0, z_m=0.0),
        Node(id="LEG_F_1100", x_m=support_xs_mm[1] / 1000.0, y_m=0.0, z_m=0.0),
        Node(id="LEG_R_100", x_m=support_xs_mm[0] / 1000.0, y_m=bay_m, z_m=0.0),
        Node(id="LEG_R_1100", x_m=support_xs_mm[1] / 1000.0, y_m=bay_m, z_m=0.0),
    ])

    p3f_by_x = dict(zip(p3_xs_mm, p3f_ids))
    p3r_by_x = dict(zip(p3_xs_mm, p3r_ids))

    # 垂木の中間節点（スパン中央）を追加し、2分割する。
    # case1 では後端をローラー支承として、P3R 節点から屋根面法線方向に
    # 10 mm オフセットした独立節点を設ける。
    purlin_mid_nodes: dict[int, str] = {}
    purlin_roller_nodes: dict[int, str] = {}
    for idx, x_mm in enumerate(purlin_xs_mm):
        mid_id = f"PURLIN_{idx + 1}_M"
        xf = p3f_by_x[x_mm]
        xr = p3r_by_x[x_mm]
        xi_f = next(n for n in nodes if n.id == xf)
        xi_r = next(n for n in nodes if n.id == xr)
        front_coord = np.array([xi_f.x_m, xi_f.y_m, xi_f.z_m])
        rear_coord = np.array([xi_r.x_m, xi_r.y_m, xi_r.z_m])
        e_x = (rear_coord - front_coord) / float(np.linalg.norm(rear_coord - front_coord))
        n = np.cross(np.array([1.0, 0.0, 0.0]), e_x)
        n = n / float(np.linalg.norm(n))
        if case == "case1":
            roller_id = f"PURLIN_{idx + 1}_R_ROLLER"
            span_vec = rear_coord - front_coord
            l0 = float(np.linalg.norm(span_vec))
            e_x = span_vec / l0
            d = 0.01
            a = (-l0 + float(np.sqrt(l0**2 - 4.0 * d**2))) / 2.0
            roller_coord = rear_coord + a * e_x + d * n
            nodes.append(Node(
                id=roller_id,
                x_m=float(roller_coord[0]),
                y_m=float(roller_coord[1]),
                z_m=float(roller_coord[2]),
            ))
            purlin_roller_nodes[idx] = roller_id
            mid_coord = (front_coord + roller_coord) / 2.0
        else:
            mid_coord = (front_coord + rear_coord) / 2.0
        nodes.append(Node(
            id=mid_id,
            x_m=float(mid_coord[0]),
            y_m=float(mid_coord[1]),
            z_m=float(mid_coord[2]),
        ))
        purlin_mid_nodes[idx] = mid_id

    def is_support(x: float) -> bool:
        return any(abs(x - sx) < 0.1 for sx in support_xs_mm)

    elements: list[BeamElement] = []
    for suffix, ids in (("F", p3f_ids), ("R", p3r_ids)):
        for i in range(len(p3_xs_mm) - 1):
            xi, xj = p3_xs_mm[i], p3_xs_mm[i + 1]
            elem_id = f"P3{suffix}_{xi:.1f}_{xj:.1f}".replace(".", "_")
            elements.append(BeamElement(
                id=elem_id,
                node_i_id=ids[i],
                node_j_id=ids[i + 1],
                material=p3_material,
                section=p3_section,
            ))

    for idx, x_mm in enumerate(purlin_xs_mm):
        mid_id = purlin_mid_nodes[idx]
        front_id = p3f_by_x[x_mm]
        rear_id = p3r_by_x[x_mm]
        # case1: 後端はローラー節点に接続。case2: P3R 節点にピン接続。
        purlin_rear_id = purlin_roller_nodes[idx] if case == "case1" else rear_id
        # 前端は両ケースともピン（my/mz 解放）。
        elements.append(BeamElement(
            id=f"PURLIN_{idx + 1}_A",
            node_i_id=front_id,
            node_j_id=mid_id,
            material=purlin_material,
            section=purlin_section,
            release_start_my=True,
            release_start_mz=True,
        ))
        if case == "case1":
            # case1 ローラー側：PURLIN_B 後端はローラー節点に剛接し、
            # ローラー節点を P3R へ両端ピン解放の短いリンクで接続する。
            elements.append(BeamElement(
                id=f"PURLIN_{idx + 1}_B",
                node_i_id=mid_id,
                node_j_id=purlin_rear_id,
                material=purlin_material,
                section=purlin_section,
            ))
            elements.append(BeamElement(
                id=f"PURLIN_{idx + 1}_ROLLER_LINK",
                node_i_id=rear_id,
                node_j_id=purlin_rear_id,
                material=p3_material,
                section=p3_section,
                release_start_my=True,
                release_start_mz=True,
                release_end_my=True,
                release_end_mz=True,
            ))
        else:
            # case2 両端ピン：垂木後端を P3R に my/mz 解放で接続。
            elements.append(BeamElement(
                id=f"PURLIN_{idx + 1}_B",
                node_i_id=mid_id,
                node_j_id=purlin_rear_id,
                material=purlin_material,
                section=purlin_section,
                release_end_my=True,
                release_end_mz=True,
            ))

    for leg_id, sx, p3_nid in (
        ("LEG_F_100", support_xs_mm[0], p3f_by_x[support_xs_mm[0]]),
        ("LEG_F_1100", support_xs_mm[1], p3f_by_x[support_xs_mm[1]]),
        ("LEG_R_100", support_xs_mm[0], p3r_by_x[support_xs_mm[0]]),
        ("LEG_R_1100", support_xs_mm[1], p3r_by_x[support_xs_mm[1]]),
    ):
        # 支柱脚側を node_i、P3 接続側を node_j とする。
        # 脚は固定端とする。上端は XZ 面内（local mz）の曲げモーメントのみ
        # ピン解放し、門型ラーメン効果を消す。local my（X軸回り）の解放は
        # P3 パイプの空回りメカニズムを作るため入れない。
        elements.append(BeamElement(
            id=leg_id,
            node_i_id=leg_id,
            node_j_id=p3_nid,
            material=p3_material,
            section=p3_section,
            release_end_my=False,
            release_end_mz=True,
        ))

    boundary_conditions: list[BoundaryCondition] = []
    for leg_id in ("LEG_F_100", "LEG_F_1100", "LEG_R_100", "LEG_R_1100"):
        # 支柱脚は固定端とし、門型フレームの横倒れを防止する。
        # P3-支柱接合は支柱上端で XZ 面内曲げ（local mz）のみピンにしているため、
        # 鉛直荷重下では支柱脚の XZ 面内曲げモーメントはほぼゼロとなる。
        boundary_conditions.append(
            BoundaryCondition(
                node_id=leg_id, ux=True, uy=True, uz=True, rx=True, ry=True, rz=True
            )
        )

    # 分布荷重：合計鉛直荷重 total_roof_load_n / roof_area_m2 を垂木に分配。
    # 軒先・棟の出部分（purlin_load_span_mm まで）の荷重を等価的に含めるため、
    # 各垂木の実際の要素長合計（PURLIN_A + PURLIN_B）で分担荷重を割る。
    distributed_loads: list[DistributedLoad] = []
    total_load_n = loads.total_roof_load_n or 0.0
    roof_area_m2 = struct.roof_area_m2
    purlin_load_span_m = struct.purlin_load_span_mm / 1000.0
    tributary_widths_mm = spec.purlin_tributary_widths_mm
    if len(tributary_widths_mm) != len(purlin_xs_mm):
        raise ValueError("垂木負担幅の数と垂木位置の数が一致しません")
    if roof_area_m2 <= 0.0:
        raise ValueError("屋根面積が不正です")
    load_intensity_pa = total_load_n / roof_area_m2
    for idx, x_mm in enumerate(purlin_xs_mm):
        tributary_width_m = tributary_widths_mm[idx] / 1000.0
        elem_a = next(e for e in elements if e.id == f"PURLIN_{idx + 1}_A")
        elem_b = next(e for e in elements if e.id == f"PURLIN_{idx + 1}_B")
        xi_a = next(n for n in nodes if n.id == elem_a.node_i_id)
        xj_a = next(n for n in nodes if n.id == elem_a.node_j_id)
        xi_b = next(n for n in nodes if n.id == elem_b.node_i_id)
        xj_b = next(n for n in nodes if n.id == elem_b.node_j_id)
        len_a = float(np.linalg.norm(
            np.array([xj_a.x_m - xi_a.x_m, xj_a.y_m - xi_a.y_m, xj_a.z_m - xi_a.z_m])
        ))
        len_b = float(np.linalg.norm(
            np.array([xj_b.x_m - xi_b.x_m, xj_b.y_m - xi_b.y_m, xj_b.z_m - xi_b.z_m])
        ))
        actual_length_m = len_a + len_b
        if actual_length_m <= 0.0:
            raise ValueError("垂木要素の実長が不正です")
        # 1 本の垂木（全長）に作用する鉛直線荷重
        qz_n_m = -load_intensity_pa * tributary_width_m * (purlin_load_span_m / actual_length_m)
        # 2 分割した要素（A, B）にはそれぞれ全長換算の線荷重をかける。
        # 各要素の長さは L/2 なので、A + B の総和は qz_n_m * actual_length_m となる。
        for suffix in ("A", "B"):
            distributed_loads.append(DistributedLoad(
                element_id=f"PURLIN_{idx + 1}_{suffix}",
                coordinate_system="global",
                qz_n_m=qz_n_m,
            ))

    return FrameModel(
        nodes=nodes,
        elements=elements,
        boundary_conditions=boundary_conditions,
        distributed_loads=distributed_loads,
    )
