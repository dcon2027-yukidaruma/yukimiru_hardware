"""暫定案の入力検算と非線形境界を伴う小変位試算。安全判定ではない。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

import cae.unilateral as unilateral
from cae.models import BoundaryCondition, DistributedLoad, Material, Node
from cae.unilateral import (
    CompressionSupport,
    TrussElement,
    UnilateralFrameModel,
    solve_unilateral,
)
from params.schema import load_project_spec
from phase1.builder import _rectangular_2x4_section, build_phase1_frame_model

ROOT = Path(__file__).resolve().parent.parent

STANDARD_GRAVITY_M_S2 = 9.80665


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def pressure_and_force(area_m2: float, mass_kg: float, speed_m_s: float,
                       exposure_factor: float, coefficient: float) -> dict:
    """鉛直荷重と法線吹上げ面圧の大きさを返す。"""
    area_m2 = _positive(area_m2, "area_m2")
    mass_kg = _positive(mass_kg, "mass_kg")
    speed_m_s = _positive(speed_m_s, "speed_m_s")
    exposure_factor = _positive(exposure_factor, "exposure_factor")
    coefficient = float(coefficient)
    if not math.isfinite(coefficient) or coefficient >= 0:
        raise ValueError("uplift coefficient must be finite and negative")
    velocity_pressure_pa = 0.6 * exposure_factor * speed_m_s**2
    uplift_pressure_pa = -coefficient * velocity_pressure_pa
    return {
        "gravity_force_n": mass_kg * STANDARD_GRAVITY_M_S2,
        "gravity_pressure_pa": mass_kg * STANDARD_GRAVITY_M_S2 / area_m2,
        "velocity_pressure_pa": velocity_pressure_pa,
        "uplift_pressure_pa": uplift_pressure_pa,
        "uplift_force_n": uplift_pressure_pa * area_m2,
    }


def provisional_geometry(struct, bracing: dict) -> dict:
    """支柱・筋交い端点と地面アンカーの仮定座標を返す。"""
    xs_m = [float(x) / 1000 for x in struct.p3_support_locations_x_mm]
    width_m = _positive(struct.p3_length_mm / 1000, "p3_length_m")
    bay_m = _positive(struct.bay_spacing_mm / 1000, "bay_spacing_m")
    front_m = _positive(struct.eave_height_mm / 1000, "eave_height_m")
    rear_m = _positive(struct.ridge_height_mm / 1000, "ridge_height_m")
    if (len(xs_m) != 2 or not all(math.isfinite(x) for x in xs_m)
            or not 0 <= xs_m[0] < xs_m[1] <= width_m):
        raise ValueError("P3 supports must be two distinct ordered positions on P3")
    heights = {name: _positive(bracing[name], name) for name in (
        "side_front_height_m", "side_rear_height_m",
        "rear_left_height_m", "rear_right_height_m",
    )}
    if heights["side_front_height_m"] >= front_m or any(
        heights[name] >= rear_m for name in (
            "side_rear_height_m", "rear_left_height_m", "rear_right_height_m"
        )
    ):
        raise ValueError("brace connection must be strictly inside the supporting column")
    columns = {}
    anchors = {}
    for side, x_m, sx in (("left", xs_m[0], -1), ("right", xs_m[1], 1)):
        for end, y_m, height_m, sy in (("front", 0.0, front_m, -1),
                                       ("rear", bay_m, rear_m, 1)):
            name = f"{end}_{side}"
            columns[name] = {"base_m": [x_m, y_m, 0.0],
                             "top_m": [x_m, y_m, height_m]}
            offset_m = height_m / math.sqrt(2)
            anchors[name] = [x_m + sx * offset_m, y_m + sy * offset_m, 0.0]
    braces = {
        f"side_{side}": [[x_m, 0.0, heights["side_front_height_m"]],
                          [x_m, bay_m, heights["side_rear_height_m"]]]
        for side, x_m in (("left", xs_m[0]), ("right", xs_m[1]))
    }
    braces["rear"] = [[xs_m[0], bay_m, heights["rear_left_height_m"]],
                      [xs_m[1], bay_m, heights["rear_right_height_m"]]]
    return {"columns": columns, "brace_endpoints_m": braces, "anchors_m": anchors}


def inspect_inputs(spec, provisional: dict) -> dict:
    """計算に使用されていない入力との差も返す。許容判定は行わない。"""
    struct = spec.structure
    geometry = provisional_geometry(struct, provisional["bracing"])
    area_m2 = _positive(struct.roof_area_m2, "roof_area_m2")
    width_m = _positive(struct.overall_width_mm / 1000, "overall_width_m")
    load_span_m = _positive(struct.purlin_load_span_mm / 1000, "load_span_m")
    widths_m = [float(w) / 1000 for w in spec.purlin_tributary_widths_mm]
    if (len(widths_m) != len(struct.purlin_locations_x_mm)
            or not all(math.isfinite(w) and w > 0 for w in widths_m)):
        raise ValueError("invalid tributary widths")
    if not math.isclose(sum(widths_m) * load_span_m, area_m2, rel_tol=1e-10):
        raise ValueError("tributary load area contradicts roof area")
    if not math.isclose(width_m * load_span_m, area_m2, rel_tol=1e-10):
        raise ValueError("roof width and load span contradict roof area")
    locations = [float(x) for x in struct.purlin_locations_x_mm]
    if (not all(math.isfinite(x) and 0 <= x <= struct.p3_length_mm for x in locations)
            or locations != sorted(set(locations))):
        raise ValueError("purlin positions must be distinct, ordered and on P3")
    wind = provisional["wind"]
    analysis = provisional["analysis"]
    mass_kg = (_positive(analysis["snow_mass_kg"], "snow_mass_kg")
               + _positive(analysis["assumed_roof_mass_kg"], "assumed_roof_mass_kg"))
    loads = pressure_and_force(area_m2, mass_kg, wind["reference_speed_m_s"],
                               wind["exposure_factor"], wind["force_coefficient_uplift"])
    wire = provisional["wire"]
    wire_ea_n = (_positive(wire["effective_area_mm2"], "wire_area_mm2")
                 * _positive(wire["young_modulus_mpa"], "wire_young_modulus_mpa"))
    if wire["initial_tension_n"] != 0 or wire["slack_stiffness"] != 0:
        raise ValueError("initial tension and slack stiffness are unsupported")
    rise_m = (struct.ridge_height_mm - struct.eave_height_mm) / 1000
    bay_m = struct.bay_spacing_mm / 1000
    slope_span_m = math.hypot(bay_m, rise_m)
    return {
        "status": "not_implemented",
        "geometry": geometry,
        "load_precheck": loads,
        "wire_ea_n": wire_ea_n,
        "input_comparisons": {
            "derived_slope_span_m": slope_span_m,
            "specified_purlin_span_m": struct.purlin_span_mm / 1000,
            "derived_pitch_deg": math.degrees(math.atan2(rise_m, bay_m)),
            "specified_pitch_deg": struct.roof_pitch_deg,
            "specified_total_roof_load_n": spec.loads.total_roof_load_n,
            "mass_based_gravity_n": loads["gravity_force_n"],
        },
        "warnings": [
            "入力検算のみ。解析モデル・反力・接合力・端力・ペグ力・摩擦・応力比は未実装。",
            "支柱分割位置で支柱は連続とする想定。実クランプ偏心・滑り・剛性は未確認。",
            "筋交い圧縮座屈と鋼許容値の適用性は未確認。安全性を保証しない。",
            "入力寸法と派生寸法の差、荷重値の差および未確定値は別途確認が必要。",
        ],
    }


def build_provisional_model(spec, provisional: dict, base, case: str,
                            diagonal_ea_n: float | None = None) -> UnilateralFrameModel:
    """case2 モデルに連続支柱、軸筋交い、片側支持と荷重を付加する。"""
    if case not in ("A", "B"):
        raise ValueError("case must be A or B")
    inspection = inspect_inputs(spec, provisional)
    geometry = inspection["geometry"]
    nodes = list(base.nodes)
    by_id = {n.id: n for n in nodes}
    beams = []
    brace_nodes = {}
    supports = []
    trusses = []
    boundaries = []
    columns = geometry["columns"]
    leg_ids = set()
    column_top_ids = {}
    if case == "B" and diagonal_ea_n is not None:
        raise ValueError("roof diagonals are only available for case A")
    for name, column in columns.items():
        bottom = np.array(column["base_m"])
        top = np.array(column["top_m"])
        matches = [e for e in base.elements
                   if np.allclose(by_id[e.node_i_id].coordinates(), bottom, atol=1e-9, rtol=0)
                   and np.allclose(by_id[e.node_j_id].coordinates(), top, atol=1e-9, rtol=0)]
        if len(matches) != 1:
            raise ValueError(f"case2 column mismatch: {name}")
        leg = matches[0]
        column_top_ids[name] = leg.node_j_id
        leg_ids.add(leg.id)
        heights = sorted({float(point[2]) for pair in geometry["brace_endpoints_m"].values()
                          for point in pair
                          if np.allclose(point[:2], bottom[:2], atol=1e-9, rtol=0)})
        chain = [leg.node_i_id]
        for index, height_m in enumerate(heights):
            node_id = f"BRACE_NODE_{name}_{index}"
            nodes.append(Node(id=node_id, x_m=float(bottom[0]), y_m=float(bottom[1]),
                              z_m=height_m))
            brace_nodes[(name, height_m)] = node_id
            chain.append(node_id)
        chain.append(leg.node_j_id)
        for index, (ni, nj) in enumerate(zip(chain, chain[1:])):
            beams.append(leg.model_copy(update={
                "id": f"{leg.id}_segment_{index}", "node_i_id": ni, "node_j_id": nj,
                "release_start_my": leg.release_start_my if index == 0 else False,
                "release_start_mz": leg.release_start_mz if index == 0 else False,
                "release_end_my": leg.release_end_my if index == len(chain) - 2 else False,
                "release_end_mz": leg.release_end_mz if index == len(chain) - 2 else False,
            }))
        supports.append(CompressionSupport(
            node_id=leg.node_i_id,
            restrain_horizontal_when_active=provisional["support"]["restrain_horizontal_when_active"],
        ))
        anchor_id = f"ANCHOR_{name}"
        xyz = geometry["anchors_m"][name]
        nodes.append(Node(id=anchor_id, x_m=xyz[0], y_m=xyz[1], z_m=xyz[2]))
        boundaries.append(BoundaryCondition(node_id=anchor_id, ux=True, uy=True, uz=True))
        trusses.append(TrussElement(id=f"WIRE_{name}", node_i_id=leg.node_j_id,
                                    node_j_id=anchor_id, ea_n=inspection["wire_ea_n"],
                                    tension_only=True))
    beams.extend(e for e in base.elements if e.id not in leg_ids)
    from types import SimpleNamespace

    spf = provisional["spf"]
    width_mm = _positive(spf["width_mm"], "spf width_mm")
    height_mm = _positive(spf["height_mm"], "spf height_mm")
    if width_mm > height_mm:
        raise ValueError("SPF width must not exceed height for torsion approximation")
    section = _rectangular_2x4_section(SimpleNamespace(
        rectangular_width_mm=width_mm, rectangular_height_mm=height_mm))
    e_pa = _positive(spf["young_modulus_mpa"], "spf young_modulus_mpa") * 1e6
    nu = float(spf["poisson_ratio"])
    if not math.isfinite(nu) or not 0 <= nu < 0.5:
        raise ValueError("invalid SPF Poisson ratio")
    material = Material(id="provisional_spf", youngs_modulus_pa=e_pa,
                        shear_modulus_pa=e_pa / (2 * (1 + nu)))
    beams = [e.model_copy(update={"material": material, "section": section})
             if e.id.startswith("PURLIN_") else e for e in beams]
    steel = next(e for e in beams if e.id.startswith("P3"))
    brace_ea_n = steel.material.youngs_modulus_pa * steel.section.area_m2
    for name, points in geometry["brace_endpoints_m"].items():
        endpoint_ids = []
        for point in points:
            matches = [key for key in brace_nodes
                       if np.allclose(columns[key[0]]["base_m"][:2], point[:2], atol=1e-9, rtol=0)
                       and math.isclose(key[1], point[2], abs_tol=1e-9, rel_tol=0)]
            if len(matches) != 1:
                raise ValueError(f"brace endpoint mismatch: {name}")
            endpoint_ids.append(brace_nodes[matches[0]])
        trusses.append(TrussElement(id=f"P7_{name}", node_i_id=endpoint_ids[0],
                                    node_j_id=endpoint_ids[1], ea_n=brace_ea_n))
    if case == "A":
        options = [_positive(value, "roof diagonal ea_n")
                   for value in provisional["roof_diagonals"]["ea_options_n"]]
        if not options or len(set(options)) != len(options):
            raise ValueError("roof diagonal EA options must be nonempty and distinct")
        ea_n = options[0] if diagonal_ea_n is None else _positive(diagonal_ea_n, "diagonal ea_n")
        if ea_n not in options:
            raise ValueError("roof diagonal EA is not a configured option")
        for name, start, end in (
            ("FL_RR", "front_left", "rear_right"),
            ("FR_RL", "front_right", "rear_left"),
        ):
            trusses.append(TrussElement(id=f"ROOF_DIAGONAL_{name}",
                                        node_i_id=column_top_ids[start],
                                        node_j_id=column_top_ids[end], ea_n=ea_n,
                                        tension_only=False))
    distributed = _provisional_loads(spec, provisional, inspection, nodes, beams, case)
    return UnilateralFrameModel(nodes=nodes, beam_elements=beams, truss_elements=trusses,
                                boundary_conditions=boundaries, compression_supports=supports,
                                distributed_loads=distributed)


def _provisional_loads(spec, provisional, inspection, nodes, beams, case):
    # 負担面積を分割要素の実長に比例配分する。風は各要素の上向き局所法線。
    node_map = {n.id: n for n in nodes}
    span_m = _positive(spec.structure.purlin_load_span_mm / 1000, "purlin_load_span_m")
    mass_kg = _positive(provisional["analysis"]["assumed_roof_mass_kg"], "roof mass")
    if case == "A":
        mass_kg += _positive(provisional["analysis"]["snow_mass_kg"], "snow mass")
    gravity_pa = mass_kg * STANDARD_GRAVITY_M_S2 / spec.structure.roof_area_m2
    wind_pa = inspection["load_precheck"]["uplift_pressure_pa"] if case == "B" else 0.0
    distributed = []
    for idx, width_mm in enumerate(spec.purlin_tributary_widths_mm, 1):
        parts = [e for e in beams if e.id in (f"PURLIN_{idx}_A", f"PURLIN_{idx}_B")]
        if len(parts) != 2:
            raise ValueError(f"purlin {idx} is not two case2 elements")
        parts.sort(key=lambda e: e.id)
        if parts[0].node_j_id != parts[1].node_i_id:
            raise ValueError("purlin segments must form a continuous ordered chain")
        directions = [node_map[part.node_j_id].coordinates()
                      - node_map[part.node_i_id].coordinates() for part in parts]
        lengths_m = [float(np.linalg.norm(direction)) for direction in directions]
        if not all(math.isfinite(length_m) and length_m > 0 for length_m in lengths_m):
            raise ValueError("purlin segments must have finite positive lengths")
        area_per_length_m = width_mm / 1000 * span_m / sum(lengths_m)
        for part, direction in zip(parts, directions):
            q = np.array([0.0, 0.0, -gravity_pa])
            if case == "B":
                # 端点間の平均法線ではなく、各面の法線で風を作用させる。
                if abs(direction[0]) > 1e-9 or direction[1] <= 0:
                    raise ValueError("purlin segment incompatible with upward roof normal")
                normal = np.cross(np.array([1.0, 0.0, 0.0]), direction)
                normal = normal / np.linalg.norm(normal)
                q = q + wind_pa * normal
            q = q * area_per_length_m
            distributed.append(DistributedLoad(element_id=part.id, coordinate_system="global",
                                               qx_n_m=q[0], qy_n_m=q[1], qz_n_m=q[2]))
    return distributed


def independent_balance(model, reactions):
    """荷重を独立に積分し、外接箱中心まわりの釣り合いを評価する。"""
    nodes = {n.id: n for n in model.nodes}
    beams = {e.id: e for e in model.beam_elements}
    coordinates_m = np.array([node.coordinates() for node in model.nodes], dtype=float)
    if not nodes:
        raise ValueError("independent equilibrium requires at least one node")
    if coordinates_m.shape != (len(nodes), 3) or not np.isfinite(coordinates_m).all():
        raise ValueError("independent equilibrium requires finite node coordinates")
    lower_m = coordinates_m.min(axis=0)
    extent_m = coordinates_m.max(axis=0) - lower_m
    origin_m = lower_m + extent_m / 2
    length_m = float(np.linalg.norm(extent_m))
    force_n = np.zeros(3)
    moment_nm = np.zeros(3)
    # 従来の applied_moment_nm は全体座標の原点まわりとして維持する。
    applied_moment_global_nm = np.zeros(3)
    force_scale_n = 0.0
    moment_scale_nm = 0.0
    for load in model.nodal_loads:
        vector = np.asarray(load.vector(), dtype=float)
        position_m = nodes[load.node_id].coordinates()
        force_n += vector[:3]
        moment_nm += np.cross(position_m - origin_m, vector[:3]) + vector[3:]
        applied_moment_global_nm += np.cross(position_m, vector[:3]) + vector[3:]
        force_scale_n += float(np.linalg.norm(vector[:3]))
        moment_scale_nm += float(np.linalg.norm(vector[3:]))
    for load in model.distributed_loads:
        if load.coordinate_system != "global" or load.tx_nm_m != 0:
            raise ValueError("independent balance supports global force distributions only")
        beam = beams[load.element_id]
        a_m = nodes[beam.node_i_id].coordinates()
        b_m = nodes[beam.node_j_id].coordinates()
        f_n = load.vector()[:3] * np.linalg.norm(b_m - a_m)
        midpoint_m = a_m + (b_m - a_m) / 2
        force_n += f_n
        moment_nm += np.cross(midpoint_m - origin_m, f_n)
        applied_moment_global_nm += np.cross(midpoint_m, f_n)
        force_scale_n += float(np.linalg.norm(f_n))
    applied_force_n = force_n.copy()
    applied_moment_nm = moment_nm.copy()
    for node_id, vector in reactions.items():
        vector = np.asarray(vector, dtype=float)
        force_n += vector[:3]
        moment_nm += (np.cross(nodes[node_id].coordinates() - origin_m, vector[:3])
                      + vector[3:])
    force_denominator_n = max(force_scale_n, 1.0)
    moment_denominator_nm = max(force_scale_n * length_m + moment_scale_nm, 1.0)
    return {"applied_force_n": applied_force_n.tolist(),
            "applied_moment_nm": applied_moment_global_nm.tolist(),
            "applied_moment_about_center_nm": applied_moment_nm.tolist(),
            "balance_origin_m": origin_m.tolist(), "characteristic_length_m": length_m,
            "force_residual_n": force_n.tolist(), "moment_residual_nm": moment_nm.tolist(),
            "force_denominator_n": force_denominator_n,
            "moment_denominator_nm": moment_denominator_nm,
            "force_residual_ratio": float(np.linalg.norm(force_n) / force_denominator_n),
            "moment_residual_ratio": float(np.linalg.norm(moment_nm) / moment_denominator_nm)}


def analyze_case(model, max_iterations, wire_area_mm2):
    result = solve_unilateral(model, max_iterations=max_iterations)
    balance = independent_balance(model, result.reactions)
    if not (balance["force_residual_ratio"] < 1e-10
            and balance["moment_residual_ratio"] < 1e-10):
        raise ValueError(
            "independent equilibrium check failed: "
            f"force ratio={balance['force_residual_ratio']}, "
            f"moment ratio={balance['moment_residual_ratio']}"
        )
    steel = next(e for e in model.beam_elements if e.id.startswith("P3"))
    p7 = {k: v for k, v in result.truss_axial_forces_n.items() if k.startswith("P7_")}
    nodes = {n.id: n for n in model.nodes}
    wires = {}
    for wire in model.truss_elements:
        if not wire.tension_only:
            continue
        direction = nodes[wire.node_j_id].coordinates() - nodes[wire.node_i_id].coordinates()
        direction /= np.linalg.norm(direction)
        force = result.truss_axial_forces_n[wire.id] * direction
        wires[wire.id] = {"tension_n": result.truss_axial_forces_n[wire.id],
                          "active": result.truss_active[wire.id],
                          "horizontal_demand_n": float(np.linalg.norm(force[:2])),
                          "vertical_demand_n": abs(float(force[2])),
                          "force_on_frame_n": force.tolist()}
    friction = {}
    for support in model.compression_supports:
        node_id = support.node_id
        reaction = result.reactions[node_id]
        coefficient = result.required_friction_coefficients.get(node_id)
        friction[node_id] = {
            "active": result.support_active[node_id],
            "reaction_n": list(reaction[:3]),
            "horizontal_demand_n": math.hypot(*reaction[:2]),
            "vertical_reaction_n": reaction[2],
            "required_coefficient": coefficient if coefficient is None or math.isfinite(coefficient)
            else None,
            "coefficient_note": "非有限値または未定義" if coefficient is not None
            and not math.isfinite(coefficient) else None,
        }
    return {"solver": result.model_dump(exclude={"required_friction_coefficients"}),
            "independent_balance": balance,
            "p7_axial_stress_pa": {k: v / steel.section.area_m2 for k, v in p7.items()},
            "wire_axial_stress_pa": {
                k: v["tension_n"] / (_positive(wire_area_mm2, "wire area") * 1e-6)
                for k, v in wires.items()
            },
            "C02_p7_signed_axial_force_n": p7,
            "wire_anchor_demands": wires, "foot_demands": friction}


def trace_active_set(model, max_iterations):
    """独立した診断再実行。実ソルバーの収束結果の代わりにはしない。"""
    trace = {"iterations": [], "status": "started"}
    try:
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        model = UnilateralFrameModel.model_validate(model.model_dump())
        assembled = unilateral._assemble(model)
        index = assembled[0]
        truss_active = (True,) * len(model.truss_elements)
        support_active = (True,) * len(model.compression_supports)
        seen = set()
        for iteration in range(1, max_iterations + 1):
            state = (truss_active, support_active)
            item = {
                "iteration": iteration,
                "truss_active": dict(zip((e.id for e in model.truss_elements), truss_active)),
                "support_active": dict(zip((s.node_id for s in model.compression_supports),
                                           support_active)),
            }
            trace["iterations"].append(item)
            if state in seen:
                trace["status"] = "cycle"
                return trace
            seen.add(state)
            displacement, reaction, residual, extension_m, trial_force_n = unilateral._solve_state(
                model, assembled, truss_active, support_active)
            next_state = unilateral._next_state(model, index, displacement, reaction, extension_m,
                                                 trial_force_n, truss_active, support_active)
            item["residual"] = residual
            item["trial_truss_force_n"] = dict(zip((e.id for e in model.truss_elements),
                                                    trial_force_n))
            item["truss_extension_m"] = dict(zip((e.id for e in model.truss_elements),
                                                 extension_m))
            item["support_vertical_reaction_n"] = {
                s.node_id: float(reaction[6 * index[s.node_id] + 2])
                for s in model.compression_supports}
            item["support_vertical_displacement_m"] = {
                s.node_id: float(displacement[6 * index[s.node_id] + 2])
                for s in model.compression_supports}
            item["next_truss_active"] = dict(zip((e.id for e in model.truss_elements), next_state[0]))
            item["next_support_active"] = dict(zip((s.node_id for s in model.compression_supports),
                                                   next_state[1]))
            if next_state == state:
                trace["status"] = "stable_state_unverified"
                return trace
            truss_active, support_active = next_state
        trace["status"] = "maximum_iterations"
    except Exception as exc:
        trace.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    return trace


def case_a_details(model, result, provisional):
    """応力比は仮の参照値との比較であり、設計照査ではない。"""
    solver = result["solver"]
    steel_pa = _positive(provisional["provisional_allowables"]["steel_normal_stress_mpa"],
                         "steel allowable") * 1e6
    spf_pa = _positive(provisional["spf"]["allowable_bending_short_term_mpa"],
                       "SPF allowable") * 1e6
    reference_n = _positive(provisional["provisional_allowables"]["c02_reference_force_n"],
                            "C02 reference")
    stresses = {}
    for beam in model.beam_elements:
        allowable_pa = spf_pa if beam.id.startswith("PURLIN_") else steel_pa
        stress_pa = solver["element_max_stress_pa"][beam.id]
        stresses[beam.id] = {"max_normal_stress_pa": stress_pa,
                             "provisional_reference_pa": allowable_pa,
                             "ratio": stress_pa / allowable_pa}
    steel_area_m2 = next(e.section.area_m2 for e in model.beam_elements
                         if e.id.startswith("P3"))
    p7 = {}
    diagonals = {}
    for truss in model.truss_elements:
        force_n = solver["truss_axial_forces_n"][truss.id]
        if truss.id.startswith("P7_"):
            stress_pa = force_n / steel_area_m2
            p7[truss.id] = {
                "axial_force_n": force_n, "axial_stress_pa": stress_pa,
                "provisional_reference_pa": steel_pa, "ratio": abs(stress_pa) / steel_pa,
                "ends": [{"node_id": node_id, "axial_demand_n": abs(force_n),
                          "reference_n": reference_n, "ratio": abs(force_n) / reference_n}
                         for node_id in (truss.node_i_id, truss.node_j_id)],
            }
        elif truss.id.startswith("ROOF_DIAGONAL_"):
            diagonals[truss.id] = {"axial_force_n": force_n, "ea_n": truss.ea_n,
                                   "stress_pa": None,
                                   "note": "等価EAのみで断面積未定のため応力は算出不能。"}
    return {"beam_normal_stresses": stresses, "p7": p7, "roof_diagonals": diagonals,
            "c02_note": "P7軸力需要と参考値の比較。せん断、クランプの作用方向・製品耐力への適用性は未検証。",
            "stress_note": "仮許容比であり安全判定ではない。せん断・ねじり・座屈・接合は未評価。"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--case", choices=("A", "B", "all"), default="all")
    parser.add_argument("--diagonal-ea-n", type=float, default=None,
                        help="Case A の設定済み EA を1つ選択。省略時は全設定値。")
    args = parser.parse_args()
    if args.case == "B" and args.diagonal_ea_n is not None:
        parser.error("--diagonal-ea-n requires Case A")
    output_md = args.output_md or args.output_json.with_suffix(".md")
    if (output_md.resolve() == args.output_json.resolve()
            or (output_md.exists() and args.output_json.exists()
                and output_md.samefile(args.output_json))):
        raise ValueError("JSON and Markdown output paths must differ")
    with (ROOT / "params" / "phase1_provisional.yaml").open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    spec = load_project_spec()
    report = inspect_inputs(spec, data)
    report["warnings"] = [
        "入力寸法と派生寸法の差、荷重値の差および未確定値は別途確認が必要。",
        "支柱は分割点で連続。実クランプの偏心・滑り・剛性は未確認。",
        "P7 圧縮座屈、地盤、鋼および木材の許容値の適用性は未確認。",
        "試算は安全判定ではない。収束しても安全性を保証しない。",
    ]
    report["notice"] = "暫定試算であり安全判定ではない。解析・入力・実物の検証が必要。"
    report["assumptions"] = [
        data["analysis"]["area_assumption"],
        "面積と荷重スパンの投影/実長の定義は未確定。出部分は要素実長に比例配分。",
        "風荷重は各垂木分割要素の上向き法線に作用。折れ形状では合力が面圧×全体面積と一致するとは限らない。",
        "風荷重を適用する各要素はX方向成分なし、前から後へYが増加するものに限る。",
        "P7 は鋼管と同じ EA と断面積の両端ピン軸棒。圧縮座屈は評価しない。",
        "case2 の垂木・支柱上端の接合仮定を継承。脚は接地時のみ水平固定、回転自由。",
        "ワイヤーは張力専用、初期張力なし。アンカー固定、地盤・ペグ耐力未評価。",
        "C02 は各P7の符号付き軸力であり、クランプの完全な性能保証ではない。",
        "梁応力はソルバーの最大法線応力であり、せん断・接合・座屈等の安全判定ではない。",
    ]
    report["assumptions"].extend([
        data["roof_diagonals"]["assumption"],
        "屋根面対角は等価EAのみの引張・圧縮軸棒。非実測で実機安全判定不可。",
    ])
    report["cases"] = {}
    if args.case in ("A", "all"):
        options = (data["roof_diagonals"]["ea_options_n"] if args.diagonal_ea_n is None
                   else [args.diagonal_ea_n])
        case_a = {"status": "analysis_failed", "trials": []}
        report["cases"]["A"] = case_a
        for ea_n in options:
            entry = {"diagonal_ea_n": ea_n, "status": "building"}
            case_a["trials"].append(entry)
            try:
                model = build_provisional_model(spec, data, build_phase1_frame_model("case2"),
                                                "A", diagonal_ea_n=ea_n)
                entry["model"] = model.model_dump()
                entry["diagnostic_active_set_trace"] = trace_active_set(
                    model, data["analysis"]["max_active_set_iterations"])
                entry["result"] = analyze_case(model, data["analysis"]["max_active_set_iterations"],
                                               data["wire"]["effective_area_mm2"])
                entry["details"] = case_a_details(model, entry["result"], data)
                entry["status"] = "solved_unverified"
            except Exception as exc:
                entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        if case_a["trials"] and all(t["status"] == "solved_unverified" for t in case_a["trials"]):
            case_a["status"] = "solved_unverified"
    if args.case in ("B", "all"):
        entry = {}
        report["cases"]["B"] = entry
        try:
            model = build_provisional_model(spec, data, build_phase1_frame_model("case2"), "B")
            entry.update(model=model.model_dump(), status="model_built")
            entry["result"] = analyze_case(model, data["analysis"]["max_active_set_iterations"],
                                           data["wire"]["effective_area_mm2"])
            entry["status"] = "solved_unverified"
        except Exception as exc:
            entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    successful = all(v["status"] == "solved_unverified" for v in report["cases"].values())
    report["status"] = "solved_unverified" if successful else "analysis_failed"
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.output_json.write_text(payload + "\n", encoding="utf-8")
    output_md.write_text("# 暫定試算（安全判定ではない）\n\n"
                         + report["notice"] + "\n\n```json\n" + payload + "\n```\n",
                         encoding="utf-8")
    print("暫定試算を出力しました。安全判定ではありません。" if successful
          else "解析失敗を含みます。出力の error を確認してください。")
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
