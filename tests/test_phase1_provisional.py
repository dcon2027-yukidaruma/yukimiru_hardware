"""暫定入力の独立した幾何・荷重検算。構造解析の検証ではない。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import phase1.provisional as provisional_module
from cae.models import DistributedLoad, NodalLoad, Node
from params.schema import load_project_spec
from phase1.builder import build_phase1_frame_model
from phase1.provisional import (
    build_provisional_model,
    independent_balance,
    pressure_and_force,
    provisional_geometry,
)

BRACING = {
    "side_front_height_m": 0.15,
    "side_rear_height_m": 0.85,
    "rear_left_height_m": 0.20,
    "rear_right_height_m": 0.85,
}


def test_pressure_and_force_from_definition() -> None:
    result = pressure_and_force(2.0, 100.0, 10.0, 1.0, -1.2)
    assert result["gravity_force_n"] == pytest.approx(100 * 9.80665)
    assert result["gravity_pressure_pa"] == pytest.approx(100 * 9.80665 / 2)
    assert result["velocity_pressure_pa"] == pytest.approx(60.0)
    assert result["uplift_pressure_pa"] == pytest.approx(72.0)
    assert result["uplift_force_n"] == pytest.approx(144.0)


def test_braces_and_anchors_follow_columns() -> None:
    struct = load_project_spec().structure
    geometry = provisional_geometry(struct, BRACING)
    braces = geometry["brace_endpoints_m"]
    columns = geometry["columns"]
    assert len(braces) == 3
    for name, column in columns.items():
        base = column["base_m"]
        top = column["top_m"]
        anchor = geometry["anchors_m"][name]
        assert anchor[2] == 0
        assert abs(anchor[0] - top[0]) == pytest.approx(top[2] / math.sqrt(2))
        assert abs(anchor[1] - top[1]) == pytest.approx(top[2] / math.sqrt(2))
        assert base[:2] == top[:2]
    for side in ("left", "right"):
        assert braces[f"side_{side}"][0][:2] == columns[f"front_{side}"]["base_m"][:2]
        assert braces[f"side_{side}"][1][:2] == columns[f"rear_{side}"]["base_m"][:2]
    assert braces["rear"][0][:2] == columns["rear_left"]["base_m"][:2]
    assert braces["rear"][1][:2] == columns["rear_right"]["base_m"][:2]


def test_invalid_brace_height_is_rejected() -> None:
    struct = load_project_spec().structure
    bracing = dict(BRACING, side_front_height_m=struct.eave_height_mm / 1000)
    with pytest.raises(ValueError, match="brace connection"):
        provisional_geometry(struct, bracing)


@pytest.mark.parametrize("area_m2", [0.0, -1.0, math.nan, math.inf])
def test_invalid_area_is_rejected(area_m2: float) -> None:
    with pytest.raises(ValueError):
        pressure_and_force(area_m2, 100, 10, 1, -1.2)


def test_independent_concentrated_and_distributed_resultants() -> None:
    model = SimpleNamespace(
        nodes=[Node(id="a", x_m=1, y_m=0, z_m=0),
               Node(id="b", x_m=1, y_m=2, z_m=0)],
        beam_elements=[SimpleNamespace(id="beam", node_i_id="a", node_j_id="b")],
        nodal_loads=[NodalLoad(node_id="b", fx_n=3, mz_nm=4)],
        distributed_loads=[DistributedLoad(element_id="beam", qz_n_m=-5)],
    )
    balance = independent_balance(model, {})
    assert balance["applied_force_n"] == pytest.approx([3, 0, -10])
    assert balance["applied_moment_nm"] == pytest.approx([-10, 10, -2])


def _balance_model(nodes, nodal_loads=(), distributed_loads=()):
    beam = SimpleNamespace(id="P3_test", node_i_id=nodes[0].id, node_j_id=nodes[-1].id,
                           section=SimpleNamespace(area_m2=1.0))
    return SimpleNamespace(nodes=nodes, beam_elements=[beam], truss_elements=[],
                           compression_supports=[], nodal_loads=nodal_loads,
                           distributed_loads=distributed_loads)


def _stub_analysis(monkeypatch, reactions):
    result = SimpleNamespace(truss_axial_forces_n={}, truss_active={}, reactions=reactions,
                             support_active={}, required_friction_coefficients={},
                             model_dump=lambda **kwargs: {})
    monkeypatch.setattr(provisional_module, "solve_unilateral",
                        lambda model, max_iterations: result)


def test_balance_scales_each_load_and_integrates_at_center():
    nodes = [Node(id="a", x_m=10, y_m=20, z_m=30),
             Node(id="b", x_m=12, y_m=20, z_m=30)]
    loads = [NodalLoad(node_id="a", fy_n=3, mz_nm=4),
             NodalLoad(node_id="b", fy_n=-3, mz_nm=-1)]
    distributed = [DistributedLoad(element_id="P3_test", qz_n_m=-5)]
    model = _balance_model(nodes, loads, distributed)
    balance = independent_balance(model, {"a": [0, 0, 10, 0, 10, 3]})
    assert balance["balance_origin_m"] == pytest.approx([11, 20, 30])
    assert balance["characteristic_length_m"] == pytest.approx(2)
    assert balance["applied_force_n"] == pytest.approx([0, 0, -10])
    assert balance["applied_moment_about_center_nm"] == pytest.approx([0, 0, -3])
    assert balance["force_residual_n"] == pytest.approx([0, 0, 0])
    assert balance["moment_residual_nm"] == pytest.approx([0, 20, 0])
    assert balance["force_denominator_n"] == pytest.approx(16)
    assert balance["moment_denominator_nm"] == pytest.approx(37)
    assert balance["moment_residual_ratio"] == pytest.approx(20 / 37)


@pytest.mark.parametrize("offset_m", [0.0, 1e9])
def test_centered_moment_is_translation_invariant(offset_m):
    nodes = [Node(id="a", x_m=offset_m, y_m=offset_m, z_m=0),
             Node(id="b", x_m=offset_m + 2, y_m=offset_m, z_m=0)]
    model = _balance_model(nodes, [NodalLoad(node_id="b", fy_n=-1000)])
    balance = independent_balance(model, {"a": [0, 1000, 0, 0, 0, 0]})
    assert balance["force_residual_ratio"] == 0
    assert balance["moment_residual_nm"] == pytest.approx([0, 0, -2000])
    assert balance["moment_residual_ratio"] == pytest.approx(1)


def test_zero_load_and_pure_moment_scales(monkeypatch):
    node = Node(id="a", x_m=4, y_m=5, z_m=6)
    model = _balance_model([node])
    _stub_analysis(monkeypatch, {})
    balance = provisional_module.analyze_case(model, 1, 1)["independent_balance"]
    assert balance["force_denominator_n"] == 1
    assert balance["moment_denominator_nm"] == 1
    assert balance["force_residual_ratio"] == 0
    assert balance["moment_residual_ratio"] == 0
    model.nodal_loads = [NodalLoad(node_id="a", mz_nm=2000)]
    _stub_analysis(monkeypatch, {"a": [0, 0, 0, 0, 0, -2000]})
    balance = provisional_module.analyze_case(model, 1, 1)["independent_balance"]
    assert balance["moment_denominator_nm"] == 2000
    assert balance["moment_residual_ratio"] == 0
    _stub_analysis(monkeypatch, {})
    with pytest.raises(ValueError, match="equilibrium"):
        provisional_module.analyze_case(model, 1, 1)


def test_missing_reaction_and_moment_cannot_succeed(monkeypatch):
    nodes = [Node(id="a", x_m=0, y_m=0, z_m=0),
             Node(id="b", x_m=2, y_m=0, z_m=0)]
    model = _balance_model(nodes, [NodalLoad(node_id="b", fy_n=-1000)])
    _stub_analysis(monkeypatch, {})
    with pytest.raises(ValueError, match="equilibrium"):
        provisional_module.analyze_case(model, 1, 1)
    _stub_analysis(monkeypatch, {"a": [0, 1000, 0, 0, 0, 0]})
    with pytest.raises(ValueError, match="equilibrium"):
        provisional_module.analyze_case(model, 1, 1)
    _stub_analysis(monkeypatch, {"a": [0, 1000, 0, 0, 0, 2000]})
    balance = provisional_module.analyze_case(model, 1, 1)["independent_balance"]
    assert balance["force_residual_ratio"] == 0
    assert balance["moment_residual_ratio"] == 0


def test_uniform_load_cantilever_analytical_reactions(monkeypatch):
    nodes = [Node(id="a", x_m=100, y_m=200, z_m=300),
             Node(id="b", x_m=102, y_m=200, z_m=300)]
    model = _balance_model(nodes, distributed_loads=[
        DistributedLoad(element_id="P3_test", qz_n_m=-1000),
    ])
    # wL = 2000 N, wL²/2 = 2000 N·m at the fixed end.
    _stub_analysis(monkeypatch, {"a": [0, 0, 2000, 0, -2000, 0]})
    balance = provisional_module.analyze_case(model, 1, 1)["independent_balance"]
    assert balance["applied_force_n"] == pytest.approx([0, 0, -2000])
    assert balance["force_residual_ratio"] == 0
    assert balance["moment_residual_ratio"] == 0
    assert balance["force_denominator_n"] == 2000
    assert balance["moment_denominator_nm"] == 4000


def test_strict_equilibrium_threshold_and_nonfinite_reactions(monkeypatch):
    node = Node(id="a", x_m=0, y_m=0, z_m=0)
    model = _balance_model([node])
    for reaction_n in (1e-10, float("nan"), float("inf")):
        _stub_analysis(monkeypatch, {"a": [reaction_n, 0, 0, 0, 0, 0]})
        with pytest.raises(ValueError, match="equilibrium"):
            provisional_module.analyze_case(model, 1, 1)
    _stub_analysis(monkeypatch, {"a": [0.5e-10, 0, 0, 0, 0, 0]})
    provisional_module.analyze_case(model, 1, 1)


@pytest.mark.parametrize("case", ["A", "B"])
def test_load_integral_and_wind_normal(case: str) -> None:
    spec = load_project_spec()
    path = Path(__file__).resolve().parent.parent / "params" / "phase1_provisional.yaml"
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    model = build_provisional_model(spec, data, build_phase1_frame_model("case2"), case)
    balance = independent_balance(model, {})
    rise_m = (spec.structure.ridge_height_mm - spec.structure.eave_height_mm) / 1000
    bay_m = spec.structure.bay_spacing_mm / 1000
    length_m = math.hypot(bay_m, rise_m)
    mass_kg = data["analysis"]["assumed_roof_mass_kg"]
    if case == "A":
        mass_kg += data["analysis"]["snow_mass_kg"]
    wind_force_n = 0.0 if case == "A" else (
        0.6 * data["wind"]["exposure_factor"] * data["wind"]["reference_speed_m_s"]**2
        * -data["wind"]["force_coefficient_uplift"] * spec.structure.roof_area_m2)
    expected = [0, -wind_force_n * rise_m / length_m,
                wind_force_n * bay_m / length_m - mass_kg * 9.80665]
    assert balance["applied_force_n"] == pytest.approx(expected)
    widths = spec.purlin_tributary_widths_mm
    x_center_m = sum(x * w for x, w in zip(spec.structure.purlin_locations_x_mm, widths)) / (
        sum(widths) * 1000)
    y_center_m = bay_m / 2
    z_center_m = (spec.structure.eave_height_mm + spec.structure.ridge_height_mm) / 2000
    expected_moment = np.cross([x_center_m, y_center_m, z_center_m], expected)
    assert balance["applied_moment_nm"] == pytest.approx(expected_moment)
    nodes_by_id = {n.id: n for n in model.nodes}
    beams_by_id = {e.id: e for e in model.beam_elements}
    for idx, width_mm in enumerate(widths, 1):
        total = np.zeros(3)
        for load in model.distributed_loads:
            if load.element_id in (f"PURLIN_{idx}_A", f"PURLIN_{idx}_B"):
                beam = beams_by_id[load.element_id]
                a = nodes_by_id[beam.node_i_id].coordinates()
                b = nodes_by_id[beam.node_j_id].coordinates()
                total += load.vector()[:3] * np.linalg.norm(b - a)
        assert total == pytest.approx(np.array(expected) * width_mm / sum(widths))
    assert len(model.truss_elements) == (9 if case == "A" else 7)
    assert sum(t.tension_only for t in model.truss_elements) == 4
    assert len(model.compression_supports) == 4
    nodes = {n.id: n for n in model.nodes}
    for brace in (t for t in model.truss_elements if t.id.startswith("P7_")):
        for node_id in (brace.node_i_id, brace.node_j_id):
            attached = [b for b in model.beam_elements
                        if node_id in (b.node_i_id, b.node_j_id)]
            assert len(attached) == 2
            for beam in attached:
                if beam.node_i_id == node_id:
                    assert not beam.release_start_my and not beam.release_start_mz
                else:
                    assert not beam.release_end_my and not beam.release_end_mz
            assert nodes[node_id].z_m > 0
    # ワイヤー法線と荷重計算の合計は方向成分も含めて確認する。
    assert np.isfinite(balance["applied_force_n"]).all()


def _provisional_data():
    path = Path(__file__).resolve().parent.parent / "params" / "phase1_provisional.yaml"
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@pytest.mark.parametrize("ea_n", [1e6, 1e7])
def test_roof_diagonal_geometry_and_case_b_unchanged(ea_n):
    spec = load_project_spec()
    data = _provisional_data()
    base = build_phase1_frame_model("case2")
    a = build_provisional_model(spec, data, base, "A", diagonal_ea_n=ea_n)
    b = build_provisional_model(spec, data, base, "B")
    assert data["wire"]["initial_tension_n"] == 0
    balance = independent_balance(a, {})
    gravity_n = (data["analysis"]["snow_mass_kg"]
                 + data["analysis"]["assumed_roof_mass_kg"]) * 9.80665
    assert balance["applied_force_n"] == pytest.approx([0, 0, -gravity_n])
    assert [n.model_dump() for n in a.nodes] == [n.model_dump() for n in b.nodes]
    assert [e.model_dump() for e in a.beam_elements] == [e.model_dump() for e in b.beam_elements]
    assert [e.model_dump() for e in a.truss_elements if not e.id.startswith("ROOF_DIAGONAL_")] == [
        e.model_dump() for e in b.truss_elements]
    assert [s.model_dump() for s in a.compression_supports] == [
        s.model_dump() for s in b.compression_supports]
    assert [s.model_dump() for s in a.boundary_conditions] == [
        s.model_dump() for s in b.boundary_conditions]
    nodes = {n.id: n for n in a.nodes}
    xs = spec.structure.p3_support_locations_x_mm
    front_z = spec.structure.eave_height_mm / 1000
    rear_z = spec.structure.ridge_height_mm / 1000
    bay = spec.structure.bay_spacing_mm / 1000
    expected = [([xs[0] / 1000, 0, front_z], [xs[1] / 1000, bay, rear_z]),
                ([xs[1] / 1000, 0, front_z], [xs[0] / 1000, bay, rear_z])]
    diagonals = [t for t in a.truss_elements if t.id.startswith("ROOF_DIAGONAL_")]
    assert len(diagonals) == 2
    for truss, (start, end) in zip(diagonals, expected):
        assert truss.ea_n == ea_n and not truss.tension_only
        assert nodes[truss.node_i_id].coordinates() == pytest.approx(start)
        assert nodes[truss.node_j_id].coordinates() == pytest.approx(end)
        for node_id in (truss.node_i_id, truss.node_j_id):
            assert any(e.id.startswith("P3") and node_id in (e.node_i_id, e.node_j_id)
                       for e in a.beam_elements)
            assert any(e.id.startswith("LEG_") and node_id in (e.node_i_id, e.node_j_id)
                       for e in a.beam_elements)
    with pytest.raises(ValueError):
        build_provisional_model(spec, data, base, "B", diagonal_ea_n=ea_n)


def test_case_b_model_does_not_depend_on_diagonal_settings():
    spec = load_project_spec()
    data = _provisional_data()
    base = build_phase1_frame_model("case2")
    original = build_provisional_model(spec, data, base, "B").model_dump()
    data.pop("roof_diagonals")
    assert build_provisional_model(spec, data, base, "B").model_dump() == original


def test_case_a_output_uses_configured_references():
    spec = load_project_spec()
    data = _provisional_data()
    model = build_provisional_model(spec, data, build_phase1_frame_model("case2"), "A")
    forces = {t.id: -1000.0 for t in model.truss_elements}
    solver = {"truss_axial_forces_n": forces,
              "element_max_stress_pa": {e.id: 6e6 for e in model.beam_elements}}
    details = provisional_module.case_a_details(model, {"solver": solver}, data)
    purlin = next(e for e in model.beam_elements if e.id.startswith("PURLIN_"))
    assert details["beam_normal_stresses"][purlin.id]["ratio"] == pytest.approx(
        6e6 / (data["spf"]["allowable_bending_short_term_mpa"] * 1e6))
    p7 = next(t for t in model.truss_elements if t.id.startswith("P7_"))
    assert details["p7"][p7.id]["ends"][0]["ratio"] == pytest.approx(
        1000 / data["provisional_allowables"]["c02_reference_force_n"])
    assert len(details["p7"][p7.id]["ends"]) == 2
    assert len(details["roof_diagonals"]) == 2
    assert all(x["stress_pa"] is None for x in details["roof_diagonals"].values())


def _bent_purlin_fixture(middle, rear):
    nodes = [Node(id="front", x_m=0, y_m=0, z_m=0),
             Node(id="middle", x_m=middle[0], y_m=middle[1], z_m=middle[2]),
             Node(id="rear", x_m=rear[0], y_m=rear[1], z_m=rear[2])]
    beams = [SimpleNamespace(id="PURLIN_1_A", node_i_id="front", node_j_id="middle"),
             SimpleNamespace(id="PURLIN_1_B", node_i_id="middle", node_j_id="rear")]
    spec = SimpleNamespace(structure=SimpleNamespace(purlin_load_span_mm=1000,
                                                       roof_area_m2=1),
                           purlin_tributary_widths_mm=[1000])
    data = {"analysis": {"assumed_roof_mass_kg": 1, "snow_mass_kg": 1}}
    return spec, data, nodes, beams


def test_bent_purlin_gravity_uses_total_segment_length():
    spec, data, nodes, beams = _bent_purlin_fixture((0, 1, 0), (0, 1, 1))
    loads = provisional_module._provisional_loads(spec, data, {}, nodes, beams, "A")
    # Each segment is 1 m: each carries half of the 2 kg gravity load.
    for load in loads:
        assert load.vector()[:3] == pytest.approx([0, 0, -9.80665], rel=1e-11, abs=1e-11)
    model = SimpleNamespace(nodes=nodes, beam_elements=beams, nodal_loads=[],
                            distributed_loads=loads)
    balance = independent_balance(model, {})
    assert balance["applied_force_n"] == pytest.approx([0, 0, -19.6133], rel=1e-11, abs=1e-11)
    assert balance["applied_moment_nm"] == pytest.approx(
        [-14.709975, 0, 0], rel=1e-11, abs=1e-11)


def test_bent_purlin_wind_uses_each_segment_normal_and_actual_length():
    # Segments of 1 m and sqrt(5) m have different upward normals.
    spec, data, nodes, beams = _bent_purlin_fixture((0, 1, 0), (0, 2, 2))
    loads = provisional_module._provisional_loads(
        spec, data, {"load_precheck": {"uplift_pressure_pa": 10}}, nodes, beams, "B")
    total_length_m = 1 + math.sqrt(5)
    expected_a = [0, 0, (10 - 9.80665) / total_length_m]
    expected_b = [0, -20 / math.sqrt(5) / total_length_m,
                  (10 / math.sqrt(5) - 9.80665) / total_length_m]
    assert loads[0].vector()[:3] == pytest.approx(expected_a, rel=1e-11, abs=1e-11)
    assert loads[1].vector()[:3] == pytest.approx(expected_b, rel=1e-11, abs=1e-11)
    model = SimpleNamespace(nodes=nodes, beam_elements=beams, nodal_loads=[],
                            distributed_loads=loads)
    balance = independent_balance(model, {})
    assert balance["applied_force_n"] == pytest.approx(
        [0, -20 / total_length_m, 20 / total_length_m - 9.80665], rel=1e-11, abs=1e-11)
    # Segment centroids (0, .5, 0) and (0, 1.5, 1); integrate analytically.
    moment_x_nm = (0.5 * (10 - 9.80665)
                   + 1.5 * (10 - 9.80665 * math.sqrt(5)) + 20) / total_length_m
    assert balance["applied_moment_nm"] == pytest.approx(
        [moment_x_nm, 0, 0], rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("middle,rear", [((0, 1, 0), (0, 1, 1)),
                                          ((0, 1, 0), (0, 0.5, 1)),
                                          ((0.1, 1, 0), (0, 2, 1))])
def test_wind_rejects_ambiguous_segment_normal(middle, rear):
    spec, data, nodes, beams = _bent_purlin_fixture(middle, rear)
    with pytest.raises(ValueError, match="roof normal"):
        provisional_module._provisional_loads(
            spec, data, {"load_precheck": {"uplift_pressure_pa": 10}}, nodes, beams, "B")


def test_purlin_segments_must_be_connected_and_nonzero():
    spec, data, nodes, beams = _bent_purlin_fixture((0, 1, 0), (0, 2, 0))
    beams[1].node_i_id = "front"
    with pytest.raises(ValueError, match="continuous"):
        provisional_module._provisional_loads(spec, data, {}, nodes, beams, "A")
    beams[1].node_i_id = "middle"
    beams[1].node_j_id = "middle"
    with pytest.raises(ValueError, match="positive lengths"):
        provisional_module._provisional_loads(spec, data, {}, nodes, beams, "A")


@pytest.mark.parametrize("alias", ["default", "explicit", "hardlink"])
def test_cli_rejects_same_outputs_before_touching_existing_file(monkeypatch, tmp_path, alias):
    output = tmp_path / "report.md"
    output.write_text("existing report", encoding="utf-8")
    args = ["provisional", "--case", "B", "--output-json", str(output)]
    if alias == "explicit":
        args += ["--output-md", str(tmp_path / "." / "report.md")]
    elif alias == "hardlink":
        other = tmp_path / "other.md"
        other.hardlink_to(output)
        args += ["--output-md", str(other)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="output paths must differ"):
        provisional_module.main()
    assert output.read_text(encoding="utf-8") == "existing report"


def test_case_a_cli_preserves_failure_trace_and_runs_both_options(monkeypatch, tmp_path):
    json_path = tmp_path / "report.json"
    md_path = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["provisional", "--case", "A", "--output-json",
                                    str(json_path), "--output-md", str(md_path)])
    monkeypatch.setattr(provisional_module, "trace_active_set",
                        lambda model, limit: {"status": "failed", "iterations": [
                            {"iteration": 1, "truss_active": {"WIRE": True}}],
                                              "error_type": "SingularStiffnessError"})

    def fail(model, max_iterations, wire_area_mm2):
        raise RuntimeError("mechanism test")

    monkeypatch.setattr(provisional_module, "analyze_case", fail)
    assert provisional_module.main() == 1
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(report["cases"]) == {"A"}
    trials = report["cases"]["A"]["trials"]
    assert [t["diagonal_ea_n"] for t in trials] == [1e6, 1e7]
    assert all(t["status"] == "failed" and t["error"] == "mechanism test" for t in trials)
    assert all(t["diagnostic_active_set_trace"]["iterations"][0]["truss_active"]["WIRE"]
               for t in trials)
    assert "mechanism test" in md_path.read_text(encoding="utf-8")
