"""Tests for input-only schematic geometry and rendering."""
from __future__ import annotations

import math
import re
import struct
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import phase1.drawing as drawing
import phase1.provisional as provisional
from params.schema import load_project_spec

ROOT = Path(__file__).resolve().parent.parent


def fixture_geometry():
    spec = load_project_spec()
    with (ROOT / "params" / "phase1_provisional.yaml").open(encoding="utf-8") as stream:
        bracing = yaml.safe_load(stream)["bracing"]
    return spec, provisional.provisional_geometry(spec.structure, bracing)


def test_dimensions_counts_and_overhang_direction():
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    counts = Counter(line.kind for line in geometry.lines)
    assert counts == {"P1": 2, "P2": 2, "P3": 2, "P7": 3, "W02": 4,
                      "W02_extension": 8, "wire": 4, "virtual": 2}
    assert len(geometry.anchors) == 4
    assert len(geometry.brace_joints) == 6
    for line in geometry.lines:
        if line.kind == "P1":
            assert line.length_m == pytest.approx(0.52)
        elif line.kind == "P2":
            assert line.length_m == pytest.approx(1.02)
        elif line.kind == "P3":
            assert line.length_m == pytest.approx(1.2)
        elif line.kind == "W02":
            assert line.length_m == pytest.approx(math.hypot(0.8, 0.5))
        elif line.kind == "P7":
            points = assumed["brace_endpoints_m"][line.id.removeprefix("P7_")]
            assert line.start_m == pytest.approx(points[0])
            assert line.end_m == pytest.approx(points[1])
            assert line.length_m == pytest.approx(math.dist(*points))
    assert geometry.cut_length_m == pytest.approx(1.06)
    assert geometry.specified_span_m == pytest.approx(0.9434)
    for line in (x for x in geometry.lines if x.kind == "W02_extension"):
        assert line.start_m[1] < line.end_m[1]
        expected_m = 0.058 if line.id.endswith("eave") else 0.059
        assert line.length_m == pytest.approx(expected_m)
        if line.id.endswith("eave"):
            assert line.start_m[1] < 0
        else:
            assert line.end_m[1] > 0.8
    notes = drawing._notes(geometry)
    assert "1060.0 mm" in notes and "943.4 mm" in notes
    assert "NOT cut lengths" in notes and "NOT physical members" in notes
    assert "B03 dotted WIRE" in notes and "B01/B04" in notes
    assert "C01? / TC01?" in notes and "not plotted" not in notes


def test_rejects_critic_inconsistent_geometry():
    structure = SimpleNamespace(p3_support_locations_x_mm=[500, 2500], p3_length_mm=3000,
                                purlin_eave_overhang_mm=100, purlin_ridge_overhang_mm=100,
                                purlin_locations_x_mm=[1000], purlin_load_span_mm=2200,
                                purlin_span_mm=2000)
    assumed = {"columns": {
        "front_left": {"base_m": (-3, 0, 0), "top_m": (0, 0, 4)},
        "front_right": {"base_m": (3, 0, 0), "top_m": (3, 0, 4)},
        "rear_left": {"base_m": (0, 2, 0), "top_m": (0, 2, 4)},
        "rear_right": {"base_m": (3, 2, 0), "top_m": (3, 2, 4)},
    }, "brace_endpoints_m": {}, "anchors_m": {}}
    spec = SimpleNamespace(structure=structure)
    with pytest.raises(ValueError, match="column.*vertical"):
        drawing.build_geometry(spec, assumed)
    assumed["columns"]["front_left"]["base_m"] = (0, 0, 0)
    with pytest.raises(ValueError, match="P3.*support"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("name, axis, offset_m", [
    ("front_left", 0, 3.0),
    ("front_right", 1, 0.01),
    ("rear_left", 2, 2.0),
    ("rear_right", 2, 1.02),
])
def test_rejects_non_vertical_or_non_upward_columns(name, axis, offset_m):
    spec, assumed = fixture_geometry()
    base = list(assumed["columns"][name]["base_m"])
    base[axis] += offset_m
    assumed["columns"][name]["base_m"] = base
    with pytest.raises(ValueError, match="column.*vertical"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("end, side, offset_m", [
    ("front", "right", 1.0),
    ("front", "right", -0.05),  # Still on the P3, but not at the specified support.
    ("front", "left", -0.1),
    ("rear", "right", 0.1),
    ("rear", "left", 0.1),
])
def test_rejects_p3_support_spacing_mismatch(end, side, offset_m):
    spec, assumed = fixture_geometry()
    column = assumed["columns"][f"{end}_{side}"]
    for key in ("base_m", "top_m"):
        point = list(column[key])
        point[0] += offset_m
        column[key] = point
    with pytest.raises(ValueError, match="P3.*support"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("locations", [
    [-1, 1100], [100, 1201], [1100, 100], [100, 100],
    [float("nan"), 1100], [100, float("inf")],
])
def test_rejects_invalid_p3_support_locations(locations):
    spec, assumed = fixture_geometry()
    spec.structure.p3_support_locations_x_mm = locations
    with pytest.raises(ValueError, match="P3.*support"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("end, axis", [("front", 1), ("front", 2), ("rear", 1), ("rear", 2)])
def test_rejects_p3_supports_at_different_y_or_z(end, axis):
    spec, assumed = fixture_geometry()
    column = assumed["columns"][f"{end}_right"]
    for key in ("base_m", "top_m"):
        point = list(column[key])
        point[axis] += 0.01
        column[key] = point
    with pytest.raises(ValueError, match="P3.*support"):
        drawing.build_geometry(spec, assumed)


def test_p3_supports_can_be_at_member_ends_with_translated_origin():
    spec, assumed = fixture_geometry()
    spec.structure.p3_support_locations_x_mm = [0, spec.structure.p3_length_mm]
    for end in ("front", "rear"):
        for side, x_m in (("left", 2.0), ("right", 2.0 + spec.structure.p3_length_mm / 1000)):
            column = assumed["columns"][f"{end}_{side}"]
            for key in ("base_m", "top_m"):
                point = list(column[key])
                point[0] = x_m
                column[key] = point
    brace_columns = {"side_left": ("front_left", "rear_left"),
                     "side_right": ("front_right", "rear_right"),
                     "rear": ("rear_left", "rear_right")}
    for name, endpoints in assumed["brace_endpoints_m"].items():
        for index, column_name in enumerate(brace_columns[name]):
            _, y_m, z_m = endpoints[index]
            endpoints[index] = (assumed["columns"][column_name]["base_m"][0], y_m, z_m)
    spec.structure.purlin_locations_x_mm = [2000, 2000 + spec.structure.p3_length_mm]
    geometry = drawing.build_geometry(spec, assumed)
    for line in (line for line in geometry.lines if line.kind == "P3"):
        end = line.id.removeprefix("P3_")
        assert line.start_m == pytest.approx(assumed["columns"][f"{end}_left"]["top_m"])
        assert line.end_m == pytest.approx(assumed["columns"][f"{end}_right"]["top_m"])


@pytest.mark.parametrize("x_mm", [-1, 1201, float("nan"), float("inf"), -float("inf")])
def test_rejects_purlin_locations_outside_p3_or_nonfinite(x_mm):
    spec, assumed = fixture_geometry()
    spec.structure.purlin_locations_x_mm = [x_mm]
    with pytest.raises(ValueError, match="purlin"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("locations_mm", [
    [500, 500],
    [800, 200, 800],  # Non-adjacent duplicate in an unsorted input.
    [500, 500 + drawing.COORDINATE_TOLERANCE_M * 1000 * 0.5],
])
def test_rejects_coincident_purlin_locations(locations_mm):
    spec, assumed = fixture_geometry()
    spec.structure.purlin_locations_x_mm = locations_mm
    with pytest.raises(ValueError, match="purlin"):
        drawing.build_geometry(spec, assumed)


def test_distinct_nearby_purlins_preserve_input_order_and_hardware():
    spec, assumed = fixture_geometry()
    locations_mm = [800, 200, 200 + drawing.COORDINATE_TOLERANCE_M * 1000 * 2]
    spec.structure.purlin_locations_x_mm = locations_mm
    geometry = drawing.build_geometry(spec, assumed)
    lines = [line for line in geometry.lines if line.kind == "W02"]
    assert [line.id for line in lines] == [f"W02_{i}_support" for i in range(1, 4)]
    assert [line.start_m[0] for line in lines] == [x / 1000 for x in locations_mm]
    records = [record for record in geometry.hardware if record.kind == "TC01"]
    assert [(record.id, record.target, record.point_m[0]) for record in records] == [
        (f"TC01?_W02_{i}_{end}", f"W02_{i}_support", x / 1000)
        for i, x in enumerate(locations_mm, 1) for end in ("front", "rear")
    ]


@pytest.mark.parametrize("field", ["purlin_eave_overhang_mm", "purlin_ridge_overhang_mm"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), -float("inf")])
def test_rejects_negative_or_nonfinite_purlin_overhang(field, value):
    spec, assumed = fixture_geometry()
    setattr(spec.structure, field, value)
    with pytest.raises(ValueError, match="overhang"):
        drawing.build_geometry(spec, assumed)


def test_purlin_locations_at_translated_p3_ends_and_zero_overhang():
    spec, assumed = fixture_geometry()
    shift_m = -3.0
    for column in assumed["columns"].values():
        for key in ("base_m", "top_m"):
            x_m, y_m, z_m = column[key]
            column[key] = (x_m + shift_m, y_m, z_m)
    for endpoints in assumed["brace_endpoints_m"].values():
        for index, (x_m, y_m, z_m) in enumerate(endpoints):
            endpoints[index] = (x_m + shift_m, y_m, z_m)
    spec.structure.purlin_locations_x_mm = [shift_m * 1000,
                                            shift_m * 1000 + spec.structure.p3_length_mm]
    spec.structure.purlin_eave_overhang_mm = 0
    spec.structure.purlin_ridge_overhang_mm = 0
    geometry = drawing.build_geometry(spec, assumed)
    estimates = dict(geometry.connection_estimates)
    for index, x_mm in enumerate(spec.structure.purlin_locations_x_mm, 1):
        for end in ("front", "rear"):
            p3 = next(line for line in geometry.lines if line.id == f"P3_{end}")
            point = estimates[f"TC01?_W02_{index}_{end}"]
            expected = p3.start_m if index == 1 else p3.end_m
            assert point == pytest.approx(expected)
            assert point[0] == pytest.approx(x_mm / 1000)
    assert all(line.length_m == 0 for line in geometry.lines if line.kind == "W02_extension")


@pytest.mark.parametrize("end, x_mm", [("front", 0), ("rear", 1200)])
def test_purlin_must_intersect_both_shifted_p3_members(end, x_mm):
    spec, assumed = fixture_geometry()
    shift_m = 0.1 if end == "front" else -0.1
    for side in ("left", "right"):
        column = assumed["columns"][f"{end}_{side}"]
        for key in ("base_m", "top_m"):
            x_m, y_m, z_m = column[key]
            column[key] = (x_m + shift_m, y_m, z_m)
    spec.structure.purlin_locations_x_mm = [x_mm]
    with pytest.raises(ValueError, match="purlin"):
        drawing.build_geometry(spec, assumed)


def test_column_height_and_member_length_are_distinct():
    spec, assumed = fixture_geometry()
    column = assumed["columns"]["front_left"]
    base = list(column["base_m"])
    base[2] = -0.48
    column["base_m"] = base
    geometry = drawing.build_geometry(spec, assumed)
    assert ("P1_front_left: height 1000.0 mm; member length 1000.0 mm; "
            "top GL 520.0 mm") in drawing._notes(geometry)

    # Even a manually constructed inclined line must not be labelled with its length as height.
    lines = tuple(replace(line, start_m=(line.end_m[0] - 3, line.end_m[1],
                                         line.end_m[2] - 4))
                  if line.id == "P1_front_left" else line for line in geometry.lines)
    notes = drawing._notes(replace(geometry, lines=lines))
    assert "P1_front_left: height 4000.0 mm; member length 5000.0 mm" in notes


def test_projections_and_anchor_mapping():
    assert drawing.project_point((1, 2, 3), "front") == (1, 3)
    assert drawing.project_point((1, 2, 3), "side") == (2, 3)
    assert drawing.project_point((1, 2, 3), "plan") == (1, 2)
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    for name, anchor in geometry.anchors:
        top = assumed["columns"][name]["top_m"]
        line = next(x for x in geometry.lines if x.id == f"WIRE_{name}")
        assert line.start_m == pytest.approx(top)
        assert line.end_m == pytest.approx(anchor)
        assert anchor[2] == 0
        assert (anchor[0] < top[0]) == name.endswith("left")
        assert (anchor[1] < top[1]) == name.startswith("front")
    for line in (x for x in geometry.lines if x.kind == "virtual"):
        assert line.start_m[1] == 0
        assert line.end_m[1] == pytest.approx(0.8)
        assert line.start_m[0] != line.end_m[0]


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_rendered_lines_match_geometry(view):
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, view)
    try:
        plotted = fig.axes[0].lines
        assert len(plotted) == len(geometry.lines)
        for artist, line in zip(plotted, geometry.lines):
            if view == "3d":
                xs, ys, zs = artist.get_data_3d()
                for actual, expected in zip((xs, ys, zs), zip(line.start_m, line.end_m)):
                    assert actual == pytest.approx(expected)
            else:
                a = drawing.project_point(line.start_m, view)
                b = drawing.project_point(line.end_m, view)
                assert artist.get_xdata() == pytest.approx((a[0], b[0]))
                assert artist.get_ydata() == pytest.approx((a[1], b[1]))
    finally:
        plt.close(fig)
def test_geometry_ignores_loads_and_solvers(monkeypatch):
    spec, assumed = fixture_geometry()
    expected = drawing.build_geometry(spec, assumed)

    def fail(*args, **kwargs):
        raise AssertionError("analysis must not be called")

    monkeypatch.setattr(provisional, "solve_unilateral", fail)
    monkeypatch.setattr(provisional, "build_phase1_frame_model", fail)
    changed = spec.model_copy(deep=True)
    changed.loads.total_roof_load_n = 1
    changed.structure.roof_area_m2 = 99
    changed.purlin_tributary_widths_mm = [1]
    assert drawing.build_geometry(changed, assumed) == expected


def test_cli_writes_png_and_pdf_without_solving(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise AssertionError("analysis must not be called")

    monkeypatch.setattr(provisional, "solve_unilateral", fail)
    monkeypatch.setattr(provisional, "build_phase1_frame_model", fail)
    monkeypatch.setattr(sys, "argv", ["drawing", "--output-dir", str(tmp_path), "--dpi", "50"])
    assert drawing.main() == 0
    for view in ("front", "side", "plan", "3d"):
        png = (tmp_path / f"phase1_{view}.png").read_bytes()
        pdf = (tmp_path / f"phase1_{view}.pdf").read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", png[16:24]) == (800, 450)
        assert pdf.startswith(b"%PDF-")
        assert len(png) > 1000 and len(pdf) > 1000
    details = (tmp_path / "phase1_details.txt").read_text(encoding="utf-8")
    pdf = (tmp_path / "phase1_details.pdf").read_bytes()
    assert details.startswith("PROVISIONAL SCHEMATIC")
    assert pdf.startswith(b"%PDF-")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) > 1
    spec, assumed = fixture_geometry()
    assert details == drawing._details_text(drawing.build_geometry(spec, assumed))


def test_annotated_coordinates_and_connection_estimates():
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    notes = drawing._notes(geometry)
    assert "B01_front_left: (100.0, 0.0, GL 0.0)" in notes
    assert "B04_front_left: (-267.7, -367.7, GL 0.0)" in notes
    assert "B04_rear_left: (-621.2, 1521.2, GL 0.0)" in notes
    assert "P7_side_left: joint distance 1063.0 mm; GL 150.0 / 850.0" in notes
    assert len(geometry.feet) == 4
    for name, point in geometry.feet:
        column = assumed["columns"][name.removeprefix("B01_")]
        assert point == pytest.approx(column["base_m"])
        assert f"{name}: {drawing._coordinate_text(point)}" in notes
    for name, point in geometry.anchors:
        assert f"B04_{name}: {drawing._coordinate_text(point)}" in notes
    for name, point in geometry.brace_joints:
        assert f"{name}?: {drawing._coordinate_text(point)}" in notes
    for line in (item for item in geometry.lines if item.kind == "P7"):
        assert (f"GL {line.start_m[2] * 1000:.1f} / "
                f"{line.end_m[2] * 1000:.1f}") in notes
    estimates = dict(geometry.connection_estimates)
    assert len(estimates) == 4 + 2 * len(spec.structure.purlin_locations_x_mm)
    for name, column in assumed["columns"].items():
        assert estimates[f"C01?_{name}"] == pytest.approx(column["top_m"])
    for line in (item for item in geometry.lines if item.kind == "W02"):
        stem = line.id.removesuffix("_support")
        assert estimates[f"TC01?_{stem}_front"] == pytest.approx(line.start_m)
        assert estimates[f"TC01?_{stem}_rear"] == pytest.approx(line.end_m)
    assert "model connection points" in notes and "hardware" in notes
    assert "NOT FOR CONSTRUCTION" in notes and "ORDERING OR SAFETY" in notes
    assert "p3_length_mm" in notes and "NOT physical members" in notes
    for line in (item for item in geometry.lines if item.kind == "W02_extension"):
        endpoint = line.start_m if line.id.endswith("_eave") else line.end_m
        assert f"{line.id} end: {drawing._coordinate_text(endpoint)}" in notes


def test_geometry_tracks_independent_input_changes():
    spec, assumed = fixture_geometry()
    changed = spec.model_copy(deep=True)
    changed.structure.overall_length_mm += 200
    changed.structure.purlin_load_span_mm += 17
    changed.structure.purlin_span_mm += 3
    changed.structure.p3_length_mm += 70
    changed.structure.p3_support_locations_x_mm = [130, 1110]
    changed.structure.eave_height_mm += 25
    changed.structure.purlin_eave_overhang_mm += 8
    with (ROOT / "params" / "phase1_provisional.yaml").open(encoding="utf-8") as stream:
        bracing = yaml.safe_load(stream)["bracing"]
    bracing["side_front_height_m"] += 0.02
    updated = provisional.provisional_geometry(changed.structure, bracing)
    original = drawing.build_geometry(spec, assumed)
    geometry = drawing.build_geometry(changed, updated)
    assert geometry.cut_length_m == pytest.approx(original.cut_length_m + 0.017)
    assert geometry.specified_span_m == pytest.approx(original.specified_span_m + 0.003)
    assert geometry.p3_cut_length_m == pytest.approx(original.p3_cut_length_m + 0.07)
    for line in (item for item in geometry.lines if item.kind == "P3"):
        assert line.start_m[0] == pytest.approx(0)
        assert line.end_m[0] == pytest.approx(changed.structure.p3_length_mm / 1000)
    assert dict(geometry.feet)["B01_front_left"][0] == pytest.approx(0.13)
    assert dict(geometry.brace_joints)["C02_P7_side_left_1"][2] == pytest.approx(0.17)
    notes = drawing._notes(geometry)
    assert "purlin_load_span_mm 1077.0 mm" in notes
    assert "purlin_span_mm 946.4 mm" in notes
    assert "p3_length_mm: 1270.0 mm" in notes
    assert "height 545.0 mm" in notes
    line = next(item for item in geometry.lines if item.id == "W02_1_support")
    total_mm = line.length_m * 1000 + 66 + 59
    assert f"minus cut reference {total_mm - 1077:+.2f} mm" in notes
    assert geometry.anchors != original.anchors


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_rendered_markers_and_notes(view):
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, view)
    try:
        ax = fig.axes[0]
        assert len(ax.collections) == (len(geometry.feet) + len(geometry.anchors)
                                       + len(geometry.brace_joints)
                                       + len(geometry.connection_estimates))
        notes = fig.axes[1].texts[0].get_text()
        assert notes == drawing._figure_notes(view)
        assert "NOT FOR CONSTRUCTION" in notes
        assert "not surveyed" in notes
        assert "phase1_details.txt" in notes
        details = drawing._details_text(geometry)
        for name, point in geometry.connection_estimates:
            assert f"{name}: {drawing._coordinate_text(point)}" in details
        for line in geometry.lines:
            assert f"{line.id} start: {drawing._coordinate_text(line.start_m)}" in details
            assert f"{line.id} end: {drawing._coordinate_text(line.end_m)}" in details
        if view == "3d":
            assert not ax.texts
        else:
            groups = drawing._label_groups(geometry, view)
            labels = [text.get_text() for text in ax.texts]
            assert len(labels) == len(set(labels))
            assert set(labels) <= {label for label, _, _ in groups}
            section = details.split(f"{view.upper()} VIEW REFERENCES", 1)[1]
            section = section.split("\n\n", 1)[0]
            for label, _, names in groups:
                for name in names:
                    assert f"{label}: {name}\n" in section + "\n"
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            boxes = [text.get_window_extent(renderer) for text in ax.texts]
            assert all(not first.overlaps(second)
                       for index, first in enumerate(boxes)
                       for second in boxes[index + 1:])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("view", ["front", "side", "plan"])
def test_coincident_projected_labels_are_grouped(view):
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    point = geometry.feet[0][1]
    duplicate = replace(
        geometry,
        feet=geometry.feet + (("B01_duplicate", point),),
        connection_estimates=geometry.connection_estimates + (("C01?_duplicate", point),),
    )
    groups = drawing._label_groups(duplicate, view)
    at_point = [(label, names) for label, xy, names in groups
                if xy == drawing.project_point(point, view)]
    assert len(at_point) == 1
    label, names = at_point[0]
    assert {geometry.feet[0][0], "B01_duplicate", "C01?_duplicate"} <= set(names)
    fig = drawing.make_figure(duplicate, view)
    try:
        assert sum(text.get_text() == label for text in fig.axes[0].texts) <= 1
        details = drawing._details_text(duplicate)
        assert f"B01_duplicate: {drawing._coordinate_text(point)}" in details
        assert f"C01?_duplicate: {drawing._coordinate_text(point)}" in details
    finally:
        plt.close(fig)


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_view_layout_and_limits(view):
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, view)
    try:
        fig.canvas.draw()
        assert tuple(fig.get_size_inches()) == pytest.approx((16, 9))
        ax, info = fig.axes
        assert ax.bbox.width / fig.dpi >= 5
        assert ax.bbox.height / fig.dpi >= 2.5
        assert ax.bbox.width * ax.bbox.height / fig.dpi**2 >= 18
        renderer = fig.canvas.get_renderer()
        for text in [*info.texts, *ax.texts, ax.title, fig._suptitle]:
            box = text.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0)
            assert fig.bbox.contains(box.x1, box.y1)
        points = [point for line in geometry.lines for point in (line.start_m, line.end_m)]
        if view == "3d":
            coordinates = list(zip(*points))
            limits = [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]
        else:
            coordinates = list(zip(*(drawing.project_point(point, view) for point in points)))
            limits = [ax.get_xlim(), ax.get_ylim()]
        for values, (low, high) in zip(coordinates, limits):
            span = max(values) - min(values)
            assert low <= min(values) <= max(values) <= high
            if span:
                assert high - low <= 2 * span
    finally:
        plt.close(fig)


def test_detail_inventory_and_paginated_pdf_layout(monkeypatch, tmp_path):
    import matplotlib.backends.backend_pdf as backend_pdf

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    details = drawing._details_text(geometry)
    for name, point in geometry.feet:
        assert f"{name}: {drawing._coordinate_text(point)}" in details
    for name, point in geometry.anchors:
        assert f"B04_{name}: {drawing._coordinate_text(point)}" in details
    for name, point in geometry.brace_joints:
        assert f"{name}?: {drawing._coordinate_text(point)}" in details
    for name, point in geometry.connection_estimates:
        assert f"{name}: {drawing._coordinate_text(point)}" in details
    for line in geometry.lines:
        assert f"{line.id} start: {drawing._coordinate_text(line.start_m)}" in details
        assert f"{line.id} end: {drawing._coordinate_text(line.end_m)}" in details

    pages = drawing._details_pages(details)
    assert len(pages) > 1
    assert all(len(page) <= 42 and all(len(row) <= 90 for row in page) for page in pages)
    long_id = "part_" + "x" * 200
    assert "".join(drawing._details_pages(long_id)[0]) == long_id
    rendered = []

    class CapturePdf:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def savefig(self, fig):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for text in fig.texts:
                box = text.get_window_extent(renderer)
                assert fig.bbox.contains(box.x0, box.y0)
                assert fig.bbox.contains(box.x1, box.y1)
            rendered.append([text.get_text() for text in fig.texts[1:]])

    monkeypatch.setattr(backend_pdf, "PdfPages", CapturePdf)
    drawing._write_details(geometry, tmp_path)
    assert (tmp_path / "phase1_details.txt").read_text(encoding="utf-8") == details
    assert rendered == pages
    extended = replace(geometry, feet=geometry.feet + ((long_id, (0.0, 0.0, 0.0)),))
    rendered.clear()
    drawing._write_details(extended, tmp_path)
    assert rendered == drawing._details_pages(drawing._details_text(extended))
    assert long_id in (tmp_path / "phase1_details.txt").read_text(encoding="utf-8")


def test_invalid_export_dpi_does_not_create_output(tmp_path):
    spec, assumed = fixture_geometry()
    destination = tmp_path / "drawings"
    with pytest.raises(ValueError, match="dpi must be positive"):
        drawing.export_drawings(drawing.build_geometry(spec, assumed), destination, dpi=0)
    assert not destination.exists()


def test_section_inputs_control_outlines_and_axis_parallel_projection():
    from params.schema import load_materials

    spec, assumed = fixture_geometry()
    materials = load_materials()
    with (ROOT / "params" / "phase1_provisional.yaml").open(encoding="utf-8") as stream:
        spf = yaml.safe_load(stream)["spf"]
    geometry = drawing.build_geometry(spec, assumed, materials=materials, spf=spf)
    pipe = next(line for line in geometry.lines if line.kind == "P1")
    board = next(line for line in geometry.lines if line.kind == "W02")
    plan = drawing._projected_outline(drawing._member_vertices(pipe, geometry), "plan")
    assert max(x for x, _ in plan) - min(x for x, _ in plan) == pytest.approx(
        materials.materials[spec.structure.base_frame["material"]].circular_diameter_mm / 1000)
    front = drawing._projected_outline(drawing._member_vertices(board, geometry), "front")
    assert max(x for x, _ in front) - min(x for x, _ in front) == pytest.approx(
        spf["width_mm"] / 1000)
    changed_materials = materials.model_copy(deep=True)
    changed_materials.materials[spec.structure.base_frame["material"]].circular_diameter_mm *= 2
    changed_spf = {**spf, "width_mm": spf["width_mm"] * 2,
                   "height_mm": spf["height_mm"] * 2}
    changed = drawing.build_geometry(spec, assumed, materials=changed_materials, spf=changed_spf)
    updated_plan = drawing._projected_outline(drawing._member_vertices(pipe, changed), "plan")
    assert max(x for x, _ in updated_plan) - min(x for x, _ in updated_plan) == pytest.approx(
        2 * (max(x for x, _ in plan) - min(x for x, _ in plan)))
    updated_front = drawing._projected_outline(drawing._member_vertices(board, changed), "front")
    assert max(x for x, _ in updated_front) - min(x for x, _ in updated_front) == pytest.approx(
        2 * (max(x for x, _ in front) - min(x for x, _ in front)))
    original_vertices = drawing._member_vertices(board, geometry)
    changed_vertices = drawing._member_vertices(board, changed)
    assert math.dist(original_vertices[0], original_vertices[2]) * 2 == pytest.approx(
        math.dist(changed_vertices[0], changed_vertices[2]))


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_shapes_render_without_replacing_centerlines(view):
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, view)
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == len(geometry.lines)
        assert ax.patches
        notes = drawing._figure_notes(view)
        assert "Centerlines" in notes and "outlines" in notes
        assert "unverified" in notes
    finally:
        plt.close(fig)


def test_invalid_section_dimensions_are_rejected():
    from params.schema import load_materials

    spec, assumed = fixture_geometry()
    materials = load_materials()
    for width in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="section"):
            drawing.build_geometry(spec, assumed, materials=materials,
                                   spf={"width_mm": width, "height_mm": 89})


def test_end_on_rectangular_section_and_extension_rendering():
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    line = drawing.Line("test", "W02", (0, 0, 0), (0, 1, 0))
    end_on = drawing._projected_outline(drawing._member_vertices(line, geometry), "front")
    assert max(x for x, _ in end_on) - min(x for x, _ in end_on) == pytest.approx(
        geometry.spf_width_m)
    assert max(y for _, y in end_on) - min(y for _, y in end_on) == pytest.approx(
        geometry.spf_height_m)
    extension = replace(line, kind="W02_extension")
    fig, ax = plt.subplots()
    try:
        drawing._draw_envelope(ax, extension, geometry, "front")
        assert ax.patches[0].get_linestyle() == "--"
        assert not drawing._member_vertices(replace(line, kind="wire"), geometry)
        assert not drawing._member_vertices(replace(line, kind="virtual"), geometry)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("diameter_m, anchors", [
    (0.4, ()),
    (0.001, (("outside", (2.0, -3.0, 4.0)),)),
])
def test_3d_box_aspect_matches_displayed_axis_ranges(diameter_m, anchors):
    import matplotlib.pyplot as plt

    geometry = drawing.DrawingGeometry(
        lines=(drawing.Line("pipe", "P3", (0, 0, 0), (1, 0, 0)),),
        anchors=anchors, brace_joints=(), feet=(), connection_estimates=(),
        p3_cut_length_m=1, cut_length_m=1, specified_span_m=1,
        eave_overhang_m=0, ridge_overhang_m=0, pipe_diameter_m=diameter_m,
    )
    fig = drawing.make_figure(geometry, "3d")
    try:
        ax = fig.axes[0]
        for _ in range(2):
            fig.canvas.draw()
            limits = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
            scales = [aspect / abs(high - low)
                      for aspect, (low, high) in zip(ax.get_box_aspect(), limits)]
            assert scales == pytest.approx([scales[0]] * 3)
    finally:
        plt.close(fig)


def test_three_dimensional_envelopes_have_input_vertices_and_fit_limits():
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, "3d")
    try:
        ax = fig.axes[0]
        fig.canvas.draw()
        actual = {tuple(vertex) for patch in ax.patches for vertex in patch.points_3d}
        expected = {vertex for line in geometry.lines
                    for vertex in drawing._member_vertices(line, geometry)}
        assert actual == expected
        for point in expected:
            for coordinate, (low, high) in zip(point, (ax.get_xlim(), ax.get_ylim(),
                                                        ax.get_zlim())):
                assert low <= coordinate <= high
    finally:
        plt.close(fig)


def test_roof_surface_width_endpoints_and_rafter_top():
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    vertices = geometry.roof_surface_m
    assert len(vertices) == 4
    width_m = spec.structure.overall_width_mm / 1000
    p3 = next(line for line in geometry.lines if line.id == "P3_front")
    center_m = (p3.start_m[0] + p3.end_m[0]) / 2
    assert [point[0] for point in vertices] == pytest.approx(
        [center_m - width_m / 2, center_m + width_m / 2,
         center_m + width_m / 2, center_m - width_m / 2])
    support = next(line for line in geometry.lines if line.id == "W02_1_support")
    axis_y = (support.end_m[1] - support.start_m[1]) / support.length_m
    axis_z = (support.end_m[2] - support.start_m[2]) / support.length_m
    normal = (0, -axis_z, axis_y)
    if normal[2] < 0:
        normal = tuple(-v for v in normal)
    eave = next(line.start_m for line in geometry.lines if line.id == "W02_1_eave")
    ridge = next(line.end_m for line in geometry.lines if line.id == "W02_1_ridge")
    for vertex, endpoint in zip(vertices, (eave, eave, ridge, ridge)):
        assert vertex[1:] == pytest.approx(tuple(
            endpoint[i] + normal[i] * geometry.spf_height_m / 2 for i in (1, 2)))
    for line in geometry.lines:
        if line.kind.startswith("W02"):
            for point in drawing._member_vertices(line, geometry):
                offset = sum((point[i] - vertices[0][i]) * normal[i] for i in range(3))
                assert offset <= 1e-12
    assert math.dist(vertices[0], vertices[3]) == pytest.approx(math.dist(eave, ridge))


def test_roof_surface_tracks_width_geometry_and_section():
    spec, assumed = fixture_geometry()
    original = drawing.build_geometry(spec, assumed, spf={"width_mm": 38, "height_mm": 89})
    spec.structure.overall_width_mm += 400
    spec.structure.purlin_eave_overhang_mm += 50
    spec.structure.purlin_ridge_overhang_mm += 30
    for column in assumed["columns"].values():
        for key in ("base_m", "top_m"):
            x, y, z = column[key]
            column[key] = (x + 2, y, z + 0.2)
    for endpoints in assumed["brace_endpoints_m"].values():
        for index, (x_m, y_m, z_m) in enumerate(endpoints):
            endpoints[index] = (x_m + 2, y_m, z_m + 0.2)
    spec.structure.purlin_locations_x_mm = [x + 2000 for x in spec.structure.purlin_locations_x_mm]
    changed = drawing.build_geometry(spec, assumed, spf={"width_mm": 60, "height_mm": 120})
    a, b, c, d = changed.roof_surface_m
    assert b[0] - a[0] == pytest.approx(spec.structure.overall_width_mm / 1000)
    assert (a[0] + b[0]) / 2 == pytest.approx(
        (original.roof_surface_m[0][0] + original.roof_surface_m[1][0]) / 2 + 2)
    assert math.dist(a, d) == pytest.approx(
        math.dist(original.roof_surface_m[0], original.roof_surface_m[3]) + 0.08)
    assert a[2] != pytest.approx(original.roof_surface_m[0][2])
    assert c[0] == pytest.approx(b[0])


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_roof_surface_rendering_and_annotation(view):
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, view)
    try:
        ax, info = fig.axes
        surfaces = [artist for artist in ax.get_children() if artist.get_gid() == "roof_surface"]
        assert len(surfaces) == (1 if view in {"plan", "3d"} else 0)
        if surfaces:
            assert 0 < surfaces[0].get_alpha() < 1
            assert surfaces[0].vertices_m == geometry.roof_surface_m
            fig.canvas.draw()
            for text in [*info.texts, *ax.texts, ax.title, fig._suptitle]:
                box = text.get_window_extent(fig.canvas.get_renderer())
                assert fig.bbox.contains(box.x0, box.y0)
                assert fig.bbox.contains(box.x1, box.y1)
            notes = info.texts[0].get_text()
            assert "overall_width_mm" in notes
            assert "P3 midpoint" in notes and "W02 ends" in notes
            assert "NOT evidence" in notes
            assert any(f"{geometry.roof_width_m:.3f} m" in text.get_text()
                       for text in fig.texts)
            if view == "plan":
                expected = [drawing.project_point(point, "plan")
                            for point in geometry.roof_surface_m]
                for actual, point in zip(surfaces[0].get_xy()[:4], expected):
                    assert actual == pytest.approx(point)
            for point in geometry.roof_surface_m:
                limits = (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()) if view == "3d" else (
                    ax.get_xlim(), ax.get_ylim())
                for coordinate, (low, high) in zip(point, limits):
                    assert low <= coordinate <= high
        details = drawing._details_text(geometry)
        assert "overall_width_mm" in details and "P3 midpoint" in details
        assert "W02" in details and "NOT evidence" in details
        for index, vertex in enumerate(geometry.roof_surface_m, 1):
            assert f"Roof surface corner {index}: {drawing._coordinate_text(vertex)}" in details
    finally:
        plt.close(fig)


@pytest.mark.parametrize("width", [0, -1, float("nan"), float("inf")])
def test_roof_surface_rejects_invalid_width(width):
    spec, assumed = fixture_geometry()
    spec.structure.overall_width_mm = width
    with pytest.raises(ValueError, match="roof width"):
        drawing.build_geometry(spec, assumed)


def test_roof_surface_follows_modified_slope_and_not_spf_width():
    spec, assumed = fixture_geometry()
    for side in ("left", "right"):
        column = assumed["columns"][f"rear_{side}"]
        x, y, z = column["top_m"]
        column["top_m"] = (x, y, z + 0.3)
    narrow = drawing.build_geometry(spec, assumed, spf={"width_mm": 38, "height_mm": 89})
    wide = drawing.build_geometry(spec, assumed, spf={"width_mm": 90, "height_mm": 89})
    assert narrow.roof_surface_m == wide.roof_surface_m
    line = next(line for line in narrow.lines if line.id == "W02_1_support")
    normal = (0, -(line.end_m[2] - line.start_m[2]) / line.length_m,
              (line.end_m[1] - line.start_m[1]) / line.length_m)
    for member in narrow.lines:
        if member.kind.startswith("W02"):
            for point in drawing._member_vertices(member, wide):
                assert sum((point[i] - wide.roof_surface_m[0][i]) * normal[i]
                           for i in range(3)) <= 1e-12


def test_rendered_roof_surface_tracks_width_input():
    import matplotlib.pyplot as plt

    spec, assumed = fixture_geometry()
    original = drawing.build_geometry(spec, assumed)
    spec.structure.overall_width_mm += 500
    changed = drawing.build_geometry(spec, assumed)
    figures = [drawing.make_figure(geometry, "plan") for geometry in (original, changed)]
    try:
        widths_m = []
        for fig in figures:
            surface = next(artist for artist in fig.axes[0].get_children()
                           if artist.get_gid() == "roof_surface")
            xs = [point[0] for point in surface.get_xy()]
            widths_m.append(max(xs) - min(xs))
        assert widths_m[1] - widths_m[0] == pytest.approx(0.5)
    finally:
        for fig in figures:
            plt.close(fig)


@pytest.mark.parametrize("elev", [90, -90, 60, -60])
def test_3d_roof_composites_lines_by_view_depth(elev):
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d import proj3d

    fig = plt.figure(figsize=(4, 4), dpi=100)
    try:
        ax = fig.add_subplot(projection="3d")
        surface = ((-1., -1., 0.), (1., -1., 0.), (1., 1., 0.), (-1., 1., 0.))
        drawing._draw_roof_surface(ax, surface, "3d")
        roof = next(artist for artist in ax.get_children() if artist.get_gid() == "roof_surface")
        points = [(0, -0.4, -0.5), (0, 0.4, 0.5)]
        for _, y, z in points:
            ax.plot([-0.5, 0.5], [y, y], [z, z], color="red", linewidth=8)
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_zlim(-2, 2)
        ax.view_init(elev=elev, azim=-90)
        ax.set_axis_off()

        def pixels():
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())
            result = []
            for point in points:
                x, y, _ = proj3d.proj_transform(*point, ax.get_proj())
                px, py = ax.transData.transform((x, y))
                result.append(image[image.shape[0] - 1 - round(py), round(px), :3].copy())
            return result

        with_roof = pixels()
        roof.set_visible(False)
        without_roof = pixels()
        for point, actual, original in zip(points, with_roof, without_roof):
            if point[2] * elev < 0:
                assert int(actual[2]) >= int(original[2]) + 20, (actual, original)
            else:
                assert actual == pytest.approx(original, abs=2)
    finally:
        plt.close(fig)


def test_3d_figure_notes_disclose_depth_approximation():
    notes = drawing._figure_notes("3d")
    assert "depth" in notes.lower() and "approx" in notes.lower()
    assert "intersect" in notes.lower() and "not guaranteed" in notes.lower()


def test_hardware_records_pairs_quantities_and_coincident_points():
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    records = geometry.hardware
    assert Counter(record.kind for record in records) == {"C01": 4, "C02": 6, "TC01": 8}
    assert len({record.id for record in records}) == 18
    expected = {}
    for name, column in assumed["columns"].items():
        end = name.split("_")[0]
        part = "P1" if end == "front" else "P2"
        expected[f"C01?_{name}"] = ("C01", f"P3_{end}", f"{part}_{name}", column["top_m"])
    for index, x_mm in enumerate(spec.structure.purlin_locations_x_mm, 1):
        for end in ("front", "rear"):
            point = (x_mm / 1000, *assumed["columns"][f"{end}_left"]["top_m"][1:])
            expected[f"TC01?_W02_{index}_{end}"] = (
                "TC01", f"P3_{end}", f"W02_{index}_support", point)
    brace_columns = {"side_left": ("front_left", "rear_left"),
                     "side_right": ("front_right", "rear_right"),
                     "rear": ("rear_left", "rear_right")}
    for name, columns in brace_columns.items():
        for index, column in enumerate(columns, 1):
            part = "P1" if column.startswith("front") else "P2"
            expected[f"C02_P7_{name}_{index}?"] = (
                "C02", f"P7_{name}", f"{part}_{column}",
                assumed["brace_endpoints_m"][name][index - 1])
    assert set(expected) == {record.id for record in records}
    line_ids = {line.id for line in geometry.lines}
    for record in records:
        kind, source, target, point = expected[record.id]
        assert (record.kind, record.source, record.target) == (kind, source, target)
        assert {source, target} <= line_ids
        assert record.point_m == pytest.approx(point)

    spec.structure.purlin_locations_x_mm[0] = spec.structure.p3_support_locations_x_mm[0]
    geometry = drawing.build_geometry(spec, assumed)
    at_point = [record for record in geometry.hardware
                if record.point_m == tuple(assumed["columns"]["front_left"]["top_m"])]
    assert {record.id for record in at_point} >= {"C01?_front_left", "TC01?_W02_1_front"}
    assert len(geometry.hardware) == 18


def test_hardware_tracks_moved_inputs_and_details():
    spec, assumed = fixture_geometry()
    assumed["brace_endpoints_m"]["side_left"][0] = (0.1, 0.0, 0.2)
    spec.structure.purlin_locations_x_mm[0] += 10
    geometry = drawing.build_geometry(spec, assumed)
    records = {record.id: record for record in geometry.hardware}
    assert records["C02_P7_side_left_1?"].point_m == pytest.approx((0.1, 0, 0.2))
    assert records["TC01?_W02_1_front"].point_m[0] == pytest.approx(
        spec.structure.purlin_locations_x_mm[0] / 1000)
    fewer = spec.model_copy(deep=True)
    fewer.structure.purlin_locations_x_mm = fewer.structure.purlin_locations_x_mm[:2]
    assert Counter(record.kind for record in drawing.build_geometry(fewer, assumed).hardware) == {
        "C01": 4, "C02": 6, "TC01": 4}
    details = drawing._details_text(geometry)
    for record in geometry.hardware:
        assert (f"{record.id}: {record.kind}; {record.source} -> {record.target}; "
                f"{drawing._coordinate_text(record.point_m)}") in details
    for kind, count in (("C01", 4), ("C02", 6), ("TC01", 8)):
        assert f"{kind}: {count}" in details
    assert "No analysis" in details
    assert "NOT actual hardware shapes or installation details" in details
    assert "dimensions, eccentricity, actual locations, interference and performance" in details


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_hardware_rendering_legend_and_overlaps(view):
    import matplotlib.pyplot as plt
    from matplotlib.markers import MarkerStyle

    spec, assumed = fixture_geometry()
    spec.structure.purlin_locations_x_mm[0] = spec.structure.p3_support_locations_x_mm[0]
    geometry = drawing.build_geometry(spec, assumed)
    fig = drawing.make_figure(geometry, view)
    try:
        artists = {artist.get_gid(): artist for artist in fig.axes[0].collections
                   if artist.get_gid()}
        for record in geometry.hardware:
            assert record.id in artists
            artist = artists[record.id]
            marker = MarkerStyle(drawing.HARDWARE_STYLES[record.kind][0])
            expected_path = marker.get_path().transformed(marker.get_transform())
            assert artist.get_paths()[0].vertices == pytest.approx(expected_path.vertices)
            if view == "3d":
                assert tuple(float(axis[0]) for axis in artist._offsets3d) == pytest.approx(
                    record.point_m)
            else:
                assert tuple(artist.get_offsets()[0]) == pytest.approx(
                    drawing.project_point(record.point_m, view))
        assert len({drawing.HARDWARE_STYLES[kind][0] for kind in ("C01", "C02", "TC01")}) == 3
        title = fig.axes[0].get_title()
        assert all(kind in title for kind in ("C01", "C02", "TC01"))
        notes = drawing._figure_notes(view)
        assert "overlap" in notes.lower() and "NOT actual hardware" in notes
        assert "performance" in notes and "No analysis" in notes
        overlaps = drawing._hardware_overlaps(geometry, view)
        assert any({"C01?_front_left", "TC01?_W02_1_front"} <= set(ids)
                   for _, ids in overlaps)
        details = drawing._details_text(geometry)
        for _, ids in overlaps:
            assert all(record_id in details for record_id in ids)
    finally:
        plt.close(fig)



@pytest.mark.parametrize("brace", ["side_left", "side_right", "rear"])
def test_reversed_brace_endpoints_are_matched_to_columns(brace):
    spec, assumed = fixture_geometry()
    assumed["brace_endpoints_m"][brace] = list(reversed(assumed["brace_endpoints_m"][brace]))
    geometry = drawing.build_geometry(spec, assumed)
    lines = {line.id: line for line in geometry.lines}
    for record in geometry.hardware:
        if record.source == f"P7_{brace}":
            column = lines[record.target]
            assert record.point_m[:2] == pytest.approx(column.start_m[:2], abs=1e-9)
            assert column.start_m[2] <= record.point_m[2] <= column.end_m[2]


@pytest.mark.parametrize("axis, delta_m", [(0, 0.01), (1, 0.01), (2, -1.0), (2, 2.0)])
def test_brace_endpoint_must_lie_on_its_column(axis, delta_m):
    spec, assumed = fixture_geometry()
    point = list(assumed["brace_endpoints_m"]["side_left"][0])
    point[axis] += delta_m
    assumed["brace_endpoints_m"]["side_left"][0] = point
    with pytest.raises(ValueError, match="brace"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("name", ["middle", "front_extra", "rear_extra"])
def test_unknown_column_is_rejected_instead_of_creating_invalid_c01(name):
    spec, assumed = fixture_geometry()
    assumed["columns"][name] = {"base_m": (0, 0, 0), "top_m": (0, 0, 1)}
    with pytest.raises(ValueError, match="column"):
        drawing.build_geometry(spec, assumed)


@pytest.mark.parametrize("view", ["front", "side", "plan", "3d"])
def test_hardware_overlaps_use_tolerance_without_transitive_false_positives(view):
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    records = tuple(drawing.Hardware(name, "C01", "source", "target", (x, 0, 0))
                    for name, x in (("A", 0), ("B", 0.75e-9), ("C", 1.5e-9)))
    geometry = replace(geometry, hardware=records)
    overlaps = drawing._hardware_overlaps(geometry, view)
    groups = [set(ids) for _, ids in overlaps]
    if view == "side":
        assert any({"A", "B", "C"} <= group for group in groups)
    else:
        assert any({"A", "B"} <= group for group in groups)
        assert any({"B", "C"} <= group for group in groups)
        assert not any({"A", "C"} <= group for group in groups)


def test_overlap_details_report_projected_and_3d_coordinates_in_mm():
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    records = tuple(drawing.Hardware(name, "C01", "source", "target", point)
                    for name, point in (("A", (1, 0, 2)), ("B", (1, 0, 2 + 5e-10))))
    details = drawing._notes(replace(geometry, hardware=records))
    assert "(1000.0, 0.0, 2000.0): A, B" in details
    assert "(1000.0, 2000.0): A, B" in details
    assert "hardware overlaps (mm;" in details



@pytest.mark.parametrize("view, axis", [("front", 0), ("side", 1), ("plan", 0), ("3d", 2)])
@pytest.mark.parametrize("offset_m", [4e-5, 2e-9, -2e-9])
def test_distinct_overlap_group_coordinates_retain_mm_precision(view, axis, offset_m):
    spec, assumed = fixture_geometry()
    geometry = drawing.build_geometry(spec, assumed)
    first = [0.0, 0.0, 0.0]
    second = first.copy()
    second[axis] = offset_m
    records = tuple(
        drawing.Hardware(name, "C01", "source", "target", tuple(point))
        for name, point in (("A", first), ("B", first), ("C", second), ("D", second))
    )
    geometry = replace(geometry, hardware=records)
    assert [ids for _, ids in drawing._hardware_overlaps(geometry, view)] == [
        ("A", "B"), ("C", "D")
    ]
    details = drawing._details_text(geometry)
    header = f"{view.upper()} hardware overlaps (mm; projected except 3D):\n"
    rows = details.split(header, 1)[1].splitlines()[:2]
    parsed = [tuple(float(value) for value in row.split(":", 1)[0].strip("()").split(", "))
              for row in rows]
    assert parsed[0] != parsed[1]
    for actual, (point, _) in zip(parsed, drawing._hardware_overlaps(geometry, view)):
        assert actual == pytest.approx(tuple(value * 1000 for value in point), abs=1e-12)
    assert rows[0].endswith(": A, B") and rows[1].endswith(": C, D")
    assert "approximate" in details.lower()
    assert "not surveyed" in details.lower()
