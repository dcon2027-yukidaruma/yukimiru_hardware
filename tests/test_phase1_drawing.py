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
    geometry = drawing.build_geometry(spec, assumed)
    for line in (line for line in geometry.lines if line.kind == "P3"):
        end = line.id.removeprefix("P3_")
        assert line.start_m == pytest.approx(assumed["columns"][f"{end}_left"]["top_m"])
        assert line.end_m == pytest.approx(assumed["columns"][f"{end}_right"]["top_m"])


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
