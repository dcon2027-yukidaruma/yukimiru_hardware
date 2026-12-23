"""Input-only provisional geometry drawings; not for construction or safety decisions."""
from __future__ import annotations

import argparse
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

import yaml

from params.schema import load_materials, load_project_spec

ROOT = Path(__file__).resolve().parent.parent
Point = tuple[float, float, float]
# Absolute tolerance for coordinate conversion and geometric coincidence, in metres.
COORDINATE_TOLERANCE_M = 1e-9


@dataclass(frozen=True)
class Line:
    id: str
    kind: str
    start_m: Point
    end_m: Point

    @property
    def length_m(self) -> float:
        return math.dist(self.start_m, self.end_m)


@dataclass(frozen=True)
class Hardware:
    id: str
    kind: str
    source: str
    target: str
    point_m: Point


@dataclass(frozen=True)
class DrawingGeometry:
    lines: tuple[Line, ...]
    anchors: tuple[tuple[str, Point], ...]
    brace_joints: tuple[tuple[str, Point], ...]
    feet: tuple[tuple[str, Point], ...]
    connection_estimates: tuple[tuple[str, Point], ...]
    p3_cut_length_m: float
    cut_length_m: float
    specified_span_m: float
    eave_overhang_m: float
    ridge_overhang_m: float
    pipe_diameter_m: float = 0.0
    spf_width_m: float = 0.0
    spf_height_m: float = 0.0
    roof_surface_m: tuple[Point, ...] = ()
    roof_width_m: float = 0.0
    hardware: tuple[Hardware, ...] = ()


def _point(value) -> Point:
    point = tuple(float(v) for v in value)
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError("expected a finite 3D point")
    return point


def project_point(point: Point, view: str) -> tuple[float, float]:
    """Orthographic projection, without changing units or reversing axes."""
    axes = {"front": (0, 2), "side": (1, 2), "plan": (0, 1)}
    i, j = axes[view]
    return point[i], point[j]


def build_geometry(spec, provisional_geometry: dict, *, materials=None, spf=None) -> DrawingGeometry:
    """Build from structure fields and provisional coordinates, in metres.

    W02 extensions use specified overhangs along the support-node slope;
    these are assumptions, not verified cut endpoints.
    """
    s = spec.structure
    columns = provisional_geometry["columns"]
    braces = provisional_geometry["brace_endpoints_m"]
    anchors = provisional_geometry["anchors_m"]
    lines = []
    feet = []
    connections = []
    hardware = []
    tolerance_m = COORDINATE_TOLERANCE_M
    expected_columns = {f"{end}_{side}" for end in ("front", "rear")
                        for side in ("left", "right")}
    if set(columns) != expected_columns:
        raise ValueError("columns must contain exactly the front and rear left and right columns")
    p3_length_m = s.p3_length_mm / 1000
    support_m = tuple(value / 1000 for value in s.p3_support_locations_x_mm)
    if (not math.isfinite(p3_length_m) or p3_length_m <= 0 or len(support_m) != 2
            or not all(math.isfinite(value) for value in support_m)
            or not 0 <= support_m[0] < support_m[1] <= p3_length_m):
        raise ValueError("P3 support locations must be ordered and within the member")
    for name, column in columns.items():
        part = "P1" if name.startswith("front_") else "P2"
        base = _point(column["base_m"])
        top = _point(column["top_m"])
        if (not all(math.isclose(base[i], top[i], rel_tol=0, abs_tol=tolerance_m)
                    for i in (0, 1)) or top[2] <= base[2]):
            raise ValueError(f"column {name} must be vertical and point upward")
        lines.append(Line(f"{part}_{name}", part, base, top))
        feet.append((f"B01_{name}", base))
        connections.append((f"C01?_{name}", top))
        end = name.split("_")[0]
        hardware.append(Hardware(f"C01?_{name}", "C01", f"P3_{end}",
                                 f"{part}_{name}", top))
    p3_lines = []
    for end in ("front", "rear"):
        left = _point(columns[f"{end}_left"]["top_m"])
        right = _point(columns[f"{end}_right"]["top_m"])
        if not all(math.isclose(left[i], right[i], rel_tol=0, abs_tol=tolerance_m)
                   for i in (1, 2)):
            raise ValueError("P3 supports must share Y and Z")
        origin_x_m = left[0] - support_m[0]
        if not math.isclose(right[0], origin_x_m + support_m[1],
                            rel_tol=0, abs_tol=tolerance_m):
            raise ValueError(f"P3 {end} right support does not match specified locations")
        p3_line = Line(f"P3_{end}", "P3", (origin_x_m, left[1], left[2]),
                       (origin_x_m + p3_length_m, left[1], left[2]))
        p3_lines.append(p3_line)
        lines.append(p3_line)
    front = _point(columns["front_left"]["top_m"])
    rear = _point(columns["rear_left"]["top_m"])
    dy_m, dz_m = rear[1] - front[1], rear[2] - front[2]
    span_m = math.hypot(dy_m, dz_m)
    if span_m == 0:
        raise ValueError("W02 support nodes must be distinct")
    uy, uz = dy_m / span_m, dz_m / span_m
    eave_m = s.purlin_eave_overhang_mm / 1000
    ridge_m = s.purlin_ridge_overhang_mm / 1000
    if not all(math.isfinite(value) and value >= 0 for value in (eave_m, ridge_m)):
        raise ValueError("purlin overhangs must be finite and nonnegative")
    purlin_locations_m = []
    for index, x_mm in enumerate(s.purlin_locations_x_mm, 1):
        x_m = x_mm / 1000
        if (not math.isfinite(x_m) or any(
                x_m < line.start_m[0] - tolerance_m or x_m > line.end_m[0] + tolerance_m
                for line in p3_lines)):
            raise ValueError("purlin location must be finite and within both P3 members")
        if any(math.isclose(x_m, previous_m, rel_tol=0, abs_tol=tolerance_m)
               for previous_m in purlin_locations_m):
            raise ValueError("purlin locations must not coincide")
        purlin_locations_m.append(x_m)
        a = (x_m, front[1], front[2])
        b = (x_m, rear[1], rear[2])
        connections.extend(((f"TC01?_W02_{index}_front", a),
                            (f"TC01?_W02_{index}_rear", b)))
        for end, point in (("front", a), ("rear", b)):
            hardware.append(Hardware(f"TC01?_W02_{index}_{end}", "TC01", f"P3_{end}",
                                     f"W02_{index}_support", point))
        lines.append(Line(f"W02_{index}_support", "W02", a, b))
        lines.append(Line(f"W02_{index}_eave", "W02_extension",
                          (x_m, a[1] - eave_m * uy, a[2] - eave_m * uz), a))
        lines.append(Line(f"W02_{index}_ridge", "W02_extension", b,
                          (x_m, b[1] + ridge_m * uy, b[2] + ridge_m * uz)))
    joints = []
    brace_columns = {"side_left": ("front_left", "rear_left"),
                     "side_right": ("front_right", "rear_right"),
                     "rear": ("rear_left", "rear_right")}
    for name, pair in braces.items():
        a, b = map(_point, pair)
        lines.append(Line(f"P7_{name}", "P7", a, b))
        joints.extend(((f"C02_P7_{name}_1", a), (f"C02_P7_{name}_2", b)))
        if name not in brace_columns:
            raise ValueError(f"unknown brace topology: {name}")
        def matches_column(point, column_name):
            column = columns[column_name]
            base, top = _point(column["base_m"]), _point(column["top_m"])
            return (all(math.isclose(point[i], base[i], rel_tol=0, abs_tol=tolerance_m)
                        for i in (0, 1))
                    and base[2] - tolerance_m <= point[2] <= top[2] + tolerance_m)

        first, second = brace_columns[name]
        candidates = [(first, second), (second, first)]
        matches = [pairing for pairing in candidates
                   if all(matches_column(point, column)
                          for point, column in zip((a, b), pairing))]
        if len(matches) != 1:
            raise ValueError(f"brace {name} endpoints must match distinct columns within their heights")
        for index, (point, column) in enumerate(zip((a, b), matches[0]), 1):
            part = "P1" if column.startswith("front_") else "P2"
            hardware.append(Hardware(f"C02_P7_{name}_{index}?", "C02", f"P7_{name}",
                                     f"{part}_{column}", point))
    anchor_points = []
    for name, value in anchors.items():
        anchor = _point(value)
        anchor_points.append((name, anchor))
        lines.append(Line(f"WIRE_{name}", "wire", _point(columns[name]["top_m"]), anchor))
    for name, first, second in (("FL_RR", "front_left", "rear_right"),
                                ("FR_RL", "front_right", "rear_left")):
        lines.append(Line(f"VIRTUAL_{name}", "virtual", _point(columns[first]["top_m"]),
                          _point(columns[second]["top_m"])))
    if materials is None:
        materials = load_materials()
    if spf is None:
        with (ROOT / "params" / "phase1_provisional.yaml").open(encoding="utf-8") as stream:
            spf = yaml.safe_load(stream)["spf"]
    try:
        dimensions_mm = (materials.materials[s.base_frame["material"]].circular_diameter_mm,
                         spf["width_mm"], spf["height_mm"])
        dimensions_m = tuple(float(value) / 1000 for value in dimensions_mm)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing or invalid section dimensions") from exc
    if not all(math.isfinite(value) and value > 0 for value in dimensions_m):
        raise ValueError("section dimensions must be finite and positive")
    roof_width_m = float(s.overall_width_mm) / 1000
    if not math.isfinite(roof_width_m) or roof_width_m <= 0:
        raise ValueError("roof width must be finite and positive")
    center_x_m = (p3_lines[0].start_m[0] + p3_lines[0].end_m[0]) / 2
    # Surface follows the assumed W02 top, not an invented board thickness.
    sign = 1 if uy >= 0 else -1
    normal_y, normal_z = -uz * sign, uy * sign
    half_height_m = dimensions_m[2] / 2
    eave_yz = (front[1] - eave_m * uy + half_height_m * normal_y,
               front[2] - eave_m * uz + half_height_m * normal_z)
    ridge_yz = (rear[1] + ridge_m * uy + half_height_m * normal_y,
                rear[2] + ridge_m * uz + half_height_m * normal_z)
    left_x_m, right_x_m = center_x_m - roof_width_m / 2, center_x_m + roof_width_m / 2
    surface = ((left_x_m, *eave_yz), (right_x_m, *eave_yz),
               (right_x_m, *ridge_yz), (left_x_m, *ridge_yz))
    return DrawingGeometry(tuple(lines), tuple(anchor_points), tuple(joints),
                           tuple(feet), tuple(connections), s.p3_length_mm / 1000,
                           s.purlin_load_span_mm / 1000, s.purlin_span_mm / 1000,
                           eave_m, ridge_m, *dimensions_m, surface, roof_width_m,
                           tuple(hardware))


STYLES = {
    "P1": ("#1b4f72", "-"), "P2": ("#1b4f72", "-"),
    "P3": ("#1b4f72", "-"), "P7": ("#b23a20", "-"),
    "W02": ("#24704a", "-"), "W02_extension": ("#24704a", "--"),
    "wire": ("#9352a0", ":"), "virtual": ("#888888", "--"),
}


def _coordinate_text(point: Point) -> str:
    return f"({point[0] * 1000:.1f}, {point[1] * 1000:.1f}, GL {point[2] * 1000:.1f})"


HARDWARE_STYLES = {"C01": ("D", "#004e9a"), "C02": ("o", "#b23a20"),
                   "TC01": ("^", "#a15c00")}


def _markers(geometry: DrawingGeometry):
    return [
        *((name, point, "s", "#1b4f72") for name, point in geometry.feet),
        *((f"B04?_{name}", point, "x", "#9352a0") for name, point in geometry.anchors),
        *((f"{name}?", point, *HARDWARE_STYLES["C02"])
          for name, point in geometry.brace_joints),
        *((name, point, *HARDWARE_STYLES["C01" if name.startswith("C01") else "TC01"])
          for name, point in geometry.connection_estimates),
    ]


def _overlap_coordinate_mm(value_m: float) -> str:
    """Format a model coordinate more finely than the coincidence tolerance."""
    text = f"{value_m * 1000:.9f}".rstrip("0").rstrip(".")
    return text if "." in text else f"{text}.0"


def _hardware_overlaps(geometry: DrawingGeometry, view: str):
    """Return maximal pairwise-coincident groups; tolerance is per coordinate in metres."""
    records = geometry.hardware
    points = [record.point_m if view == "3d" else project_point(record.point_m, view)
              for record in records]
    neighbors = [set() for _ in records]
    for i, first in enumerate(points):
        for j in range(i + 1, len(points)):
            if all(math.isclose(a, b, rel_tol=0, abs_tol=COORDINATE_TOLERANCE_M)
                   for a, b in zip(first, points[j])):
                neighbors[i].add(j)
                neighbors[j].add(i)
    groups = []

    def visit(group, candidates, excluded):
        if not candidates and not excluded:
            if len(group) > 1:
                groups.append(sorted(group))
            return
        pivot = max(candidates | excluded, key=lambda i: len(candidates & neighbors[i]))
        for index in sorted(candidates - neighbors[pivot]):
            visit(group | {index}, candidates & neighbors[index], excluded & neighbors[index])
            candidates.remove(index)
            excluded.add(index)

    visit(set(), set(range(len(records))), set())
    groups.sort()
    return [(points[group[0]], tuple(records[i].id for i in group)) for group in groups]


def _label_groups(geometry: DrawingGeometry, view: str):
    """Group coincident projected markers and member midpoints into one reference."""
    grouped = {}
    for name, point, _, _ in _markers(geometry):
        grouped.setdefault(project_point(point, view), []).append(name)
    for line in geometry.lines:
        if line.kind in {"P1", "P2", "P3", "P7", "W02", "wire"}:
            midpoint = tuple((a + b) / 2 for a, b in zip(line.start_m, line.end_m))
            name = f"B03?/{line.id}" if line.kind == "wire" else line.id
            grouped.setdefault(project_point(midpoint, view), []).append(name)
    return [(f"R{index}", xy, tuple(names))
            for index, (xy, names) in enumerate(grouped.items(), 1)]


def _notes(geometry: DrawingGeometry, view: str | None = None) -> str:
    lines = geometry.lines
    w02 = next(line for line in lines if line.kind == "W02")
    total_m = w02.length_m + geometry.eave_overhang_m + geometry.ridge_overhang_m
    rows = ["PROVISIONAL SCHEMATIC - NOT FOR CONSTRUCTION,",
            "ORDERING OR SAFETY DECISIONS",
            "Coordinates: X, Y, GL in mm; all positions assumed, not surveyed."]
    for line in lines:
        if line.kind in {"P1", "P2"}:
            height_m = line.end_m[2] - line.start_m[2]
            rows.append(f"{line.id}: height {height_m * 1000:.1f} mm; "
                        f"member length {line.length_m * 1000:.1f} mm; "
                        f"top GL {line.end_m[2] * 1000:.1f} mm")
        elif line.kind == "P7":
            rows.append(f"{line.id}: joint distance {line.length_m * 1000:.1f} mm; "
                        f"GL {line.start_m[2] * 1000:.1f} / {line.end_m[2] * 1000:.1f}")
    rows.extend([
        "P1/P2 heights omit base and joint corrections.",
        f"P3 nominal cut input p3_length_mm: {geometry.p3_cut_length_m * 1000:.1f} mm.",
        "P7 lengths are assumed joint-to-joint; NOT cut lengths.",
        f"W02 support geometry {w02.length_m * 1000:.2f} mm; "
        f"purlin_span_mm {geometry.specified_span_m * 1000:.1f} mm.",
        f"W02 reference length purlin_load_span_mm {geometry.cut_length_m * 1000:.1f} mm;",
        "used as nominal cut reference only; actual cut length unverified.",
        f"Assumed eave/ridge extensions {geometry.eave_overhang_m * 1000:.1f} / "
        f"{geometry.ridge_overhang_m * 1000:.1f} mm along slope.",
        f"Assumed end-to-end {total_m * 1000:.2f} mm; minus cut reference "
        f"{(total_m - geometry.cut_length_m) * 1000:+.2f} mm.",
        "Dashed W02 ends are assumptions, NOT verified cut endpoints.",
        "B01/B04 IDs below are schematic mappings, not confirmed hardware:",
    ])
    if geometry.roof_surface_m:
        rows.extend([
            f"Virtual roof deck surface width: overall_width_mm {geometry.roof_width_m * 1000:.1f} mm;",
            "centered on front P3 midpoint in X; side edges assumed.",
            "Eave/ridge edges follow assumed W02 ends, offset to W02 top normal to slope.",
            "Surface only, no thickness, seams or fasteners; NOT evidence of plywood",
            "stiffness or fastening. Actual edges and construction unverified.",
        ])
        rows.extend(f"Roof surface corner {index}: {_coordinate_text(point)}"
                    for index, point in enumerate(geometry.roof_surface_m, 1))
    for line in lines:
        if line.kind == "W02_extension":
            endpoint = line.start_m if line.id.endswith("_eave") else line.end_m
            rows.append(f"{line.id} end: {_coordinate_text(endpoint)}")
    rows.extend(f"{name}: {_coordinate_text(point)}" for name, point in geometry.feet)
    rows.extend(f"B04_{name}: {_coordinate_text(point)}" for name, point in geometry.anchors)
    rows.append("B04? marker IDs correspond to the B04 IDs above; positions unverified.")
    rows.append("B03?/WIRE reference IDs correspond to WIRE member endpoints below.")
    rows.append("C02? estimated hardware at P7 model endpoints (not verified):")
    rows.extend(f"{name}?: {_coordinate_text(point)}" for name, point in geometry.brace_joints)
    rows.extend([
        "C01? / TC01? markers: estimated at model connection points;",
        "physical hardware locations and actual quantities unverified.",
        "B03 dotted WIRE lines: assumed top-to-anchor, not verified B03 routing,",
        "length, quantity or hardware. B04 x: hypothetical, not field positions.",
        "Grey dashed roof diagonals: virtual analysis elements, NOT physical members.",
        "Centerlines are model axes; colored outlines are assumed physical envelopes.",
        f"Pipe outside diameter {geometry.pipe_diameter_m * 1000:.2f} mm; "
        f"provisional SPF width/height {geometry.spf_width_m * 1000:.2f} / "
        f"{geometry.spf_height_m * 1000:.2f} mm.",
        "W02 width along X, height normal to its slope: assumed orientation.",
        "No analysis; actual ends, interference and joint offsets unverified.",
    ])
    rows.extend([
        "Hardware inventory: user-supplied type mapping; each record is one item.",
        "C01: orthogonal clamp; C02: swivel clamp; TC01: fixed rafter clamp.",
        "NOT actual hardware shapes or installation details; No analysis.",
        "Unverified: dimensions, eccentricity, actual locations, interference and performance.",
        "Coincident model points remain separate records; physical quantities unverified.",
        "Overlap coordinates are approximate model representatives, not surveyed accuracy.",
        f"Grouping tolerance: {COORDINATE_TOLERANCE_M * 1000:g} mm per coordinate; "
        "group members may differ.",
    ])
    for kind in HARDWARE_STYLES:
        rows.append(f"{kind}: {sum(record.kind == kind for record in geometry.hardware)}")
    rows.extend(f"{record.id}: {record.kind}; {record.source} -> {record.target}; "
                f"{_coordinate_text(record.point_m)}" for record in geometry.hardware)
    for overlap_view in ("front", "side", "plan", "3d"):
        rows.append(f"{overlap_view.upper()} hardware overlaps (mm; projected except 3D):")
        for point, ids in _hardware_overlaps(geometry, overlap_view):
            coordinates = ", ".join(_overlap_coordinate_mm(value) for value in point)
            rows.append(f"({coordinates}): {', '.join(ids)}")
    rows.append("Connection estimate coordinates (mm; hardware unverified):")
    rows.extend(f"{name}: {_coordinate_text(point)}"
                for name, point in geometry.connection_estimates)
    rows.append("Member endpoints (mm; centerlines, including assumed/virtual lines):")
    for line in lines:
        rows.append(f"{line.id} start: {_coordinate_text(line.start_m)}")
        rows.append(f"{line.id} end: {_coordinate_text(line.end_m)}")
    if view in {"front", "side", "plan"}:
        rows.append("View references (some omitted from drawing to avoid overlap):")
        for label, _, names in _label_groups(geometry, view):
            rows.extend(f"{label}: {name}" for name in names)
    elif view == "3d":
        rows.append("3D labels omitted for clarity; see IDs and coordinates above.")
    return "\n".join(rows)


def _figure_notes(view: str) -> str:
    references = ("3D labels omitted for clarity." if view == "3d" else
                  "R labels: see this view's reference\nlist in phase1_details.txt / .pdf.\n"
                  "Some labels omitted to avoid overlap.")
    return "\n".join([
        "PROVISIONAL SCHEMATIC",
        "NOT FOR CONSTRUCTION, ORDERING",
        "OR SAFETY DECISIONS",
        "",
        "All positions assumed, not surveyed.",
        "Centerlines: model axes; outlines:",
        "assumed physical envelopes, not joints.",
        "W02 width X, height slope-normal:",
        "assumed orientation; SPF provisional.",
        "No analysis; ends, interference and",
        "joint offsets unverified.",
        "P1/P2 heights omit joint corrections.",
        "P7 distances are NOT cut lengths.",
        "W02 ends and cut length unverified.",
        "B01/B04 mappings unconfirmed.",
        "B03 routing, length and quantity",
        "unverified; B04 positions hypothetical.",
        "C01/C02/TC01: schematic symbols;",
        "NOT actual hardware or installation.",
        "Symbols may overlap in this view;",
        "separate records: see details.",
        "Dimensions, eccentricity, locations,",
        "interference and performance unverified.",
        "Grey diagonals: virtual, not physical.",
        *(["Matplotlib 3D depth is approximate;",
           "exact occlusion of intersecting objects",
           "is not guaranteed."] if view == "3d" else []),
        *( ["Blue: virtual roof deck surface.",
            "Width: overall_width_mm, centered on",
            "front P3 midpoint; side edges assumed.",
            "Eave/ridge: assumed W02 ends at top.",
            "Surface only; NOT evidence of plywood",
            "stiffness or fastening; no thickness."] if view in {"plan", "3d"} else [] ),
        "",
        references,
        "Full coordinates and assumptions:",
        "phase1_details.txt / .pdf",
    ])


def _details_text(geometry: DrawingGeometry) -> str:
    sections = [_notes(geometry)]
    for view in ("front", "side", "plan"):
        rows = [f"{view.upper()} VIEW REFERENCES (R numbers are view-specific):"]
        for label, _, names in _label_groups(geometry, view):
            rows.extend(f"{label}: {name}" for name in names)
        sections.append("\n".join(rows))
    sections.append("3D labels omitted for clarity; use member and marker coordinates above.")
    return "\n\n".join(sections) + "\n"


def _details_pages(text: str) -> list[list[str]]:
    """Wrap long lines without discarding characters, then paginate at a fixed size."""
    rows = []
    for line in text.splitlines():
        rows.extend(textwrap.wrap(line, width=90, replace_whitespace=False,
                                  drop_whitespace=False) or [""])
    return [rows[index:index + 42] for index in range(0, len(rows), 42)] or [[]]


def _write_details(geometry: DrawingGeometry, output_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    text = _details_text(geometry)
    (output_dir / "phase1_details.txt").write_text(text, encoding="utf-8")
    pages = _details_pages(text)
    with PdfPages(output_dir / "phase1_details.pdf") as pdf:
        for index, rows in enumerate(pages, 1):
            fig = plt.figure(figsize=(11.69, 8.27))
            try:
                fig.text(0.04, 0.97, f"PHASE 1 DETAILS | {index} / {len(pages)}",
                         va="top", family="DejaVu Sans Mono", fontsize=10)
                for row_index, row in enumerate(rows):
                    fig.text(0.04, 0.93 - row_index * 0.021, row, va="top",
                             family="DejaVu Sans Mono", fontsize=9)
                pdf.savefig(fig)
            finally:
                plt.close(fig)


def _place_labels(fig, ax, geometry: DrawingGeometry, view: str) -> None:
    """Place short references without overlapping labels or connection markers."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = []
    marker_boxes = []
    for _, point, _, _ in _markers(geometry):
        x, y = ax.transData.transform(project_point(point, view))
        radius = 5 * fig.dpi / 72
        marker_boxes.append(Bbox.from_extents(x - radius, y - radius, x + radius, y + radius))
    offsets = [(6, 6), (-6, 6), (6, -6), (-6, -6),
               (14, 6), (-14, 6), (14, -6), (-14, -6)]
    for label, xy, _ in _label_groups(geometry, view):
        for dx, dy in offsets:
            text = ax.annotate(label, xy, xytext=(dx, dy), textcoords="offset points",
                               ha="left" if dx > 0 else "right",
                               va="bottom" if dy > 0 else "top", fontsize=6,
                               bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none",
                                     "pad": 0.5})
            box = text.get_window_extent(renderer).expanded(1.1, 1.2)
            if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in occupied + marker_boxes)):
                occupied.append(box)
                break
            text.remove()


def _cross(a: Point, b: Point) -> Point:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _member_vertices(line: Line, geometry: DrawingGeometry) -> tuple[Point, ...]:
    """Two end rings; W02 width X, height perpendicular to slope in YZ."""
    length_m = line.length_m
    if length_m == 0 or line.kind not in {"P1", "P2", "P3", "P7", "W02", "W02_extension"}:
        return ()
    axis = tuple((b - a) / length_m for a, b in zip(line.start_m, line.end_m))
    if line.kind.startswith("W02"):
        width = (1.0, 0.0, 0.0)
        height = _cross(axis, width)
        offsets = [tuple(sw * geometry.spf_width_m / 2 * width[i]
                         + sh * geometry.spf_height_m / 2 * height[i] for i in range(3))
                   for sw, sh in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    else:
        reference = min(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                        key=lambda v: abs(sum(a * b for a, b in zip(axis, v))))
        dot = sum(a * b for a, b in zip(axis, reference))
        raw = tuple(reference[i] - dot * axis[i] for i in range(3))
        norm = math.sqrt(sum(v * v for v in raw))
        u = tuple(v / norm for v in raw)
        v = _cross(axis, u)
        radius_m = geometry.pipe_diameter_m / 2
        offsets = [tuple(radius_m * (math.cos(t) * u[i] + math.sin(t) * v[i])
                         for i in range(3)) for t in (2 * math.pi * j / 48 for j in range(48))]
    return tuple(tuple(point[i] + offset[i] for i in range(3))
                 for point in (line.start_m, line.end_m) for offset in offsets)


def _projected_outline(vertices: tuple[Point, ...], view: str):
    """Convex hull of projected end rings (including end-on views)."""
    points = sorted(set(project_point(point, view) for point in vertices))
    if len(points) < 3:
        return points

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(items):
        hull = []
        for point in items:
            while len(hull) >= 2 and turn(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
        return hull

    return half(points)[:-1] + half(reversed(points))[:-1]


def _draw_envelope(ax, line: Line, geometry: DrawingGeometry, view: str):
    from matplotlib.patches import Polygon

    vertices = _member_vertices(line, geometry)
    if not vertices:
        return
    color, style = STYLES[line.kind]
    extension = line.kind == "W02_extension"
    if view != "3d":
        ax.add_patch(Polygon(_projected_outline(vertices, view), closed=True,
                             facecolor=color, edgecolor=color, alpha=0.18 if extension else 0.3,
                             linestyle=style, linewidth=0.8, zorder=1))
        return

    from mpl_toolkits.mplot3d import proj3d

    class Face3D(Polygon):
        def __init__(self, points):
            self.points_3d = points
            super().__init__([(0, 0)] * len(points), closed=True, facecolor=color,
                             edgecolor=color, linewidth=0.25, linestyle=style,
                             alpha=0.12 if extension else 0.25)

        def do_3d_projection(self):
            xs, ys, zs = proj3d.proj_transform(*zip(*self.points_3d), ax.get_proj())
            self.set_xy(list(zip(xs, ys)))
            return min(zs)

    n = len(vertices) // 2
    faces = [vertices[:n], vertices[n:]]
    faces += [(vertices[i], vertices[(i + 1) % n], vertices[(i + 1) % n + n],
               vertices[i + n]) for i in range(n)]
    for face in faces:
        ax.add_patch(Face3D(face))
    ax.auto_scale_xyz(*zip(*vertices), had_data=True)


def _enable_3d_depth_order(ax) -> None:
    """Approximate painter ordering of whole 3D artists, including lines.

    This cannot correctly resolve intersecting objects or overlapping depth ranges.
    Recalculate on every draw so rotations and changes to limits are reflected.
    """
    if getattr(ax, "_roof_depth_order_enabled", False):
        return
    from mpl_toolkits.mplot3d import proj3d

    original_draw = ax.draw

    def draw(renderer):
        ax.apply_aspect()
        ax.M = ax.get_proj()
        artists = [*ax.lines, *ax.patches, *ax.collections]
        artists.extend(artist for artist in ax.artists
                       if artist.get_gid() == "roof_surface")
        depths = []
        for artist in artists:
            if not artist.get_visible():
                continue
            if hasattr(artist, "get_data_3d"):
                coordinates = artist.get_data_3d()
                if not len(coordinates[0]):
                    continue
                _, _, zs = proj3d.proj_transform(*coordinates, ax.M)
                depth = sum(zs) / len(zs)
            elif hasattr(artist, "do_3d_projection"):
                depth = artist.do_3d_projection()
            else:
                continue
            depths.append((depth, artist))
        previous = [(artist, artist.get_zorder()) for _, artist in depths]
        computed_zorder = ax.computed_zorder
        try:
            ax.computed_zorder = False
            for index, (_, artist) in enumerate(sorted(depths, key=lambda item: item[0],
                                                       reverse=True)):
                artist.set_zorder(2.5 + index / (len(depths) + 1))
            original_draw(renderer)
        finally:
            ax.computed_zorder = computed_zorder
            for artist, zorder in previous:
                artist.set_zorder(zorder)

    ax.draw = draw
    ax._roof_depth_order_enabled = True


def _draw_roof_surface(ax, vertices: tuple[Point, ...], view: str) -> None:
    from matplotlib.patches import Polygon

    if not vertices or view not in {"plan", "3d"}:
        return
    if view == "plan":
        surface = Polygon([project_point(point, view) for point in vertices], closed=True,
                          facecolor="#4f9cc4", edgecolor="#34789d", alpha=0.2,
                          linewidth=0.8, zorder=0.5)
        ax.add_patch(surface)
    else:
        from matplotlib.artist import Artist
        from mpl_toolkits.mplot3d import proj3d

        class SurfaceArtist(Artist):
            def do_3d_projection(self):
                _, _, zs = proj3d.proj_transform(*zip(*self.vertices_m), ax.M)
                return sum(zs) / len(zs)

            def draw(self, renderer):
                if not self.get_visible():
                    return
                xs, ys, _ = proj3d.proj_transform(*zip(*self.vertices_m), ax.get_proj())
                polygon = Polygon(list(zip(xs, ys)), closed=True, facecolor="#4f9cc4",
                                  edgecolor="#34789d", alpha=self.get_alpha(), linewidth=0.8,
                                  transform=ax.transData)
                polygon.set_clip_box(ax.bbox)
                polygon.draw(renderer)

        surface = SurfaceArtist()
        surface.vertices_m = vertices
        surface.set_alpha(0.2)
        ax.add_artist(surface)
        _enable_3d_depth_order(ax)
        ax.auto_scale_xyz(*zip(*vertices), had_data=True)
    surface.vertices_m = vertices
    surface.set_gid("roof_surface")


def make_figure(geometry: DrawingGeometry, view: str):
    """Render a single view using an ASCII-only font and explicit assumptions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if view not in {"front", "side", "plan", "3d"}:
        raise ValueError("view must be front, side, plan or 3d")
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(1, 2, width_ratios=(2.4, 1), wspace=0.12,
                            left=0.06, right=0.98, bottom=0.09, top=0.84)
    ax = fig.add_subplot(grid[0], projection="3d" if view == "3d" else None)
    info = fig.add_subplot(grid[1])
    info.axis("off")
    info.text(0, 1, _figure_notes(view), transform=info.transAxes, va="top",
              family="DejaVu Sans Mono", fontsize=9, linespacing=1.3)
    _draw_roof_surface(ax, geometry.roof_surface_m, view)
    for line in geometry.lines:
        _draw_envelope(ax, line, geometry, view)
        color, style = STYLES[line.kind]
        if view == "3d":
            ax.plot(*zip(line.start_m, line.end_m), color=color, linestyle=style,
                    linewidth=1.5)
        else:
            a, b = project_point(line.start_m, view), project_point(line.end_m, view)
            ax.plot((a[0], b[0]), (a[1], b[1]), color=color, linestyle=style,
                    linewidth=1.5)
    hardware_ids = {record.id for record in geometry.hardware}
    for name, point, marker, color in _markers(geometry):
        is_hardware = name in hardware_ids
        size = {"D": 90, "o": 55, "^": 140}.get(marker, 24) if is_hardware else 24
        options = ({"facecolors": "none", "edgecolors": color, "linewidths": 1.4}
                   if is_hardware else {"color": color})
        if view == "3d":
            artist = ax.scatter(*point, marker=marker, s=size, **options)
        else:
            x, y = project_point(point, view)
            artist = ax.scatter(x, y, marker=marker, s=size, zorder=4, **options)
        if is_hardware:
            artist.set_gid(name)
    labels = {"front": ("X (m)", "Z / GL (m)"), "side": ("Y (m)", "Z / GL (m)"),
              "plan": ("X (m)", "Y (m)")}
    if view == "3d":
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z / GL (m)")
        limits = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
        ax.set_box_aspect(tuple(abs(high - low) for low, high in limits))
    else:
        ax.set_xlabel(labels[view][0])
        ax.set_ylabel(labels[view][1])
        ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_title(f"{view.upper()} | solid: members; dashed green: assumed W02 ends\n"
                 "red: P7   purple: wire / peg?   grey: virtual\n"
                 "square: B01   x: B04?   diamond: C01 orthogonal   "
                 "circle: C02 swivel   triangle: TC01 fixed")
    fig.suptitle("INPUT GEOMETRY ONLY - PROVISIONAL - NOT A DESIGN DRAWING", fontsize=13)
    if geometry.roof_surface_m and view in {"plan", "3d"}:
        fig.text(0.68, 0.86, f"Roof width: {geometry.roof_width_m:.3f} m (input)",
                 fontsize=9)
    if view != "3d":
        _place_labels(fig, ax, geometry, view)
    return fig


def export_drawings(geometry: DrawingGeometry, output_dir: Path, dpi: int = 300) -> None:
    """Write four PNG/PDF view pairs and a complete text/PDF inventory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if dpi < 1:
        raise ValueError("dpi must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for view in ("front", "side", "plan", "3d"):
        fig = make_figure(geometry, view)
        try:
            for suffix in ("png", "pdf"):
                fig.savefig(output_dir / f"phase1_{view}.{suffix}", dpi=dpi)
        finally:
            plt.close(fig)
    _write_details(geometry, output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    from phase1.provisional import provisional_geometry

    spec = load_project_spec()
    with (ROOT / "params" / "phase1_provisional.yaml").open(encoding="utf-8") as stream:
        bracing = yaml.safe_load(stream)["bracing"]
    geometry = build_geometry(spec, provisional_geometry(spec.structure, bracing))
    export_drawings(geometry, args.output_dir, args.dpi)
    print("Provisional diagrams only; not for construction, ordering or safety decisions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
