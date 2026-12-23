"""Input-only provisional geometry drawings; not for construction or safety decisions."""
from __future__ import annotations

import argparse
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

import yaml

from params.schema import load_project_spec

ROOT = Path(__file__).resolve().parent.parent
Point = tuple[float, float, float]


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


def build_geometry(spec, provisional_geometry: dict) -> DrawingGeometry:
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
    # Absolute tolerance in metres for floating-point coordinate conversions only.
    tolerance_m = 1e-9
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
        lines.append(Line(f"P3_{end}", "P3", (origin_x_m, left[1], left[2]),
                          (origin_x_m + p3_length_m, left[1], left[2])))
    front = _point(columns["front_left"]["top_m"])
    rear = _point(columns["rear_left"]["top_m"])
    dy_m, dz_m = rear[1] - front[1], rear[2] - front[2]
    span_m = math.hypot(dy_m, dz_m)
    if span_m == 0:
        raise ValueError("W02 support nodes must be distinct")
    uy, uz = dy_m / span_m, dz_m / span_m
    eave_m = s.purlin_eave_overhang_mm / 1000
    ridge_m = s.purlin_ridge_overhang_mm / 1000
    for index, x_mm in enumerate(s.purlin_locations_x_mm, 1):
        x_m = x_mm / 1000
        a = (x_m, front[1], front[2])
        b = (x_m, rear[1], rear[2])
        connections.extend(((f"TC01?_W02_{index}_front", a),
                            (f"TC01?_W02_{index}_rear", b)))
        lines.append(Line(f"W02_{index}_support", "W02", a, b))
        lines.append(Line(f"W02_{index}_eave", "W02_extension",
                          (x_m, a[1] - eave_m * uy, a[2] - eave_m * uz), a))
        lines.append(Line(f"W02_{index}_ridge", "W02_extension", b,
                          (x_m, b[1] + ridge_m * uy, b[2] + ridge_m * uz)))
    joints = []
    for name, pair in braces.items():
        a, b = map(_point, pair)
        lines.append(Line(f"P7_{name}", "P7", a, b))
        joints.extend(((f"C02_P7_{name}_1", a), (f"C02_P7_{name}_2", b)))
    anchor_points = []
    for name, value in anchors.items():
        anchor = _point(value)
        anchor_points.append((name, anchor))
        lines.append(Line(f"WIRE_{name}", "wire", _point(columns[name]["top_m"]), anchor))
    for name, first, second in (("FL_RR", "front_left", "rear_right"),
                                ("FR_RL", "front_right", "rear_left")):
        lines.append(Line(f"VIRTUAL_{name}", "virtual", _point(columns[first]["top_m"]),
                          _point(columns[second]["top_m"])))
    return DrawingGeometry(tuple(lines), tuple(anchor_points), tuple(joints),
                           tuple(feet), tuple(connections), s.p3_length_mm / 1000,
                           s.purlin_load_span_mm / 1000, s.purlin_span_mm / 1000,
                           eave_m, ridge_m)


STYLES = {
    "P1": ("#1b4f72", "-"), "P2": ("#1b4f72", "-"),
    "P3": ("#1b4f72", "-"), "P7": ("#b23a20", "-"),
    "W02": ("#24704a", "-"), "W02_extension": ("#24704a", "--"),
    "wire": ("#9352a0", ":"), "virtual": ("#888888", "--"),
}


def _coordinate_text(point: Point) -> str:
    return f"({point[0] * 1000:.1f}, {point[1] * 1000:.1f}, GL {point[2] * 1000:.1f})"


def _markers(geometry: DrawingGeometry):
    return [
        *((name, point, "s", "#1b4f72") for name, point in geometry.feet),
        *((f"B04?_{name}", point, "x", "#9352a0") for name, point in geometry.anchors),
        *((f"{name}?", point, "o", "#b23a20") for name, point in geometry.brace_joints),
        *((name, point, "^", "#a15c00") for name, point in geometry.connection_estimates),
    ]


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
        "physical hardware locations, types and quantities unverified.",
        "B03 dotted WIRE lines: assumed top-to-anchor, not verified B03 routing,",
        "length, quantity or hardware. B04 x: hypothetical, not field positions.",
        "Grey dashed roof diagonals: virtual analysis elements, NOT physical members.",
        "Centerlines only; joint offsets and actual dimensions unverified.",
    ])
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
        "Centerlines; joint offsets unverified.",
        "P1/P2 heights omit joint corrections.",
        "P7 distances are NOT cut lengths.",
        "W02 ends and cut length unverified.",
        "B01/B04 mappings unconfirmed.",
        "B03 routing, length and quantity",
        "unverified; B04 positions hypothetical.",
        "C01?/C02?/TC01? are estimates;",
        "hardware and locations unverified.",
        "Grey diagonals: virtual, not physical.",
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
    for line in geometry.lines:
        color, style = STYLES[line.kind]
        if view == "3d":
            ax.plot(*zip(line.start_m, line.end_m), color=color, linestyle=style,
                    linewidth=1.5)
        else:
            a, b = project_point(line.start_m, view), project_point(line.end_m, view)
            ax.plot((a[0], b[0]), (a[1], b[1]), color=color, linestyle=style,
                    linewidth=1.5)
    for _, point, marker, color in _markers(geometry):
        if view == "3d":
            ax.scatter(*point, marker=marker, s=24, color=color)
        else:
            x, y = project_point(point, view)
            ax.scatter(x, y, marker=marker, s=24, color=color, zorder=4)
    labels = {"front": ("X (m)", "Z / GL (m)"), "side": ("Y (m)", "Z / GL (m)"),
              "plan": ("X (m)", "Y (m)")}
    if view == "3d":
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z / GL (m)")
        points = [p for line in geometry.lines for p in (line.start_m, line.end_m)]
        extents = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
        ax.set_box_aspect(tuple(max(v, 0.01) for v in extents))
    else:
        ax.set_xlabel(labels[view][0])
        ax.set_ylabel(labels[view][1])
        ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_title(f"{view.upper()} | solid: members; dashed green: assumed W02 ends\n"
                 "red: P7 / C02?   purple: wire / peg?   grey: virtual\n"
                 "square: B01   x: B04?   circle: C02?   triangle: C01? / TC01?")
    fig.suptitle("INPUT GEOMETRY ONLY - PROVISIONAL - NOT A DESIGN DRAWING", fontsize=13)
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
