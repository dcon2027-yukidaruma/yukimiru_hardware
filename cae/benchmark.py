"""CAEソルバーの解析解ベンチマークと性能計測。"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from cae.models import (
    BeamElement,
    BoundaryCondition,
    DistributedLoad,
    FrameModel,
    Material,
    NodalLoad,
    Node,
    Section,
)
from cae.solver import solve_frame

E_STEEL = 2.0e11
G_STEEL = 7.92e10


def _steel() -> Material:
    return Material(id="steel", youngs_modulus_pa=E_STEEL, shear_modulus_pa=G_STEEL)


def _rect_section() -> Section:
    b = 0.10
    h = 0.20
    area = b * h
    iy = (b * h**3) / 12.0
    iz = (h * b**3) / 12.0
    j = (b * h * (b**2 + h**2)) / 12.0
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


def _node(id_: str, coords: np.ndarray) -> Node:
    return Node(id=id_, x_m=float(coords[0]), y_m=float(coords[1]), z_m=float(coords[2]))


def _clamped_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True, rx=True, ry=True, rz=True)


def _pinned_bc(node_id: str) -> BoundaryCondition:
    return BoundaryCondition(node_id=node_id, ux=True, uy=True, uz=True)


def _build_cantilever(length_m: float, num_elements: int, direction: np.ndarray, section: Section) -> FrameModel:
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    mat = _steel()
    nodes = [_node(f"n{i}", length_m * i / num_elements * direction) for i in range(num_elements + 1)]
    elements = [
        BeamElement(
            id=f"b{i}",
            node_i_id=f"n{i}",
            node_j_id=f"n{i+1}",
            material=mat,
            section=section,
        )
        for i in range(num_elements)
    ]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("n0")])


def _build_simply_supported(length_m: float, num_elements: int, section: Section) -> FrameModel:
    mat = _steel()
    nodes = [_node(f"n{i}", np.array([length_m * i / num_elements, 0.0, 0.0])) for i in range(num_elements + 1)]
    elements = [
        BeamElement(id=f"b{i}", node_i_id=f"n{i}", node_j_id=f"n{i+1}", material=mat, section=section)
        for i in range(num_elements)
    ]
    bcs = [
        BoundaryCondition(node_id="n0", ux=True, uy=True, uz=True, rx=True),
        _pinned_bc(f"n{num_elements}"),
    ]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)


def _build_axial_bar(length_m: float, section: Section) -> FrameModel:
    mat = _steel()
    nodes = [_node("a", np.zeros(3)), _node("b", np.array([length_m, 0.0, 0.0]))]
    elements = [BeamElement(id="bar", node_i_id="a", node_j_id="b", material=mat, section=section)]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=[_clamped_bc("a")])


def _build_3d_grid(nx: int, ny: int, nz: int, section: Section) -> FrameModel:
    """nx×ny×nz の立方体格子フレームを生成する。"""
    mat = _steel()
    size_x = 1.0
    size_y = 1.0
    size_z = max(1.0, nz * 0.5)
    dx = size_x / nx if nx > 0 else 0.0
    dy = size_y / ny if ny > 0 else 0.0
    dz = size_z / nz if nz > 0 else 0.0

    nodes: list[Node] = []
    node_id = {}
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                nid = f"n{i}_{j}_{k}"
                node_id[(i, j, k)] = nid
                nodes.append(_node(nid, np.array([i * dx, j * dy, k * dz])))

    elements: list[BeamElement] = []
    elem_idx = 0
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx):
                elements.append(
                    BeamElement(
                        id=f"e{elem_idx}",
                        node_i_id=node_id[(i, j, k)],
                        node_j_id=node_id[(i + 1, j, k)],
                        material=mat,
                        section=section,
                    )
                )
                elem_idx += 1
    for k in range(nz + 1):
        for j in range(ny):
            for i in range(nx + 1):
                elements.append(
                    BeamElement(
                        id=f"e{elem_idx}",
                        node_i_id=node_id[(i, j, k)],
                        node_j_id=node_id[(i, j + 1, k)],
                        material=mat,
                        section=section,
                    )
                )
                elem_idx += 1
    for k in range(nz):
        for j in range(ny + 1):
            for i in range(nx + 1):
                elements.append(
                    BeamElement(
                        id=f"e{elem_idx}",
                        node_i_id=node_id[(i, j, k)],
                        node_j_id=node_id[(i, j, k + 1)],
                        material=mat,
                        section=section,
                    )
                )
                elem_idx += 1

    bcs = [_clamped_bc(node_id[(i, j, 0)]) for i in range(nx + 1) for j in range(ny + 1)]
    return FrameModel(nodes=nodes, elements=elements, boundary_conditions=bcs)


def _grid_target_to_dims(target_elements: int) -> tuple[int, int, int, int]:
    """目標要素数に近い 1×1×k の3D格子を返す。実際の要素数も返す。"""
    k = max(1, int(round((target_elements - 4) / 8)))
    actual = 8 * k + 4
    return 1, 1, k, actual


@dataclass
class BenchmarkResult:
    name: str
    n_elements: int
    time_median_ms: float
    time_p95_ms: float
    peak_memory_kb: float
    analytic_value: float | None
    computed_value: float | None
    relative_error: float | None
    residual: float
    condition_number: float
    passed: bool
    notes: str = ""


def _measure_time_stats(model: FrameModel, warmup: int = 3, repeats: int = 30) -> tuple[float, float]:
    """solve_frame の実行時間をミリ秒で、中央値と p95 を返す。"""
    for _ in range(warmup):
        solve_frame(model)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        solve_frame(model)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    arr = np.array(times)
    return float(np.median(arr)), float(np.percentile(arr, 95))


def _measure_memory(model: FrameModel) -> float:
    """tracemalloc でピークメモリ使用量を kB で返す。"""
    tracemalloc.start()
    solve_frame(model)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024.0


def _relative_error(actual: float, expected: float) -> float:
    if abs(expected) < 1.0e-18:
        return abs(actual)
    return abs((actual - expected) / expected)


def _hard_fail_checks(model: FrameModel, result) -> dict[str, tuple[bool, str]]:
    """仕様 1.7 の Hard Fail 判定（対称性、残差、力・モーメント釣り合い）。"""
    checks: dict[str, tuple[bool, str]] = {}

    # 対称性
    K = np.array(result.global_stiffness)
    norm_K = float(np.linalg.norm(K, ord=np.inf))
    if norm_K > 0.0:
        sym_err = float(np.linalg.norm(K - K.T, ord=np.inf)) / norm_K
    else:
        sym_err = float(np.linalg.norm(K - K.T, ord=np.inf))
    checks["symmetry"] = (sym_err < 1.0e-12, f"{sym_err:.3e}")

    # 残差
    checks["residual"] = (result.residual < 1.0e-12, f"{result.residual:.3e}")

    # 力・モーメントの釣り合い（外接箱中心を原点）
    from cae.checks import _global_external_force_and_moment

    coords = {n.id: n.coordinates() for n in model.nodes}
    all_coords = np.vstack(list(coords.values()))
    origin = (np.min(all_coords, axis=0) + np.max(all_coords, axis=0)) / 2.0
    bbox_diag = float(np.linalg.norm(np.max(all_coords, axis=0) - np.min(all_coords, axis=0)))
    if bbox_diag < 1.0e-12:
        bbox_diag = 1.0

    ext_force, ext_moment_origin = _global_external_force_and_moment(model)
    ext_moment_center = ext_moment_origin - np.cross(origin, ext_force)

    f_react = np.zeros(3, dtype=float)
    m_react_center = np.zeros(3, dtype=float)
    for bc in model.boundary_conditions:
        r = coords[bc.node_id]
        react = np.array(result.reactions[bc.node_id])
        f_react += react[:3]
        m_react_center += react[3:] + np.cross(r - origin, react[:3])

    f_sum = ext_force + f_react
    m_sum = ext_moment_center + m_react_center

    force_scale = max(1.0, float(np.linalg.norm(ext_force)))
    moment_scale = max(1.0, float(np.linalg.norm(ext_moment_origin)), force_scale * bbox_diag)

    f_ok = float(np.linalg.norm(f_sum)) < 1.0e-10 * force_scale
    m_ok = float(np.linalg.norm(m_sum)) < 1.0e-10 * moment_scale
    checks["force_equilibrium"] = (f_ok, f"{float(np.linalg.norm(f_sum)):.3e}")
    checks["moment_equilibrium"] = (m_ok, f"{float(np.linalg.norm(m_sum)):.3e}")

    return checks


def _run_case(
    name: str,
    model: FrameModel,
    n_elements: int,
    extract: Callable,
    analytic: Callable | None = None,
) -> BenchmarkResult:
    result = solve_frame(model)
    time_median_ms, time_p95_ms = _measure_time_stats(model)
    peak_memory_kb = _measure_memory(model)
    computed = extract(result)
    analytic_value = analytic(result) if analytic else None
    rel_err = None
    if analytic_value is not None:
        rel_err = _relative_error(computed, analytic_value)

    hard = _hard_fail_checks(model, result)
    passed = all(ok for ok, _ in hard.values())
    if rel_err is not None and rel_err >= 1.0e-10:
        passed = False

    failed = [name for name, (ok, _) in hard.items() if not ok]
    notes = f"hard fails: {', '.join(failed)}" if failed else ""

    return BenchmarkResult(
        name=name,
        n_elements=n_elements,
        time_median_ms=time_median_ms,
        time_p95_ms=time_p95_ms,
        peak_memory_kb=peak_memory_kb,
        analytic_value=analytic_value,
        computed_value=computed,
        relative_error=rel_err,
        residual=result.residual,
        condition_number=result.condition_number,
        passed=passed,
        notes=notes,
    )


def run_benchmarks() -> list[BenchmarkResult]:
    sec = _rect_section()
    circ = _circ_section()
    results: list[BenchmarkResult] = []

    L = 2.0
    P = 1000.0
    Iy = sec.moment_of_inertia_y_m4

    for n in (1, 2, 8):
        model = _build_cantilever(L, n, np.array([1.0, 0.0, 0.0]), sec)
        model = model.model_copy(update={"nodal_loads": [NodalLoad(node_id=f"n{n}", fy_n=-P)]})
        delta_theory = P * L**3 / (3.0 * E_STEEL * Iy)
        results.append(_run_case(
            "cantilever_point_load_y",
            model,
            n,
            lambda r, tip=f"n{n}": -float(r.displacements[tip][1]),
            lambda _r, d=delta_theory: d,
        ))

    for n in (1, 2, 8):
        model = _build_cantilever(L, n, np.array([0.0, 0.0, 1.0]), circ)
        model = model.model_copy(update={"nodal_loads": [NodalLoad(node_id=f"n{n}", fx_n=P)]})
        delta_theory = P * L**3 / (3.0 * E_STEEL * circ.moment_of_inertia_z_m4)
        results.append(_run_case(
            "cantilever_point_load_vertical",
            model,
            n,
            lambda r, tip=f"n{n}": float(r.displacements[tip][0]),
            lambda _r, d=delta_theory: d,
        ))

    q = -5000.0
    for n in (1, 2, 8):
        model = _build_cantilever(L, n, np.array([1.0, 0.0, 0.0]), sec)
        model = model.model_copy(
            update={"distributed_loads": [DistributedLoad(element_id=f"b{i}", qy_n_m=q) for i in range(n)]}
        )
        delta_theory = abs(q) * L**4 / (8.0 * E_STEEL * Iy)
        results.append(_run_case(
            "cantilever_uniform_load",
            model,
            n,
            lambda r, tip=f"n{n}": -float(r.displacements[tip][1]),
            lambda _r, d=delta_theory: d,
        ))

    for n in (2, 8):
        model = _build_simply_supported(4.0, n, sec)
        center = n // 2
        model = model.model_copy(update={"nodal_loads": [NodalLoad(node_id=f"n{center}", fy_n=-P)]})
        delta_theory = P * 4.0**3 / (48.0 * E_STEEL * Iy)
        results.append(_run_case(
            "simply_supported_point_load",
            model,
            n,
            lambda r, cid=f"n{center}": -float(r.displacements[cid][1]),
            lambda _r, d=delta_theory: d,
        ))

    q_ss = -2000.0
    for n in (2, 8):
        model = _build_simply_supported(4.0, n, sec)
        model = model.model_copy(
            update={"distributed_loads": [DistributedLoad(element_id=f"b{i}", qy_n_m=q_ss) for i in range(n)]}
        )
        delta_theory = 5.0 * abs(q_ss) * 4.0**4 / (384.0 * E_STEEL * Iy)
        center = n // 2
        results.append(_run_case(
            "simply_supported_uniform_load",
            model,
            n,
            lambda r, cid=f"n{center}": -float(r.displacements[cid][1]),
            lambda _r, d=delta_theory: d,
        ))

    model = _build_axial_bar(3.0, circ)
    model = model.model_copy(update={"nodal_loads": [NodalLoad(node_id="b", fx_n=10000.0)]})
    delta_theory = 10000.0 * 3.0 / (E_STEEL * circ.area_m2)
    results.append(_run_case(
        "axial_bar",
        model,
        1,
        lambda r: float(r.displacements["b"][0]),
        lambda _r, d=delta_theory: d,
    ))

    # 仕様 2-4: 3D格子フレーム性能計測
    for target in (10, 100, 500):
        nx, ny, nz, actual = _grid_target_to_dims(target)
        grid_model = _build_3d_grid(nx, ny, nz, sec)
        top_nodes = [n.id for n in grid_model.nodes if n.z_m > 1.0e-9]
        top_loads = [NodalLoad(node_id=nid, fy_n=-1000.0) for nid in top_nodes]
        grid_model = grid_model.model_copy(update={"nodal_loads": top_loads})

        def _max_y_disp(r, top_ids=top_nodes):
            return max(abs(float(r.displacements[nid][1])) for nid in top_ids)

        results.append(_run_case(
            f"grid_3d_target_{target}",
            grid_model,
            actual,
            _max_y_disp,
            None,
        ))

    return results


def _markdown_report(results: list[BenchmarkResult]) -> str:
    lines = [
        "# CAE Beam Solver Benchmark Report",
        "",
        "| Case | N | Analytic | Computed | Rel. Error | Residual | Cond(κ2) | "
        "Time median [ms] | Time p95 [ms] | Peak Mem [kB] | PASS/FAIL | Notes |",
        "|------|---|----------|----------|------------|----------|----------|"
        "------------------|---------------|---------------|-----------|-------|",
    ]
    for r in results:
        analytic = f"{r.analytic_value:.6e}" if r.analytic_value is not None else "—"
        computed = f"{r.computed_value:.6e}" if r.computed_value is not None else "—"
        rel = f"{r.relative_error:.3e}" if r.relative_error is not None else "—"
        pf = "PASS" if r.passed else "FAIL"
        notes = r.notes if r.notes else "—"
        lines.append(
            f"| {r.name} | {r.n_elements} | {analytic} | {computed} | {rel} | "
            f"{r.residual:.3e} | {r.condition_number:.3e} | {r.time_median_ms:.6f} | "
            f"{r.time_p95_ms:.6f} | {r.peak_memory_kb:.3f} | {pf} | {notes} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="CAE beam solver benchmark")
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    results = run_benchmarks()

    md = _markdown_report(results)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    payload = [
        {
            "name": r.name,
            "n_elements": r.n_elements,
            "time_median_ms": r.time_median_ms,
            "time_p95_ms": r.time_p95_ms,
            "peak_memory_kb": r.peak_memory_kb,
            "analytic_value": r.analytic_value,
            "computed_value": r.computed_value,
            "relative_error": r.relative_error,
            "residual": r.residual,
            "condition_number": r.condition_number,
            "passed": r.passed,
        }
        for r in results
    ]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(md)

    if not all(r.passed for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
