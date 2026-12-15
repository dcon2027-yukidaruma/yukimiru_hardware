"""ソルバーから独立した参照実装（仕様 1.3, 1.5 基準）。"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

from cae.models import Section

_VERTICAL_TOLERANCE = 1.0e-6


def local_axes(e_x: np.ndarray, roll_rad: float = 0.0) -> np.ndarray:
    """局所軸 e_x から右ねじの (e_x, e_y, e_z) を構築し、roll だけ回転させる。

    Returns:
        3x3 行列。各行は局所軸の全体座標系成分。
    """
    e_x = np.asarray(e_x, dtype=float)
    norm = float(np.linalg.norm(e_x))
    if norm < 1.0e-12:
        raise ValueError("e_x のノルムがゼロです")
    e_x = e_x / norm

    if abs(e_x[2]) > 1.0 - _VERTICAL_TOLERANCE:
        r = np.array([1.0, 0.0, 0.0])
    else:
        r = np.array([0.0, 0.0, 1.0])

    e_y = r - np.dot(r, e_x) * e_x
    ny = float(np.linalg.norm(e_y))
    if ny < 1.0e-12:
        r = np.array([1.0, 0.0, 0.0])
        e_y = r - np.dot(r, e_x) * e_x
        ny = float(np.linalg.norm(e_y))
    e_y = e_y / ny

    e_z = np.cross(e_x, e_y)

    if abs(roll_rad) > 0.0:
        c = math.cos(roll_rad)
        s = math.sin(roll_rad)
        e_y_rot = c * e_y + s * e_z
        e_z_rot = -s * e_y + c * e_z
        e_y, e_z = e_y_rot, e_z_rot

    return np.vstack([e_x, e_y, e_z])


def free_body_section_forces(
    f_i: np.ndarray,
    q_local: np.ndarray,
    tx: float,
    x: float,
) -> np.ndarray:
    """要素端力から x 位置の断面力 [N, Vy, Vz, Tx, My, Mz] を求める。

    e_x = (1, 0, 0) とし、左部分の釣り合いから断面力を返す。
    """
    f_i = np.asarray(f_i, dtype=float)
    q = np.asarray(q_local, dtype=float)
    e_x = np.array([1.0, 0.0, 0.0])

    F_c = -(f_i[:3] + q * x)
    M_c = -(f_i[3:] + np.cross(-x * e_x, f_i[:3]) + np.cross(-(x * x / 2.0) * e_x, q) + tx * x * e_x)

    return np.array([F_c[0], F_c[1], F_c[2], M_c[0], M_c[1], M_c[2]], dtype=float)


def stress_at(section: Section, N: float, My: float, Mz: float) -> float:
    """法線応力 [Pa] を返す（仕様 1.5）。"""
    A = section.area_m2
    if section.shape == "circular":
        Z = section.effective_section_modulus_z_m3()
        return abs(N) / A + math.sqrt(My * My + Mz * Mz) / Z

    Wy = section.effective_section_modulus_y_m3()
    Wz = section.effective_section_modulus_z_m3()
    return abs(N) / A + abs(My) / Wy + abs(Mz) / Wz


def _section_force_arrays(
    f_i: np.ndarray,
    q_local: np.ndarray,
    length_m: float,
    n_samples: int = 10001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x を等間隔にサンプリングしたときの N, My, Mz 配列を一括して返す。"""
    f_i_arr = np.asarray(f_i, dtype=float)
    q = np.asarray(q_local, dtype=float)
    if q.shape == (4,):
        qx, qy, qz = q[0], q[1], q[2]
        tx = q[3]
    else:
        qx, qy, qz = q[0], q[1], q[2]
        tx = 0.0

    xs = np.linspace(0.0, length_m, n_samples)
    x = xs.reshape(-1, 1)
    zeros = np.zeros_like(xs)

    # F_c = -(f_i[:3] + q * x)
    F_c = -(f_i_arr[:3] + np.array([qx, qy, qz]) * x)
    # cross(-x*e_x, f_i[:3]) with e_x=(1,0,0)
    cross_i = np.column_stack([zeros, x[:, 0] * f_i_arr[2], -x[:, 0] * f_i_arr[1]])
    # cross(-x^2/2*e_x, q)
    x2_half = x[:, 0] * x[:, 0] / 2.0
    cross_q = np.column_stack([zeros, x2_half * qz, -x2_half * qy])
    # tx * x * e_x
    tx_term = np.column_stack([tx * x[:, 0], zeros, zeros])
    M_c = -(f_i_arr[3:] + cross_i + cross_q + tx_term)

    return F_c[:, 0], M_c[:, 1], M_c[:, 2]


def reference_max_stress(
    section: Section,
    f_i: np.ndarray,
    f_j: np.ndarray | None,
    q_local: np.ndarray,
    length_m: float,
) -> float:
    """要素内の最大法線応力を高密度サンプリング＋有界最適化で求める参照値。

    f_j は API 一貫性のため受け取るが、自由物体図方式では使用しない。
    """
    f_i_arr = np.asarray(f_i, dtype=float)
    q = np.asarray(q_local, dtype=float)
    if q.shape == (4,):
        qx, qy, qz = q[0], q[1], q[2]
        tx = q[3]
    else:
        qx, qy, qz = q[0], q[1], q[2]
        tx = 0.0

    def _sigma_scalar(x: float) -> float:
        forces = free_body_section_forces(f_i_arr, np.array([qx, qy, qz]), tx, x)
        return stress_at(section, forces[0], forces[4], forces[5])

    n_samples = 10001
    N_arr, My_arr, Mz_arr = _section_force_arrays(f_i_arr, q_local, length_m, n_samples)

    if section.shape == "circular":
        Z = section.effective_section_modulus_z_m3()
        sigma_sample = np.abs(N_arr) / section.area_m2 + np.sqrt(My_arr * My_arr + Mz_arr * Mz_arr) / Z
    else:
        Wy = section.effective_section_modulus_y_m3()
        Wz = section.effective_section_modulus_z_m3()
        sigma_sample = np.abs(N_arr) / section.area_m2 + np.abs(My_arr) / Wy + np.abs(Mz_arr) / Wz

    xs = np.linspace(0.0, length_m, n_samples)
    idx = int(np.argmax(sigma_sample))
    x0 = float(xs[idx])
    dx = length_m / (n_samples - 1)
    lo = max(0.0, x0 - dx)
    hi = min(length_m, x0 + dx)

    if hi > lo:
        res = minimize_scalar(
            lambda x: -_sigma_scalar(float(x)),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1.0e-12},
        )
        sigma_refined = _sigma_scalar(float(res.x))
    else:
        sigma_refined = _sigma_scalar(x0)

    return float(max(np.max(sigma_sample), sigma_refined))


# ---------------------------------------------------------------------------
# local_axes の手計算値単体テスト
# ---------------------------------------------------------------------------
def test_local_axes_x_axis() -> None:
    lam = local_axes(np.array([1.0, 0.0, 0.0]))
    expected = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    assert np.allclose(lam, expected, atol=1.0e-12)


def test_local_axes_y_axis() -> None:
    lam = local_axes(np.array([0.0, 1.0, 0.0]))
    expected = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert np.allclose(lam, expected, atol=1.0e-12)


def test_local_axes_z_axis() -> None:
    lam = local_axes(np.array([0.0, 0.0, 1.0]))
    expected = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.allclose(lam, expected, atol=1.0e-12)


def test_local_axes_32_deg_in_xz() -> None:
    theta = math.radians(32.0)
    e_x = np.array([math.cos(theta), 0.0, math.sin(theta)])
    lam = local_axes(e_x)
    expected_y = np.array([-math.sin(theta), 0.0, math.cos(theta)])
    expected_z = np.array([0.0, -1.0, 0.0])
    assert np.allclose(lam[0], e_x, atol=1.0e-12)
    assert np.allclose(lam[1], expected_y, atol=1.0e-12)
    assert np.allclose(lam[2], expected_z, atol=1.0e-12)
