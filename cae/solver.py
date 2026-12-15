"""汎用1D空間梁直接剛性法ソルバー。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .models import (
    AnalysisResult,
    BeamElement,
    ElementEndForces,
    FrameModel,
    Section,
)

_VERTICAL_TOLERANCE = 1.0e-6


class SingularStiffnessError(np.linalg.LinAlgError):
    """拘束不足またはメカニズムにより剛性マトリクスが特異となった場合の例外。"""


class UnconstrainedRotationError(SingularStiffnessError):
    """回転剛性がゼロの方向に外力モーメントが作用している場合の例外。"""


def _node_dofs(node_idx: int) -> list[int]:
    base = node_idx * 6
    return list(range(base, base + 6))


def _element_dofs(element: BeamElement, node_index: dict[str, int]) -> list[int]:
    return _node_dofs(node_index[element.node_i_id]) + _node_dofs(node_index[element.node_j_id])


def _rotation_matrix(e_x: np.ndarray, roll_rad: float) -> np.ndarray:
    """局所軸 e_x から右ねじの (e_x, e_y, e_z) を構築し、roll_rad だけ回転させる。"""
    if abs(e_x[2]) > 1.0 - _VERTICAL_TOLERANCE:
        r = np.array([1.0, 0.0, 0.0])
    else:
        r = np.array([0.0, 0.0, 1.0])

    e_y = r - np.dot(r, e_x) * e_x
    norm = float(np.linalg.norm(e_y))
    if norm < 1.0e-12:
        r = np.array([1.0, 0.0, 0.0])
        e_y = r - np.dot(r, e_x) * e_x
        norm = float(np.linalg.norm(e_y))
    e_y /= norm

    e_z = np.cross(e_x, e_y)

    if abs(roll_rad) > 0.0:
        cy, sy = np.cos(roll_rad), np.sin(roll_rad)
        e_y_rot = cy * e_y + sy * e_z
        e_z_rot = -sy * e_y + cy * e_z
        e_y, e_z = e_y_rot, e_z_rot

    return np.vstack([e_x, e_y, e_z])


def _transformation_matrix(lambda_mat: np.ndarray) -> np.ndarray:
    """3x3 回転行列 lambda を 12x12 ブロック対角行列に拡張する。"""
    T = np.zeros((12, 12), dtype=float)
    blocks = [(0, 0), (3, 3), (6, 6), (9, 9)]
    for row, col in blocks:
        T[row : row + 3, col : col + 3] = lambda_mat
    return T


def _local_stiffness(element: BeamElement, length_m: float) -> np.ndarray:
    """12x12 局所剛性マトリクスを返す。"""
    E = element.material.youngs_modulus_pa
    G = element.material.shear_modulus_pa
    A = element.section.area_m2
    Iy = element.section.moment_of_inertia_y_m4
    Iz = element.section.moment_of_inertia_z_m4
    J = element.section.torsional_constant_m4
    L = length_m
    L2 = L * L
    L3 = L2 * L

    k = np.zeros((12, 12), dtype=float)

    # 軸
    axial = E * A / L
    k[0, 0] += axial
    k[0, 6] -= axial
    k[6, 0] -= axial
    k[6, 6] += axial

    # ねじり
    torsion = G * J / L
    k[3, 3] += torsion
    k[3, 9] -= torsion
    k[9, 3] -= torsion
    k[9, 9] += torsion

    # x-y 面曲げ (自由度: uy, rz)
    EI_z = E * Iz / L3
    kz = EI_z * np.array(
        [
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L2, -6.0 * L, 2.0 * L2],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L2, -6.0 * L, 4.0 * L2],
        ]
    )
    dofs_z = [1, 5, 7, 11]
    k[np.ix_(dofs_z, dofs_z)] += kz

    # x-z 面曲げ (自由度: uz, ry, theta_y = -dw/dx)
    EI_y = E * Iy / L3
    ky = EI_y * np.array(
        [
            [12.0, -6.0 * L, -12.0, -6.0 * L],
            [-6.0 * L, 4.0 * L2, 6.0 * L, 2.0 * L2],
            [-12.0, 6.0 * L, 12.0, 6.0 * L],
            [-6.0 * L, 2.0 * L2, 6.0 * L, 4.0 * L2],
        ]
    )
    dofs_y = [2, 4, 8, 10]
    k[np.ix_(dofs_y, dofs_y)] += ky

    return k


def _equivalent_nodal_load_local(length_m: float, q_local: np.ndarray) -> np.ndarray:
    """局所座標系の等価節点荷重ベクトル（12自由度）を返す。

    q_local = [qx, qy, qz, tx] （単位：N/m, N/m, N/m, N·m/m）
    """
    L = length_m
    f = np.zeros(12, dtype=float)

    qx, qy, qz, tx = q_local

    # 軸方向
    f[0] += qx * L / 2.0
    f[6] += qx * L / 2.0

    # ねじり
    f[3] += tx * L / 2.0
    f[9] += tx * L / 2.0

    # x-y 面曲げ
    f[1] += qy * L / 2.0
    f[5] += qy * L * L / 12.0
    f[7] += qy * L / 2.0
    f[11] -= qy * L * L / 12.0

    # x-z 面曲げ (theta_y = -dw/dx)
    f[2] += qz * L / 2.0
    f[4] -= qz * L * L / 12.0
    f[8] += qz * L / 2.0
    f[10] += qz * L * L / 12.0

    return f


def _condensed_element_matrices(
    k_loc: np.ndarray,
    f_eq_loc: np.ndarray,
    released: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], list[int]]:
    """静的縮約で解放自由度を除去した要素剛性・等価節点荷重を返す。

    Returns:
        K_condensed: 縮約後の (n_retained x n_retained) 剛性マトリクス
        f_condensed: 縮約後の (n_retained,) 等価荷重
        K_sr: 解放-保持結合剛性（復元用）
        K_ss_inv: 解放自由度逆行列（復元用）
        retained: 保持自由度インデックス
        released_sorted: 解放自由度インデックス（昇順）
    """
    released_sorted = sorted(released)
    all_dofs = list(range(12))
    retained = [i for i in all_dofs if i not in released_sorted]

    if not released_sorted:
        return k_loc.copy(), f_eq_loc.copy(), np.zeros((0, 12)), np.zeros((0, 0)), retained, released_sorted

    k_rr = k_loc[np.ix_(retained, retained)]
    k_rs = k_loc[np.ix_(retained, released_sorted)]
    k_sr = k_loc[np.ix_(released_sorted, retained)]
    k_ss = k_loc[np.ix_(released_sorted, released_sorted)]
    f_r = f_eq_loc[retained]
    f_s = f_eq_loc[released_sorted]

    try:
        k_ss_inv = np.linalg.inv(k_ss)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError("解放自由度部分の剛性マトリクスが特異です。") from exc

    k_condensed = k_rr - k_rs @ k_ss_inv @ k_sr
    f_condensed = f_r - k_rs @ k_ss_inv @ f_s
    return k_condensed, f_condensed, k_sr, k_ss_inv, retained, released_sorted


def _internal_forces_at(
    x_m: float,
    length_m: float,
    f_i: np.ndarray,
    f_j: np.ndarray,
    q_local: np.ndarray,
) -> np.ndarray:
    """要素局所座標 x_m における内部断面力 [N, Vy, Vz, Tx, My, Mz] を返す。"""
    qx, qy, qz, tx = q_local
    N = -f_i[0] - qx * x_m
    Vy = -f_i[1] - qy * x_m
    Vz = -f_i[2] - qz * x_m
    T = -f_i[3] - tx * x_m
    # 曲げモーメントは j 端を基準にして計算することで符号を含めて一貫性を保つ
    s = length_m - x_m
    Mz = -f_j[5] - f_j[1] * s - qy * s * s / 2.0
    My = -f_j[4] + f_j[2] * s + qz * s * s / 2.0
    return np.array([N, Vy, Vz, T, My, Mz], dtype=float)


def _circular_combined_moment_critical_points(
    f_j: np.ndarray,
    qy: float,
    qz: float,
    length_m: float,
) -> set[float]:
    """円形断面の合成曲げモーメント M_cmb(s)=sqrt(My²+Mz²) の内部極値点を返す。

    My(s) = -f_j[4] + f_j[2] s + qz s² / 2
    Mz(s) = -f_j[5] - f_j[1] s - qy s² / 2
    s = L - x, 0 <= s <= L
    """
    a0, a1, a2 = -f_j[4], f_j[2], qz / 2.0
    b0, b1, b2 = -f_j[5], -f_j[1], -qy / 2.0

    # d/ds (My² + Mz²) = 0 → 3次方程式
    c0 = a0 * a1 + b0 * b1
    c1 = 2.0 * a0 * a2 + a1 * a1 + 2.0 * b0 * b2 + b1 * b1
    c2 = 3.0 * a1 * a2 + 3.0 * b1 * b2
    c3 = 2.0 * a2 * a2 + 2.0 * b2 * b2

    candidates: set[float] = set()
    if abs(c3) < 1.0e-18 and abs(c2) < 1.0e-18 and abs(c1) < 1.0e-18:
        return candidates

    roots = np.roots([c3, c2, c1, c0])
    for root in roots:
        if np.isreal(root) or abs(root.imag) < 1.0e-9:
            s = float(root.real)
            if 0.0 < s < length_m:
                candidates.add(length_m - s)
    return candidates


def _max_normal_stress(
    section: Section,
    f_i: np.ndarray,
    f_j: np.ndarray,
    q_local: np.ndarray,
    length_m: float,
) -> float:
    """要素内の最大法線応力 [Pa] を返す（仕様 1.5）。"""
    A = section.area_m2
    Zy = section.effective_section_modulus_y_m3()
    Zz = section.effective_section_modulus_z_m3()
    qx, qy, qz, _tx = q_local

    if section.shape == "rectangular":
        return _max_normal_stress_rectangular(
            f_i, f_j, q_local, length_m, A, Zy, Zz
        )

    # 円形断面
    Z = Zz

    def _sigma_circular(x_m: float) -> float:
        forces = _internal_forces_at(x_m, length_m, f_i, f_j, q_local)
        N = forces[0]
        My = forces[4]
        Mz = forces[5]
        return abs(N) / A + np.sqrt(My * My + Mz * Mz) / Z

    candidates: set[float] = {0.0, length_m}
    candidates.update(_circular_combined_moment_critical_points(f_j, qy, qz, length_m))

    if abs(qx) < 1.0e-18:
        sigma_max = 0.0
        for x_m in candidates:
            sigma = _sigma_circular(x_m)
            if sigma > sigma_max:
                sigma_max = sigma
        return float(sigma_max)

    # qx != 0: |N| の折り目も候補に加え、1001 点サンプリング＋有界最適化
    if abs(qx) > 1.0e-18:
        x_n0 = -f_i[0] / qx
        if 0.0 < x_n0 < length_m:
            candidates.add(x_n0)

    xs = np.linspace(0.0, length_m, 1001)
    sigma_sample = np.array([_sigma_circular(float(x)) for x in xs])
    sigma_max = float(np.max(sigma_sample))

    sorted_candidates = sorted(candidates)
    for k in range(len(sorted_candidates) - 1):
        x0 = sorted_candidates[k]
        x1 = sorted_candidates[k + 1]
        if x1 - x0 < 1.0e-12:
            continue
        res = minimize_scalar(
            lambda x: -_sigma_circular(float(x)),
            bounds=(x0, x1),
            method="bounded",
        )
        sigma_at_opt = _sigma_circular(float(res.x))
        if sigma_at_opt > sigma_max:
            sigma_max = sigma_at_opt

    return float(sigma_max)


def _max_normal_stress_rectangular(
    f_i: np.ndarray,
    f_j: np.ndarray,
    q_local: np.ndarray,
    length_m: float,
    area_m2: float,
    Zy: float,
    Zz: float,
) -> float:
    """矩形断面: 8通りの符号の組について両端と2次式の頂点を評価する。"""
    qx, qy, qz, _tx = q_local
    L = length_m
    L2 = L * L

    # N(x) = n0 + n1*x
    n0 = -f_i[0]
    n1 = -qx

    # My(x) = a0 + a1*x + a2*x^2
    a0 = -f_j[4] + f_j[2] * L + 0.5 * qz * L2
    a1 = -f_j[2] - qz * L
    a2 = 0.5 * qz

    # Mz(x) = b0 + b1*x + b2*x^2
    b0 = -f_j[5] - f_j[1] * L - 0.5 * qy * L2
    b1 = f_j[1] + qy * L
    b2 = -0.5 * qy

    sigma_max = 0.0
    for sN in (1.0, -1.0):
        for sMy in (1.0, -1.0):
            for sMz in (1.0, -1.0):
                c0 = sN * n0 / area_m2 + sMy * a0 / Zy + sMz * b0 / Zz
                c1 = sN * n1 / area_m2 + sMy * a1 / Zy + sMz * b1 / Zz
                c2 = sMy * a2 / Zy + sMz * b2 / Zz

                for x_m in (0.0, L):
                    sigma = abs(c0 + c1 * x_m + c2 * x_m * x_m)
                    if sigma > sigma_max:
                        sigma_max = sigma

                if abs(c2) > 1.0e-18:
                    x_v = -c1 / (2.0 * c2)
                    if 0.0 < x_v < L:
                        sigma = abs(c0 + c1 * x_v + c2 * x_v * x_v)
                        if sigma > sigma_max:
                            sigma_max = sigma

    return float(sigma_max)


def _auto_fix_unconstrained_rotations(
    K: np.ndarray,
    fixed: np.ndarray,
    model: FrameModel,
    node_index: dict[str, int],
) -> np.ndarray:
    """節点ごとの 3x3 回転剛性ブロックを調べ、ゼロの方向を固定する。

    ゼロ剛性方向に外力モーメントが作用している場合は UnconstrainedRotationError を送出する。
    現状の座標系では一般方向の拘束を直接課せないため、ゼロ方向を含む当該節点の
    自由回転自由度をすべて固定する（通常のピン解放では曲げ回転が消失する方向のみ
    ゼロとなる）。
    """
    fixed = fixed.copy()
    # 各節点の外力モーメントを集計
    nodal_moments: dict[str, np.ndarray] = {n.id: np.zeros(3, dtype=float) for n in model.nodes}
    for nl in model.nodal_loads:
        nodal_moments[nl.node_id] += np.array([nl.mx_nm, nl.my_nm, nl.mz_nm], dtype=float)

    for node in model.nodes:
        base = node_index[node.id] * 6
        rot_dofs = [base + 3, base + 4, base + 5]
        free_rot = [d for d in rot_dofs if not fixed[d]]
        if not free_rot:
            continue

        K_rot = K[np.ix_(free_rot, free_rot)]
        if K_rot.size == 0:
            continue

        scale = max(1.0, float(np.max(np.abs(K_rot))))
        tol = 1.0e-12 * scale
        eigenvalues, eigenvectors = np.linalg.eigh(K_rot)

        zero_directions: list[np.ndarray] = []
        for i, ev in enumerate(eigenvalues):
            if ev < tol:
                zero_directions.append(eigenvectors[:, i])

        if not zero_directions:
            continue

        moment = nodal_moments[node.id]
        for v in zero_directions:
            full_v = np.zeros(3, dtype=float)
            for idx, dof in enumerate(free_rot):
                full_v[dof - (base + 3)] = float(v[idx])
            projection = float(np.dot(full_v, moment))
            if abs(projection) > 1.0e-12 * max(1.0, float(np.linalg.norm(moment))):
                raise UnconstrainedRotationError(
                    f"節点 {node.id} の回転剛性がゼロの方向に外力モーメントが作用しています。"
                )

        # ゼロ剛性方向を含むように、当該節点の自由回転自由度のうち主要な軸を固定する。
        # 自由回転数とゼロ空間の次元が等しい場合はすべて固定して確実にメカニズムを除去する。
        free_rot_indices = [dof - (base + 3) for dof in free_rot]
        if len(zero_directions) >= len(free_rot_indices):
            for dof in free_rot:
                fixed[dof] = True
            continue

        # 各座標軸がゼロ空間にどれだけ寄与するか集計し、寄与の大きい軸から固定する
        scores = np.zeros(3, dtype=float)
        for v in zero_directions:
            full_v = np.zeros(3, dtype=float)
            for idx, dof in enumerate(free_rot):
                full_v[dof - (base + 3)] = float(v[idx])
            scores += np.abs(full_v)

        n_fix = len(zero_directions)
        axes_to_fix = sorted(free_rot_indices, key=lambda i: scores[i], reverse=True)[:n_fix]
        for axis_idx in axes_to_fix:
            fixed[base + 3 + axis_idx] = True

    return fixed


def _scaled_min_eigenvalue(K_ff: np.ndarray) -> float:
    """D^{-1/2} K_ff D^{-1/2} の最小固有値を返す（対角成分が正の場合）。"""
    diag = np.diag(K_ff)
    if np.any(diag <= 0.0):
        raise SingularStiffnessError("剛性マトリクスの対角成分にゼロまたは負値があります。拘束が不足しています。")
    D_inv_sqrt = np.diag(1.0 / np.sqrt(diag))
    K_scaled = D_inv_sqrt @ K_ff @ D_inv_sqrt
    eigenvalues = np.linalg.eigvalsh(K_scaled)
    return float(np.min(eigenvalues))


def _backward_error(K_ff: np.ndarray, u_f: np.ndarray, f_f: np.ndarray) -> float:
    """縮約系の相対後退誤差を返す。

    仕様 1.7 の定義:
        ||K u - f||_∞ / (||K||_∞ ||u||_∞ + ||f||_∞)
    """
    norm_K_ff = float(np.linalg.norm(K_ff, ord=np.inf))
    norm_u_f = float(np.linalg.norm(u_f, ord=np.inf))
    norm_f_f = float(np.linalg.norm(f_f, ord=np.inf))
    denom = norm_K_ff * norm_u_f + norm_f_f
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(K_ff @ u_f - f_f, ord=np.inf) / denom)


_RESIDUAL_TOLERANCE = 1.0e-12


def solve_frame(model: FrameModel) -> AnalysisResult:
    """直接剛性法で1D空間梁モデルを解く（端解放対応）。"""
    n_nodes = len(model.nodes)
    ndof = n_nodes * 6
    K = np.zeros((ndof, ndof), dtype=float)
    F = np.zeros(ndof, dtype=float)

    node_index = model.node_index()
    coords = {n.id: n.coordinates() for n in model.nodes}

    elem_data: dict[str, dict] = {}
    for elem in model.elements:
        xi = coords[elem.node_i_id]
        xj = coords[elem.node_j_id]
        dx = xj - xi
        length_m = float(np.linalg.norm(dx))
        if length_m < 1.0e-12:
            raise ValueError(f"要素 {elem.id} の長さがゼロです")

        e_x = dx / length_m
        lambda_mat = _rotation_matrix(e_x, elem.roll_rad)
        T = _transformation_matrix(lambda_mat)
        k_loc = _local_stiffness(elem, length_m)
        dofs = _element_dofs(elem, node_index)
        released = elem.released_local_dofs()

        # 分布荷重は局所座標へ
        q_local = np.zeros(4, dtype=float)
        for dl in model.distributed_loads:
            if dl.element_id == elem.id:
                q_vec = dl.vector()
                if dl.coordinate_system == "global":
                    q_local[:3] += lambda_mat @ q_vec[:3]
                    # tx_nm_m は全体座標系で X 軸周りのトルク密度として解釈し、
                    # 要素軸方向成分だけを取り出す。
                    t_global_vector = np.array([q_vec[3], 0.0, 0.0], dtype=float)
                    q_local[3] += float((lambda_mat @ t_global_vector)[0])
                else:
                    q_local += q_vec

        f_eq_loc = _equivalent_nodal_load_local(length_m, q_local)

        if released:
            k_condensed, f_condensed, k_sr, k_ss_inv, retained, released_sorted = _condensed_element_matrices(
                k_loc, f_eq_loc, released
            )
            T_r = T[retained, :]
            k_glob = T_r.T @ k_condensed @ T_r
            f_glob = T_r.T @ f_condensed
            elem_data[elem.id] = {
                "elem": elem,
                "length_m": length_m,
                "e_x": e_x,
                "lambda": lambda_mat,
                "T": T,
                "T_r": T_r,
                "k_loc": k_loc,
                "k_sr": k_sr,
                "k_ss_inv": k_ss_inv,
                "retained": retained,
                "released": released_sorted,
                "f_eq_loc": f_eq_loc,
                "q_local": q_local,
                "dofs": dofs,
            }
        else:
            k_glob = T.T @ k_loc @ T
            f_glob = T.T @ f_eq_loc
            elem_data[elem.id] = {
                "elem": elem,
                "length_m": length_m,
                "e_x": e_x,
                "lambda": lambda_mat,
                "T": T,
                "T_r": T,
                "k_loc": k_loc,
                "k_sr": np.zeros((0, 12)),
                "k_ss_inv": np.zeros((0, 0)),
                "retained": list(range(12)),
                "released": [],
                "f_eq_loc": f_eq_loc,
                "q_local": q_local,
                "dofs": dofs,
            }

        K[np.ix_(dofs, dofs)] += k_glob
        F[dofs] += f_glob

    # 節点荷重
    for nl in model.nodal_loads:
        dofs = _node_dofs(node_index[nl.node_id])
        F[dofs] += nl.vector()

    # 境界条件
    fixed = np.zeros(ndof, dtype=bool)
    for bc in model.boundary_conditions:
        base = node_index[bc.node_id] * 6
        for i, is_fixed in enumerate(bc.fixed_dofs()):
            if is_fixed:
                fixed[base + i] = True

    # 端解放などにより回転剛性がゼロとなった方向を自動的に固定する。
    # 対角成分のゼロではなく、節点の 3x3 回転ブロックの固有値で判定する。
    fixed = _auto_fix_unconstrained_rotations(K, fixed, model, node_index)

    free = ~fixed
    if not np.any(free):
        raise ValueError("拘束されていない自由度がありません")

    K_ff = K[np.ix_(free, free)]
    F_f = F[free]

    min_eig = _scaled_min_eigenvalue(K_ff)
    if min_eig < 1.0e-13:
        raise SingularStiffnessError("縮約剛性マトリクスが特異です。拘束不足またはメカニズムが存在します。")

    try:
        u_f = np.linalg.solve(K_ff, F_f)
    except np.linalg.LinAlgError as exc:
        raise SingularStiffnessError("縮約剛性マトリクスの求解に失敗しました。拘束不足の可能性があります。") from exc

    residual = _backward_error(K_ff, u_f, F_f)
    if residual >= _RESIDUAL_TOLERANCE:
        raise RuntimeError(
            f"線形方程式の後退誤差が許容値を超えました: residual={residual:.6e} >= {_RESIDUAL_TOLERANCE:.0e}"
        )

    condition_number = float(np.linalg.cond(K_ff, 2))

    u = np.zeros(ndof, dtype=float)
    u[free] = u_f

    # 反力 R = K u - F_nodal - F_eq
    R = K @ u - F

    # 要素断面力・応力
    element_forces: dict[str, ElementEndForces] = {}
    element_max_stress_pa: dict[str, float] = {}
    for elem in model.elements:
        data = elem_data[elem.id]
        T = data["T"]
        T_r = data["T_r"]
        k_loc = data["k_loc"]
        dofs = data["dofs"]
        length_m = data["length_m"]
        retained = data["retained"]
        released = data["released"]
        k_sr = data["k_sr"]
        k_ss_inv = data["k_ss_inv"]
        f_eq_loc = data["f_eq_loc"]
        q_local = data["q_local"]

        u_e = u[dofs]
        u_loc_r = T_r @ u_e

        if released:
            f_s = f_eq_loc[released]
            u_loc_s = -k_ss_inv @ (k_sr @ u_loc_r - f_s)
            u_loc = np.zeros(12, dtype=float)
            u_loc[retained] = u_loc_r
            u_loc[released] = u_loc_s
        else:
            u_loc = T @ u_e

        f_end_loc = k_loc @ u_loc - f_eq_loc
        node_i = f_end_loc[:6].tolist()
        node_j = f_end_loc[6:].tolist()
        element_forces[elem.id] = ElementEndForces(node_i=node_i, node_j=node_j)
        element_max_stress_pa[elem.id] = _max_normal_stress(
            elem.section, f_end_loc[:6], f_end_loc[6:], q_local, length_m
        )

    displacements = {}
    reactions = {}
    for node in model.nodes:
        base = node_index[node.id] * 6
        displacements[node.id] = u[base : base + 6].tolist()
        reactions[node.id] = R[base : base + 6].tolist()

    return AnalysisResult(
        displacements=displacements,
        reactions=reactions,
        element_forces=element_forces,
        element_max_stress_pa=element_max_stress_pa,
        residual=residual,
        condition_number=condition_number,
        global_stiffness=K.tolist(),
    )
