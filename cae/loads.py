"""荷重変換ユーティリティ。"""
from __future__ import annotations

import math

import numpy as np


def snow_load_to_distributed(
    snow_load_pa: float,
    slope_rad: float,
    tributary_width_m: float,
) -> np.ndarray:
    """水平投影面上の積雪荷重を傾斜部材の局所等分布荷重へ変換する。

    部材局所座標系を以下とする。
    - x: 部材軸方向、傾斜下向きを正
    - z: 部材直交法線方向、屋根外面（下向き）を正
    - y: 勾配面に垂直な水平方向

    水平投影面圧 `snow_load_pa` [N/m^2] に対し、部材長さ L [m] にかかる
    鉛直合力は `snow_load_pa * tributary_width_m * L * cos(slope_rad)` [N]
    となる（水平投影面積 = tributary_width_m * L * cos(slope_rad)）。

    Args:
        snow_load_pa: 水平投影面上の積雪荷重 [N/m^2]
        slope_rad: 屋根勾配（水平面からの傾斜角） [rad]
        tributary_width_m: 部材の負担幅（水平投影幅） [m]

    Returns:
        [qx, qy, qz, tx] の局所等分布荷重ベクトル [N/m, N/m, N/m, N·m/m]
    """
    if snow_load_pa < 0.0:
        raise ValueError("snow_load_pa must be non-negative")
    if tributary_width_m < 0.0:
        raise ValueError("tributary_width_m must be non-negative")

    c = math.cos(slope_rad)
    s = math.sin(slope_rad)
    q_intensity = snow_load_pa * tributary_width_m
    qx = -q_intensity * c * s
    qz = -q_intensity * c * c
    return np.array([qx, 0.0, qz, 0.0], dtype=float)
