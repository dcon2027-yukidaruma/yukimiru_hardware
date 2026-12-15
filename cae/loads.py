"""荷重変換ユーティリティ。"""
from __future__ import annotations

import math

from cae.models import DistributedLoad


def snow_load_to_distributed(
    snow_load_pa: float,
    slope_rad: float,
    tributary_width_m: float,
    element_id: str,
) -> DistributedLoad:
    """水平投影面上の積雪荷重を全体座標系の鉛直等分布荷重へ変換する。

    積雪荷重は水平投影面上の圧 `snow_load_pa` [N/m^2] で与えられる。
    部材長さ L [m] にかかる鉛直合力は

        F_z = snow_load_pa * tributary_width_m * L * cos(slope_rad)

    となる（水平投影面積 = tributary_width_m * L * cos(slope_rad)）。
    これを部材にかかる全体座標の鉛直下向き分布荷重

        qz = -snow_load_pa * tributary_width_m * cos(slope_rad)

    として返す。向きの反転（i→j）、roll、鉛直近傍にも依存せず、
    常に全体 Z 方向の荷重となる。

    Args:
        snow_load_pa: 水平投影面上の積雪荷重 [N/m^2]
        slope_rad: 屋根勾配（水平面からの傾斜角） [rad]
        tributary_width_m: 部材の負担幅（水平投影幅） [m]
        element_id: 荷重を作用させる要素ID

    Returns:
        全体座標系の鉛直分布荷重（coordinate_system="global"）
    """
    if snow_load_pa < 0.0:
        raise ValueError("snow_load_pa must be non-negative")
    if tributary_width_m < 0.0:
        raise ValueError("tributary_width_m must be non-negative")

    qz_n_m = -snow_load_pa * tributary_width_m * math.cos(slope_rad)
    return DistributedLoad(
        element_id=element_id,
        coordinate_system="global",
        qz_n_m=qz_n_m,
    )
