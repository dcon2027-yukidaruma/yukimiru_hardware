"""汎用1D空間梁ソルバー用のPydanticデータモデル。"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator


class Node(BaseModel):
    """空間節点。"""

    id: str = Field(..., description="節点ID")
    x_m: float = Field(..., description="全体X座標 [m]")
    y_m: float = Field(..., description="全体Y座標 [m]")
    z_m: float = Field(..., description="全体Z座標 [m]")

    def coordinates(self) -> np.ndarray:
        return np.array([self.x_m, self.y_m, self.z_m], dtype=float)


class Material(BaseModel):
    """材料物性。"""

    id: str = Field(..., description="材料ID")
    youngs_modulus_pa: float = Field(..., gt=0, description="ヤング係数 [Pa]")
    shear_modulus_pa: float = Field(..., gt=0, description="せん断弾性係数 [Pa]")
    density_kg_m3: float | None = Field(default=None, ge=0, description="密度 [kg/m^3]")


class Section(BaseModel):
    """断面特性。"""

    id: str = Field(..., description="断面ID")
    shape: Literal["rectangular", "circular"] = Field(default="rectangular", description="断面形状")
    area_m2: float = Field(..., gt=0, description="断面積 [m^2]")
    moment_of_inertia_y_m4: float = Field(..., gt=0, description="y軸周り断面2次モーメント [m^4]")
    moment_of_inertia_z_m4: float = Field(..., gt=0, description="z軸周り断面2次モーメント [m^4]")
    torsional_constant_m4: float = Field(..., gt=0, description="ねじり定数 [m^4]")
    section_modulus_y_m3: float | None = Field(default=None, gt=0, description="y軸曲げ断面係数 [m^3]")
    section_modulus_z_m3: float | None = Field(default=None, gt=0, description="z軸曲げ断面係数 [m^3]")
    extreme_fiber_y_m: float | None = Field(default=None, gt=0, description="y方向最外縁距離 [m]")
    extreme_fiber_z_m: float | None = Field(default=None, gt=0, description="z方向最外縁距離 [m]")

    @model_validator(mode="after")
    def _check_section_moduli_or_fibers(self) -> "Section":
        if self.section_modulus_y_m3 is None and self.extreme_fiber_z_m is None:
            raise ValueError("section_modulus_y_m3 または extreme_fiber_z_m のいずれかを指定してください")
        if self.section_modulus_z_m3 is None and self.extreme_fiber_y_m is None:
            raise ValueError("section_modulus_z_m3 または extreme_fiber_y_m のいずれかを指定してください")
        return self

    @model_validator(mode="after")
    def _check_circular_equal_moduli(self) -> "Section":
        if self.shape == "circular":
            wy = self.effective_section_modulus_y_m3()
            wz = self.effective_section_modulus_z_m3()
            if abs(wy - wz) > 1.0e-12 * max(abs(wy), abs(wz), 1.0):
                raise ValueError("円形断面では y 軸と z 軸の曲げ断面係数が等しくなければなりません")
        return self

    def effective_section_modulus_y_m3(self) -> float:
        if self.section_modulus_y_m3 is not None:
            return self.section_modulus_y_m3
        if self.extreme_fiber_z_m is None:
            raise ValueError("y軸曲げ用の断面係数が決定できません")
        return self.moment_of_inertia_y_m4 / self.extreme_fiber_z_m

    def effective_section_modulus_z_m3(self) -> float:
        if self.section_modulus_z_m3 is not None:
            return self.section_modulus_z_m3
        if self.extreme_fiber_y_m is None:
            raise ValueError("z軸曲げ用の断面係数が決定できません")
        return self.moment_of_inertia_z_m4 / self.extreme_fiber_y_m


class BeamElement(BaseModel):
    """3Dオイラー・ベルヌーイ梁要素。"""

    id: str = Field(..., description="要素ID")
    node_i_id: str = Field(..., description="始点節点ID")
    node_j_id: str = Field(..., description="終点節点ID")
    material: Material = Field(..., description="材料")
    section: Section = Field(..., description="断面")
    roll_rad: float = Field(default=0.0, description="断面ロール角 [rad]")
    release_start_my: bool = Field(default=False, description="始端 y 軸回り曲げモーメント解放")
    release_start_mz: bool = Field(default=False, description="始端 z 軸回り曲げモーメント解放")
    release_end_my: bool = Field(default=False, description="終端 y 軸回り曲げモーメント解放")
    release_end_mz: bool = Field(default=False, description="終端 z 軸回り曲げモーメント解放")

    def released_local_dofs(self) -> list[int]:
        """解放する局所回転自由度のインデックスを返す。"""
        released = []
        if self.release_start_my:
            released.append(4)
        if self.release_start_mz:
            released.append(5)
        if self.release_end_my:
            released.append(10)
        if self.release_end_mz:
            released.append(11)
        return released


class BoundaryCondition(BaseModel):
    """境界条件（固定自由度）。"""

    node_id: str = Field(..., description="節点ID")
    ux: bool = Field(default=False, description="X並進固定")
    uy: bool = Field(default=False, description="Y並進固定")
    uz: bool = Field(default=False, description="Z並進固定")
    rx: bool = Field(default=False, description="X回転固定")
    ry: bool = Field(default=False, description="Y回転固定")
    rz: bool = Field(default=False, description="Z回転固定")

    def fixed_dofs(self) -> list[bool]:
        return [self.ux, self.uy, self.uz, self.rx, self.ry, self.rz]


class NodalLoad(BaseModel):
    """節点荷重（全体座標系）。"""

    node_id: str = Field(..., description="節点ID")
    fx_n: float = Field(default=0.0, description="X方向力 [N]")
    fy_n: float = Field(default=0.0, description="Y方向力 [N]")
    fz_n: float = Field(default=0.0, description="Z方向力 [N]")
    mx_nm: float = Field(default=0.0, description="X軸周りモーメント [N·m]")
    my_nm: float = Field(default=0.0, description="Y軸周りモーメント [N·m]")
    mz_nm: float = Field(default=0.0, description="Z軸周りモーメント [N·m]")

    def vector(self) -> np.ndarray:
        return np.array(
            [self.fx_n, self.fy_n, self.fz_n, self.mx_nm, self.my_nm, self.mz_nm],
            dtype=float,
        )


class DistributedLoad(BaseModel):
    """要素上の等分布荷重。"""

    element_id: str = Field(..., description="要素ID")
    coordinate_system: Literal["global", "local"] = Field(
        default="global",
        description="荷重座標系（global=全体座標、local=局所座標）",
    )
    qx_n_m: float = Field(default=0.0, description="x方向等分布力 [N/m]")
    qy_n_m: float = Field(default=0.0, description="y方向等分布力 [N/m]")
    qz_n_m: float = Field(default=0.0, description="z方向等分布力 [N/m]")
    tx_nm_m: float = Field(default=0.0, description="x方向ねじり等分布モーメント [N·m/m]")

    def vector(self) -> np.ndarray:
        return np.array([self.qx_n_m, self.qy_n_m, self.qz_n_m, self.tx_nm_m], dtype=float)


class FrameModel(BaseModel):
    """解析モデル。"""

    nodes: list[Node] = Field(..., description="節点リスト")
    elements: list[BeamElement] = Field(..., description="要素リスト")
    boundary_conditions: list[BoundaryCondition] = Field(..., description="境界条件リスト")
    nodal_loads: list[NodalLoad] = Field(default_factory=list, description="節点荷重リスト")
    distributed_loads: list[DistributedLoad] = Field(
        default_factory=list, description="分布荷重リスト"
    )

    @model_validator(mode="after")
    def _validate_topology(self) -> "FrameModel":
        node_ids = {n.id for n in self.nodes}
        if len(node_ids) != len(self.nodes):
            raise ValueError("節点IDが重複しています")
        elem_ids = {e.id for e in self.elements}
        if len(elem_ids) != len(self.elements):
            raise ValueError("要素IDが重複しています")
        for e in self.elements:
            if e.node_i_id not in node_ids or e.node_j_id not in node_ids:
                raise ValueError(f"要素 {e.id} の節点IDが存在しません")
        for bc in self.boundary_conditions:
            if bc.node_id not in node_ids:
                raise ValueError(f"境界条件の節点ID {bc.node_id} が存在しません")
        for nl in self.nodal_loads:
            if nl.node_id not in node_ids:
                raise ValueError(f"節点荷重の節点ID {nl.node_id} が存在しません")
        for dl in self.distributed_loads:
            if dl.element_id not in elem_ids:
                raise ValueError(f"分布荷重の要素ID {dl.element_id} が存在しません")
        return self

    def node_index(self) -> dict[str, int]:
        return {n.id: i for i, n in enumerate(self.nodes)}


class ElementEndForces(BaseModel):
    """要素両端の局所断面力。"""

    node_i: list[float] = Field(..., description="[N, Vy, Vz, Tx, My, Mz] @ node i")
    node_j: list[float] = Field(..., description="[N, Vy, Vz, Tx, My, Mz] @ node j")


class AnalysisResult(BaseModel):
    """解析結果。"""

    displacements: dict[str, list[float]] = Field(..., description="節点変位（全体座標、6自由度）")
    reactions: dict[str, list[float]] = Field(..., description="支点反力（全体座標、6自由度）")
    element_forces: dict[str, ElementEndForces] = Field(..., description="要素局所断面力")
    element_max_stress_pa: dict[str, float] = Field(..., description="要素最大法線応力 [Pa]")
    residual: float = Field(..., description="縮約系の相対後退誤差")
    condition_number: float = Field(..., description="縮約剛性マトリクスの条件数 κ2")
    global_stiffness: list[list[float]] | None = Field(
        default=None, description="全体剛性マトリクス（オプション）"
    )
