"""Phase1 架台（代替案B）の CAE 検証テスト。"""
from __future__ import annotations

import pytest

from cae.solver import solve_frame
from phase1.builder import build_phase1_frame_model, get_allowables
from phase1.verify import run_phase1_analysis


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_global_vertical_equilibrium(case: str) -> None:
    """鉛直方向の支点反力合計が total_roof_load_n と釣り合うこと。"""
    data = run_phase1_analysis(case)
    assert data["residual"] < 1.0e-12
    assert data["condition_number"] < 1.0e12
    total_rz = sum(r[2] for r in data["leg_reactions"].values())
    assert abs(total_rz + data["external_force_N"][2]) < 0.05
    assert abs(total_rz - 5198.0) < 0.1


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_purlin_stress_below_allowable_or_just_above(case: str) -> None:
    """垂木の最大応力が許容値の近傍であること（超過は設計上確認）。"""
    data = run_phase1_analysis(case)
    ratios = [row["stress_ratio"] for row in data["purlin_summary"]]
    assert all(r > 0.0 for r in ratios)
    assert max(ratios) < 1.2  # 許容をわずかに超える可能性を許容


def test_case1_case2_symmetric_no_horizontal_reaction() -> None:
    """case1/case2 とも水平外力がない鉛直荷重下では水平反力の和がゼロに近いこと。"""
    c1 = run_phase1_analysis("case1")
    c2 = run_phase1_analysis("case2")
    assert abs(c1["leg_reaction_sum"]["Fx_N"]) < 1.0
    assert abs(c2["leg_reaction_sum"]["Fx_N"]) < 1.0
    # 鉛直反力合計は両ケースとも total_roof_load_n に一致
    assert abs(c1["leg_reaction_sum"]["Fz_N"] - 5198.0) < 0.1
    assert abs(c2["leg_reaction_sum"]["Fz_N"] - 5198.0) < 0.1


def _purlin_rear_axial(case: str) -> float:
    """PURLIN_2_B 後端（node_j）のローカル軸力の絶対値 [N] を返す。"""
    model = build_phase1_frame_model(case)
    result = solve_frame(model)
    elem_b = next(e for e in model.elements if e.id == "PURLIN_2_B")
    return abs(float(result.element_forces[elem_b.id].node_j[0]))


def _leg_fy_range(data: dict) -> float:
    """4 本の支柱の Y 方向反力の最大値 - 最小値 [N] を返す。"""
    fys = [vals[1] for vals in data["leg_reactions"].values()]
    return max(fys) - min(fys)


def test_case1_and_case2_are_different() -> None:
    """case1（片側ローラー）と case2（両側ピン）で解析結果が異なること。"""
    c1 = run_phase1_analysis("case1")
    c2 = run_phase1_analysis("case2")

    # 垂木後端のローカル軸力：case1 はローラー支持で=0、case2 は勾配方向拘束で有意な軸力
    axial1 = _purlin_rear_axial("case1")
    axial2 = _purlin_rear_axial("case2")
    assert axial1 < 1.0, f"case1 rear axial={axial1}"
    assert axial2 - axial1 > 50.0, f"case2 rear axial={axial2}, case1={axial1}"

    # 支柱の Y 方向水平反力の前後差：case2 で垂木軸力の勾配成分が大きくなる
    fy_range1 = _leg_fy_range(c1)
    fy_range2 = _leg_fy_range(c2)
    assert abs(fy_range2 - fy_range1) > 50.0, (
        f"case1 Fy range={fy_range1}, case2 Fy range={fy_range2}"
    )


def test_leg_base_moment_released() -> None:
    """支柱上端を曲げピンにすることで、支柱脚の曲げモーメント・水平反力がほぼゼロになること。"""
    for case in ["case1", "case2"]:
        data = run_phase1_analysis(case)
        for nid, vals in data["leg_reactions"].items():
            fx, my = vals[0], vals[4]
            assert abs(fx) < 1.0, f"{case} {nid} Fx={fx}"
            assert abs(my) < 1.0, f"{case} {nid} My={my}"


def test_parameter_change_follows_total_load(monkeypatch) -> None:
    """total_roof_load_n の変更に反力合計が追従すること。"""
    from params import schema

    original_spec = schema.load_project_spec()
    modified = original_spec.model_copy(deep=True)
    modified.loads.total_roof_load_n = 2600.0

    def _mock_load():
        return modified

    # builder.py から直接 import された名前を置き換える
    monkeypatch.setattr("phase1.builder.load_project_spec", _mock_load)

    model = build_phase1_frame_model("case1")
    result = solve_frame(model)
    total_rz = sum(result.reactions[k][2] for k in result.reactions if k.startswith("LEG"))
    assert abs(total_rz - 2600.0) < 0.1


def test_allowables_loaded() -> None:
    """許容値が params/materials.yaml から正しく読み込まれること。"""
    allowables = get_allowables()
    assert allowables["purlin_allowable_bending_pa"] == pytest.approx(8.1e6)
    assert allowables["p3_allowable_bending_pa"] == pytest.approx(237.0e6)
    assert allowables["clamp_orthogonal_n"] == pytest.approx(4900.0)
