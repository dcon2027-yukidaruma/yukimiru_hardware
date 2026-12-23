"""Validation of recorded provisional inputs, not structural verification."""

from pathlib import Path

import yaml


def test_provisional_inputs_are_explicit_and_keep_given_units():
    path = Path(__file__).resolve().parents[1] / "params" / "phase1_provisional.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["provisional"] is True
    assert data["analysis_status"] == "not_implemented"
    assert data["spf"]["young_modulus_mpa"] == 7000
    assert data["spf"]["allowable_bending_short_term_mpa"] == 12
    assert data["spf"]["allowable_shear_short_term_mpa"] == 1.2
    assert data["wind"]["reference_speed_m_s"] == 32
    assert data["wind"]["force_coefficient_uplift"] == -1.2
    assert data["wire"]["effective_area_mm2"] == 7.07
    assert data["wire"]["young_modulus_mpa"] == 70000
    assert data["wire"]["effective_area_mm2"] * data["wire"]["young_modulus_mpa"] == 494900
    assert data["wire"]["initial_tension_n"] == 0
    assert data["support"]["restrain_horizontal_when_active"] is True
    assert data["support"]["horizontal_friction_capacity"] is None
    assert data["support"]["analysis_status"].startswith("未実装")
