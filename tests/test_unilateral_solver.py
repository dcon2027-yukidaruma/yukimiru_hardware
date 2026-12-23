"""Unilateral solver state transitions and invalid inputs."""
import numpy as np
import pytest

import cae.unilateral as unilateral
from cae.models import BeamElement, BoundaryCondition, DistributedLoad, Material, NodalLoad, Node, Section
from cae.solver import SingularStiffnessError, UnconstrainedRotationError
from cae.unilateral import (
    CompressionSupport,
    TrussElement,
    UnilateralConvergenceError,
    UnilateralFrameModel,
    solve_unilateral,
    truss_stiffness_global,
)


def node(name, x=0.0, z=0.0):
    return Node(id=name, x_m=x, y_m=0.0, z_m=z)


def transition_model():
    return UnilateralFrameModel(
        nodes=[node("a"), node("b", x=1), node("c", x=2)],
        truss_elements=[
            TrussElement(id="w1", node_i_id="a", node_j_id="c", ea_n=100, tension_only=True),
            TrussElement(id="w2", node_i_id="b", node_j_id="c", ea_n=100, tension_only=True),
        ],
        compression_supports=[CompressionSupport(node_id="a"), CompressionSupport(node_id="b")],
        boundary_conditions=[BoundaryCondition(node_id="c", ux=True, uy=True, uz=True)],
    )


def test_reactivation_and_recontact_controlled_states(monkeypatch):
    model = transition_model()
    observed = []

    def controlled(_model, _assembled, trusses, supports):
        observed.append((trusses, supports))
        displacement = np.zeros(18)
        reaction = np.zeros(18)
        if len(observed) == 1:
            reaction[2] = -2e-9
            extensions = [-1e-3, 0.0]
            trial = [-2e-9, 0.0]
        elif len(observed) == 2:
            displacement[2] = -2e-12
            reaction[8] = -2e-9
            extensions = [2e-12, -1e-3]
            trial = [1.0, -2e-9]
        else:
            extensions = [0.0, -1e-3]
            trial = [0.0, -1.0]
        return displacement, reaction, 0.0, extensions, trial

    monkeypatch.setattr(unilateral, "_solve_state", controlled)
    result = solve_unilateral(model, 5)
    assert observed == [((True, True), (True, True)), ((False, True), (False, True)),
                        ((True, False), (True, False))]
    assert result.truss_active == {"w1": True, "w2": False}
    assert result.support_active == {"a": True, "b": False}
    assert result.truss_axial_forces_n["w2"] == 0.0
    assert result.element_forces == {}
    assert result.element_max_stress_pa == {}


def test_cycle_is_detected_before_resolving_repeated_state(monkeypatch):
    model = transition_model()
    observed = []

    def controlled(_model, _assembled, trusses, supports):
        observed.append((trusses, supports))
        displacement = np.zeros(18)
        reaction = np.zeros(18)
        if trusses[0]:
            return displacement, reaction, 0.0, [-1.0, 0.0], [-1.0, 0.0]
        return displacement, reaction, 0.0, [1.0, 0.0], [1.0, 0.0]

    monkeypatch.setattr(unilateral, "_solve_state", controlled)
    with pytest.raises(UnilateralConvergenceError, match="cycle"):
        solve_unilateral(model, 10)
    assert len(observed) == 2


def test_maximum_iterations_and_invalid_limit(monkeypatch):
    model = transition_model()

    def controlled(*_args):
        return np.zeros(18), np.zeros(18), 0.0, [-1.0, 0.0], [-1.0, 0.0]

    monkeypatch.setattr(unilateral, "_solve_state", controlled)
    with pytest.raises(UnilateralConvergenceError, match="maximum"):
        solve_unilateral(model, 1)
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            solve_unilateral(model, value)


def test_mechanism_and_excluded_rotation_moment():
    model = UnilateralFrameModel(nodes=[node("a")])
    with pytest.raises(SingularStiffnessError):
        solve_unilateral(model, 3)
    model.nodal_loads = [NodalLoad(node_id="a", mx_nm=1)]
    with pytest.raises(UnconstrainedRotationError):
        solve_unilateral(model, 3)


def test_reject_invalid_input():
    with pytest.raises(ValueError):
        TrussElement(id="t", node_i_id="a", node_j_id="b", ea_n=float("nan"))
    with pytest.raises(ValueError):
        truss_stiffness_global(node("a"), node("b"), 1.0)
    with pytest.raises(ValueError):
        UnilateralFrameModel(nodes=[node("a"), node("a")])
    with pytest.raises(ValueError):
        UnilateralFrameModel(nodes=[node("a")], compression_supports=[CompressionSupport(node_id="x")])
    with pytest.raises(ValueError):
        UnilateralFrameModel(nodes=[node("a")], distributed_loads=[DistributedLoad(element_id="missing")])
    with pytest.raises(ValueError):
        UnilateralFrameModel(nodes=[node("a")], compression_supports=[CompressionSupport(node_id="a")],
                             boundary_conditions=[BoundaryCondition(node_id="a", uz=True)])


def test_truss_stiffness_all_blocks_and_rigid_translation():
    """A bar aligned with X has four nonzero EA/L entries and no rigid-motion force."""
    stiffness = truss_stiffness_global(node("a"), node("b", x=2), 500_000.0)
    expected = np.zeros((12, 12))
    expected[0, 0] = 250_000.0
    expected[6, 6] = 250_000.0
    expected[0, 6] = -250_000.0
    expected[6, 0] = -250_000.0
    np.testing.assert_allclose(stiffness, expected, rtol=0, atol=0)
    rigid_motion = np.zeros(12)
    rigid_motion[[0, 6]] = 1.0
    np.testing.assert_allclose(stiffness @ rigid_motion, 0, rtol=0, atol=0)


@pytest.mark.parametrize(
    "fx_n, fz_n, expected",
    [(3.0, -4.0, 0.75), (3.0, 0.0, float("inf")), (0.0, 0.0, None)],
)
def test_required_friction_coefficient(fx_n, fz_n, expected):
    model = UnilateralFrameModel(
        nodes=[node("a")],
        compression_supports=[CompressionSupport(node_id="a", restrain_horizontal_when_active=True)],
        nodal_loads=[NodalLoad(node_id="a", fx_n=fx_n, fz_n=fz_n)],
    )
    result = solve_unilateral(model, 3)
    assert result.required_friction_coefficients["a"] == expected


def test_beam_distributed_load_cantilever():
    material = Material(id="m", youngs_modulus_pa=200e9, shear_modulus_pa=80e9)
    section = Section(id="s", area_m2=0.01, moment_of_inertia_y_m4=1e-5,
                      moment_of_inertia_z_m4=1e-5, torsional_constant_m4=1e-5,
                      section_modulus_y_m3=1e-4, section_modulus_z_m3=1e-4)
    beam = BeamElement(id="beam", node_i_id="a", node_j_id="b", material=material, section=section)
    model = UnilateralFrameModel(
        nodes=[node("a"), node("b", x=2.0)], beam_elements=[beam],
        boundary_conditions=[BoundaryCondition(node_id="a", ux=True, uy=True, uz=True,
                                               rx=True, ry=True, rz=True)],
        distributed_loads=[DistributedLoad(element_id="beam", qz_n_m=-1000)],
    )
    result = solve_unilateral(model, 5)
    assert result.displacements["b"][2] == pytest.approx(-1000 * 2**4 / (8 * 200e9 * 1e-5))
    assert result.reactions["a"][2] == pytest.approx(2000)
    assert result.reactions["a"][4] == pytest.approx(-2000)
    assert result.element_forces["beam"].node_i == pytest.approx(
        [0, 2000, 0, 0, 0, 2000], rel=1e-10, abs=2e-7
    )
    assert result.element_forces["beam"].node_j == pytest.approx(
        [0, 0, 0, 0, 0, 0], abs=2e-7
    )
    assert result.element_max_stress_pa["beam"] == pytest.approx(2000 / 1e-4, rel=1e-10)


def test_released_simply_supported_beam_interior_stress():
    material = Material(id="m", youngs_modulus_pa=200e9, shear_modulus_pa=80e9)
    section = Section(id="s", area_m2=0.01, moment_of_inertia_y_m4=1e-5,
                      moment_of_inertia_z_m4=1e-5, torsional_constant_m4=1e-5,
                      section_modulus_y_m3=1e-4, section_modulus_z_m3=1e-4)
    beam = BeamElement(id="beam", node_i_id="a", node_j_id="b", material=material,
                       section=section, release_start_mz=True, release_end_mz=True)
    model = UnilateralFrameModel(
        nodes=[node("a"), node("b", x=2)], beam_elements=[beam],
        boundary_conditions=[
            BoundaryCondition(node_id="a", ux=True, uy=True, uz=True, rx=True, ry=True, rz=True),
            BoundaryCondition(node_id="b", ux=True, uy=True, rx=True, ry=True, rz=True),
        ],
        compression_supports=[CompressionSupport(node_id="b")],
        distributed_loads=[
            DistributedLoad(element_id="beam", qz_n_m=-600, coordinate_system="global"),
            DistributedLoad(element_id="beam", qy_n_m=-400, coordinate_system="local"),
        ],
    )
    result = solve_unilateral(model)
    assert result.support_active == {"b": True}
    assert result.reactions["a"][2] == pytest.approx(1000, rel=1e-10)
    assert result.reactions["b"][2] == pytest.approx(1000, rel=1e-10)
    assert result.element_forces["beam"].node_i == pytest.approx(
        [0, 1000, 0, 0, 0, 0], rel=1e-10, abs=2e-7
    )
    assert result.element_forces["beam"].node_j == pytest.approx(
        [0, 1000, 0, 0, 0, 0], rel=1e-10, abs=2e-7
    )
    assert result.element_max_stress_pa["beam"] == pytest.approx(500 / 1e-4, rel=1e-10)


def test_beam_outputs_after_support_lifts_off():
    material = Material(id="m", youngs_modulus_pa=200e9, shear_modulus_pa=80e9)
    section = Section(id="s", area_m2=0.01, moment_of_inertia_y_m4=1e-5,
                      moment_of_inertia_z_m4=1e-5, torsional_constant_m4=1e-5,
                      section_modulus_y_m3=1e-4, section_modulus_z_m3=1e-4)
    beam = BeamElement(id="beam", node_i_id="a", node_j_id="b", material=material, section=section)
    model = UnilateralFrameModel(
        nodes=[node("a"), node("b", x=2)], beam_elements=[beam],
        boundary_conditions=[BoundaryCondition(node_id="a", ux=True, uy=True, uz=True,
                                               rx=True, ry=True, rz=True)],
        compression_supports=[CompressionSupport(node_id="b")],
        distributed_loads=[DistributedLoad(element_id="beam", qz_n_m=-1000)],
        nodal_loads=[NodalLoad(node_id="b", fx_n=600, fz_n=4000)],
    )
    result = solve_unilateral(model)
    assert result.support_active == {"b": False}
    assert result.iterations == 2
    assert result.element_forces["beam"].node_i == pytest.approx(
        [-600, -2000, 0, 0, 0, -6000], rel=1e-10, abs=8e-7
    )
    assert result.element_forces["beam"].node_j == pytest.approx(
        [600, 4000, 0, 0, 0, 0], rel=1e-10, abs=8e-7
    )
    assert result.element_max_stress_pa["beam"] == pytest.approx(
        600 / 0.01 + 6000 / 1e-4, rel=1e-10
    )
