"""Small-displacement beam/truss analysis with unilateral supports.

Horizontal contact restraint is an idealized fixed constraint, not a friction check.
"""
from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field, model_validator

from .models import (
    BeamElement,
    BoundaryCondition,
    DistributedLoad,
    ElementEndForces,
    NodalLoad,
    Node,
)
from .solver import (
    SingularStiffnessError,
    UnconstrainedRotationError,
    _backward_error,
    _condensed_element_matrices,
    _equivalent_nodal_load_local,
    _local_stiffness,
    _max_normal_stress,
    _rotation_matrix,
    _scaled_min_eigenvalue,
    _transformation_matrix,
)

_FORCE_TOL_N = 1.0e-9
_DISPLACEMENT_TOL_M = 1.0e-12


class UnilateralConvergenceError(RuntimeError):
    """The active set cycled, failed validation, or did not converge."""


class TrussElement(BaseModel):
    id: str
    node_i_id: str
    node_j_id: str
    ea_n: float = Field(gt=0, allow_inf_nan=False)
    tension_only: bool = False


class CompressionSupport(BaseModel):
    node_id: str
    restrain_horizontal_when_active: bool = False


class UnilateralFrameModel(BaseModel):
    nodes: list[Node]
    beam_elements: list[BeamElement] = Field(default_factory=list)
    truss_elements: list[TrussElement] = Field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = Field(default_factory=list)
    compression_supports: list[CompressionSupport] = Field(default_factory=list)
    nodal_loads: list[NodalLoad] = Field(default_factory=list)
    distributed_loads: list[DistributedLoad] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_model(self) -> UnilateralFrameModel:
        node_ids = [n.id for n in self.nodes]
        elements = [*self.beam_elements, *self.truss_elements]
        if not node_ids or len(set(node_ids)) != len(node_ids):
            raise ValueError("nodes must be nonempty and have unique IDs")
        if len({e.id for e in elements}) != len(elements):
            raise ValueError("element IDs must be unique")
        coords = {n.id: n.coordinates() for n in self.nodes}
        if not all(np.isfinite(x).all() for x in coords.values()):
            raise ValueError("node coordinates must be finite")
        for elem in elements:
            if elem.node_i_id not in coords or elem.node_j_id not in coords:
                raise ValueError(f"unknown node in element {elem.id}")
            length_m = float(np.linalg.norm(coords[elem.node_j_id] - coords[elem.node_i_id]))
            if not math.isfinite(length_m) or length_m <= 0:
                raise ValueError(f"invalid length for element {elem.id}")
        for beam in self.beam_elements:
            values = [beam.roll_rad, beam.material.youngs_modulus_pa,
                      beam.material.shear_modulus_pa, beam.section.area_m2,
                      beam.section.moment_of_inertia_y_m4, beam.section.moment_of_inertia_z_m4,
                      beam.section.torsional_constant_m4]
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite beam property in {beam.id}")
        support_ids = [s.node_id for s in self.compression_supports]
        if len(set(support_ids)) != len(support_ids):
            raise ValueError("duplicate compression support")
        for item in [*self.boundary_conditions, *self.compression_supports, *self.nodal_loads]:
            if item.node_id not in coords:
                raise ValueError(f"unknown node {item.node_id}")
        # A permanently fixed vertical DOF makes the contact reaction indeterminate.
        if any(bc.uz and bc.node_id in support_ids for bc in self.boundary_conditions):
            raise ValueError("contact vertical DOF is already permanently restrained")
        beam_ids = {e.id for e in self.beam_elements}
        for load in self.distributed_loads:
            if load.element_id not in beam_ids or not np.isfinite(load.vector()).all():
                raise ValueError("distributed loads require a known beam and finite values")
        if not all(np.isfinite(load.vector()).all() for load in self.nodal_loads):
            raise ValueError("nodal loads must be finite")
        return self


class UnilateralResult(BaseModel):
    displacements: dict[str, list[float]]
    reactions: dict[str, list[float]]
    element_forces: dict[str, ElementEndForces] = Field(default_factory=dict)
    element_max_stress_pa: dict[str, float] = Field(default_factory=dict)
    truss_axial_forces_n: dict[str, float]
    truss_active: dict[str, bool]
    support_active: dict[str, bool]
    required_friction_coefficients: dict[str, float | None]
    iterations: int
    residual: float


def _geometry(node_i: Node, node_j: Node) -> tuple[float, np.ndarray]:
    delta_m = node_j.coordinates() - node_i.coordinates()
    length_m = float(np.linalg.norm(delta_m))
    if not math.isfinite(length_m) or length_m <= 0:
        raise ValueError("truss length must be finite and positive")
    return length_m, delta_m / length_m


def truss_stiffness_global(node_i: Node, node_j: Node, ea_n: float) -> np.ndarray:
    if not math.isfinite(ea_n) or ea_n <= 0:
        raise ValueError("EA must be finite and positive")
    length_m, direction = _geometry(node_i, node_j)
    axial = (ea_n / length_m) * np.outer(direction, direction)
    k = np.zeros((12, 12))
    k[:3, :3] = axial
    k[:3, 6:9] = -axial
    k[6:9, :3] = -axial
    k[6:9, 6:9] = axial
    if not np.isfinite(k).all():
        raise ValueError("truss stiffness is not finite")
    return k



def _beam_data(model, elem, nodes):
    """Build the same local loads and release condensation for assembly and recovery."""
    length_m, direction = _geometry(nodes[elem.node_i_id], nodes[elem.node_j_id])
    rotation = _rotation_matrix(direction, elem.roll_rad)
    transform = _transformation_matrix(rotation)
    local_k = _local_stiffness(elem, length_m)
    q_local = np.zeros(4)
    for load in model.distributed_loads:
        if load.element_id == elem.id:
            q = load.vector()
            if load.coordinate_system == "global":
                q_local[:3] += rotation @ q[:3]
                q_local[3] += rotation[0, 0] * q[3]
            else:
                q_local += q
    f_local = _equivalent_nodal_load_local(length_m, q_local)
    condensed = _condensed_element_matrices(local_k, f_local, elem.released_local_dofs())
    return length_m, transform, local_k, q_local, f_local, condensed


def _assemble(model: UnilateralFrameModel):
    index = {node.id: i for i, node in enumerate(model.nodes)}
    nodes = {node.id: node for node in model.nodes}
    ndof = 6 * len(nodes)
    beam_k = np.zeros((ndof, ndof))
    force = np.zeros(ndof)
    beam_nodes: set[str] = set()

    def dofs(i: str, j: str) -> list[int]:
        return [*range(6 * index[i], 6 * index[i] + 6),
                *range(6 * index[j], 6 * index[j] + 6)]

    for elem in model.beam_elements:
        beam_nodes.update((elem.node_i_id, elem.node_j_id))
        _, transform, _, _, _, condensed = _beam_data(model, elem, nodes)
        condensed_k, condensed_f, _, _, retained, _ = condensed
        t_retained = transform[retained, :]
        edofs = dofs(elem.node_i_id, elem.node_j_id)
        beam_k[np.ix_(edofs, edofs)] += t_retained.T @ condensed_k @ t_retained
        force[edofs] += t_retained.T @ condensed_f
    for load in model.nodal_loads:
        start = 6 * index[load.node_id]
        force[start:start + 6] += load.vector()
    fixed = np.zeros(ndof, dtype=bool)
    for bc in model.boundary_conditions:
        start = 6 * index[bc.node_id]
        fixed[start:start + 6] |= bc.fixed_dofs()
    # Only the rotations of nodes with no beam may be removed.
    excluded = np.zeros(ndof, dtype=bool)
    for node in model.nodes:
        if node.id not in beam_nodes:
            start = 6 * index[node.id] + 3
            excluded[start:start + 3] = ~fixed[start:start + 3]
    if np.any(force[excluded] != 0):
        raise UnconstrainedRotationError("moment on an excluded rotation")
    truss_data = []
    for elem in model.truss_elements:
        ni, nj = nodes[elem.node_i_id], nodes[elem.node_j_id]
        length_m, direction = _geometry(ni, nj)
        truss_data.append((dofs(elem.node_i_id, elem.node_j_id),
                           truss_stiffness_global(ni, nj, elem.ea_n),
                           length_m, direction))
    if not np.isfinite(beam_k).all() or not np.isfinite(force).all():
        raise ValueError("non-finite stiffness or load")
    return index, beam_k, force, fixed, excluded, truss_data


def _solve_state(model, assembled, truss_active, support_active):
    index, beam_k, force, permanent, excluded, truss_data = assembled
    stiffness = beam_k.copy()
    for active, (dofs, k, _, _) in zip(truss_active, truss_data):
        if active:
            stiffness[np.ix_(dofs, dofs)] += k
    fixed = permanent.copy()
    for support, active in zip(model.compression_supports, support_active):
        if active:
            start = 6 * index[support.node_id]
            fixed[start + 2] = True
            if support.restrain_horizontal_when_active:
                fixed[start:start + 2] = True
    free = ~(fixed | excluded)
    displacement = np.zeros(len(force))
    residual = 0.0
    if np.any(free):
        k_ff = stiffness[np.ix_(free, free)]
        if _scaled_min_eigenvalue(k_ff) < 1.0e-13:
            raise SingularStiffnessError("singular or unstable stiffness matrix")
        try:
            displacement[free] = np.linalg.solve(k_ff, force[free])
        except np.linalg.LinAlgError as exc:
            raise SingularStiffnessError("stiffness solve failed") from exc
        residual = _backward_error(k_ff, displacement[free], force[free])
        if not math.isfinite(residual) or residual >= 1.0e-12:
            raise UnilateralConvergenceError("linear equilibrium residual too large")
    reaction = stiffness @ displacement - force
    if not np.isfinite(displacement).all() or not np.isfinite(reaction).all():
        raise UnilateralConvergenceError("non-finite solution")
    extension_m = []
    trial_force_n = []
    for elem, (dofs, _, length_m, direction) in zip(model.truss_elements, truss_data):
        u_e = displacement[dofs]
        extension = float(direction @ (u_e[6:9] - u_e[:3]))
        extension_m.append(extension)
        trial_force_n.append(elem.ea_n / length_m * extension)
    return displacement, reaction, residual, extension_m, trial_force_n


def _next_state(model, index, displacement, reaction, extension_m, trial_force_n,
                truss_active, support_active):
    next_truss = list(truss_active)
    next_support = list(support_active)
    for i, elem in enumerate(model.truss_elements):
        if elem.tension_only:
            if truss_active[i] and trial_force_n[i] < -_FORCE_TOL_N:
                next_truss[i] = False
            elif not truss_active[i] and extension_m[i] > _DISPLACEMENT_TOL_M:
                next_truss[i] = True
    for i, support in enumerate(model.compression_supports):
        z = 6 * index[support.node_id] + 2
        if support_active[i] and reaction[z] < -_FORCE_TOL_N:
            next_support[i] = False
        elif not support_active[i] and displacement[z] < -_DISPLACEMENT_TOL_M:
            next_support[i] = True
    return tuple(next_truss), tuple(next_support)


def solve_unilateral(model: UnilateralFrameModel, max_iterations: int = 100) -> UnilateralResult:
    """Solve simultaneous active-set updates; refuse cycles and mechanisms."""
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    # Revalidate in case an existing mutable Pydantic model was changed.
    model = UnilateralFrameModel.model_validate(model.model_dump())
    assembled = _assemble(model)
    index, _, force, permanent, _, _ = assembled
    truss_active = (True,) * len(model.truss_elements)
    support_active = (True,) * len(model.compression_supports)
    seen = set()
    for iteration in range(1, max_iterations + 1):
        state = (truss_active, support_active)
        if state in seen:
            raise UnilateralConvergenceError("active set cycle detected")
        seen.add(state)
        displacement, reaction, residual, extension_m, trial_force_n = _solve_state(
            model, assembled, truss_active, support_active
        )
        next_state = _next_state(model, index, displacement, reaction, extension_m,
                                 trial_force_n, truss_active, support_active)
        if next_state != state:
            truss_active, support_active = next_state
            continue

        # Validate the overall force and moment balance (including equivalent loads).
        total_force = np.zeros(3)
        total_moment = np.zeros(3)
        force_scale_n = 0.0
        moment_scale_nm = 0.0
        for node in model.nodes:
            base = 6 * index[node.id]
            f = force[base:base + 3] + reaction[base:base + 3]
            m = force[base + 3:base + 6] + reaction[base + 3:base + 6]
            total_force += f
            total_moment += m + np.cross(node.coordinates(), f)
            force_scale_n += float(np.linalg.norm(force[base:base + 3]))
            force_scale_n += float(np.linalg.norm(reaction[base:base + 3]))
            moment_scale_nm += float(np.linalg.norm(force[base + 3:base + 6]))
            moment_scale_nm += float(np.linalg.norm(reaction[base + 3:base + 6]))
            moment_scale_nm += float(np.linalg.norm(node.coordinates())) * (
                float(np.linalg.norm(force[base:base + 3]))
                + float(np.linalg.norm(reaction[base:base + 3]))
            )
        if (np.linalg.norm(total_force) > 1.0e-10 * max(1.0, force_scale_n)
                or np.linalg.norm(total_moment) > 1.0e-10 * max(1.0, moment_scale_nm)):
            raise UnilateralConvergenceError("global force or moment equilibrium failed")

        friction = {}
        for support, active in zip(model.compression_supports, support_active):
            if not active or not support.restrain_horizontal_when_active:
                continue
            base = 6 * index[support.node_id]
            # A permanent horizontal restraint shares the reaction and cannot be separated.
            if permanent[base] or permanent[base + 1]:
                friction[support.node_id] = None
                continue
            horizontal_n = float(np.linalg.norm(reaction[base:base + 2]))
            vertical_n = float(reaction[base + 2])
            if vertical_n > 0:
                friction[support.node_id] = horizontal_n / vertical_n
            elif horizontal_n > 0:
                friction[support.node_id] = float("inf")
            else:
                friction[support.node_id] = None
        element_forces = {}
        element_max_stress_pa = {}
        nodes = {node.id: node for node in model.nodes}
        for elem in model.beam_elements:
            length_m, transform, local_k, q_local, f_local, condensed = _beam_data(
                model, elem, nodes
            )
            _, _, k_sr, k_ss_inv, retained, released = condensed
            dofs = [*range(6 * index[elem.node_i_id], 6 * index[elem.node_i_id] + 6),
                    *range(6 * index[elem.node_j_id], 6 * index[elem.node_j_id] + 6)]
            u_retained = transform[retained, :] @ displacement[dofs]
            u_local = np.zeros(12)
            u_local[retained] = u_retained
            if released:
                u_local[released] = k_ss_inv @ (f_local[released] - k_sr @ u_retained)
            f_end = local_k @ u_local - f_local
            element_forces[elem.id] = ElementEndForces(
                node_i=f_end[:6].tolist(), node_j=f_end[6:].tolist()
            )
            element_max_stress_pa[elem.id] = _max_normal_stress(
                elem.section, f_end[:6], f_end[6:], q_local, length_m
            )
        return UnilateralResult(
            element_forces=element_forces,
            element_max_stress_pa=element_max_stress_pa,
            displacements={n.id: displacement[6 * index[n.id]:6 * index[n.id] + 6].tolist()
                           for n in model.nodes},
            reactions={n.id: reaction[6 * index[n.id]:6 * index[n.id] + 6].tolist()
                       for n in model.nodes},
            truss_axial_forces_n={e.id: float(f) if active else 0.0
                                  for e, f, active in zip(model.truss_elements, trial_force_n, truss_active)},
            truss_active={e.id: active for e, active in zip(model.truss_elements, truss_active)},
            support_active={s.node_id: active for s, active in zip(model.compression_supports, support_active)},
            required_friction_coefficients=friction,
            iterations=iteration,
            residual=residual,
        )
    raise UnilateralConvergenceError("maximum active-set iterations exceeded")
