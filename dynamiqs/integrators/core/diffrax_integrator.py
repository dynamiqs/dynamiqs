from __future__ import annotations

import os
import warnings
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import cast

import diffrax as dx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from diffrax._custom_types import Args, RealScalarLike, Y
from jax import Array
from jaxtyping import PyTree, Scalar

from ..._checks import check_hermitian
from ..._utils import obj_type_str
from ...gradient import BackwardCheckpointed, Direct, Forward, Gradient, HigherOrder
from ...method import (
    Dopri5,
    Dopri8,
    Euler,
    Kvaerno3,
    Kvaerno5,
    Method,
    TimeEvolution,
    Tsit5,
    _DEAdaptiveStep,
    _DEFixedStep,
)
from ...options import Options
from ...progress_meter import AbstractProgressMeter
from ...progress_meter import to_diffrax as progress_meter_to_diffrax
from ...qarrays.dense_dataarray import DenseDataArray
from ...qarrays.sparsedia_dataarray import SparseDIADataArray
from ...result import MESolveResult, Result, SolveSaved, SteadyStateResult
from ...utils.general import expect, lindbladian_sparsedia_terms
from ...utils.vectorization import slindbladian, unvectorize, vectorize
from .abstract_integrator import BaseIntegrator
from .error_norm import error_norm
from .interaction_picture import frame_diagonal, from_frame, to_frame
from .interfaces import AbstractTimeInterface, MEInterface, SEInterface, SolveInterface
from .jump_clip_controller import JumpClipController
from .save_mixin import AbstractSaveMixin, PropagatorSaveMixin, SolveSaveMixin
from .unrolled_solvers import (
    UnrolledDopri5,
    UnrolledDopri8,
    UnrolledTsit5,
    _UnrolledERK,
)

# `jax.Inline.JAX_LATE` (jax >= 0.11) keeps a jitted function as one call in the
# jaxpr, so that JAX traces and differentiates it once, and inlines it into the
# StableHLO program. Named explicitly: jax 0.11.0 and 0.11.1 map `inline=True` to
# `JAX_EARLY`, which copies its equations into the jaxpr at every use, so that JAX
# transforms each copy again. Older versions, without `jax.Inline`, only have
# `inline=True`.
_INLINE = getattr(getattr(jax, 'Inline', None), 'JAX_LATE', True)

# The dimension from which mesolve fuses the DIA Lindbladian on CPU (on GPU, at every
# dimension): see `MESolveDiffraxIntegrator._are_operators_sparsedia`.
_MIN_DIMENSION_FUSED_ON_CPU = 160


def _cpu_threads() -> int:
    # the number of threads of XLA's CPU backend, which follows the CPU affinity
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


class FixedStepInfos(eqx.Module):
    nsteps: Array

    def __str__(self) -> str:
        if self.nsteps.ndim >= 1:
            # note: fixed step methods always make the same number of steps
            return f'{int(self.nsteps.mean())} steps | infos shape {self.nsteps.shape}'
        return f'{self.nsteps} steps'


class AdaptiveStepInfos(eqx.Module):
    nsteps: Array
    naccepted: Array
    nrejected: Array

    def __str__(self) -> str:
        if self.nsteps.ndim >= 1:
            return (
                f'avg. {self.nsteps.mean():.1f} steps ({self.naccepted.mean():.1f}'
                f' accepted, {self.nrejected.mean():.1f} rejected) | infos shape'
                f' {self.nsteps.shape}'
            )
        return (
            f'{self.nsteps} steps ({self.naccepted} accepted,'
            f' {self.nrejected} rejected)'
        )


def _saveat(ts: Array, save: Callable, y0: PyTree) -> tuple[dx.SaveAt, Callable]:
    """Diffrax's SaveAt of dynamiqs (`save(t, y)` at each time of `ts`, and the last
    state), and the function that turns the saved values of a solution back into the
    outputs of `save` and the last state.
    """
    # On GPU, complex leaves are saved as (..., 2) arrays of real and imaginary parts.
    # Under vmap, Diffrax writes each saved value into its buffer with a scatter,
    # which XLA runs on GPU as a sequential loop over the batch for complex dtypes: on
    # an A100, 3.6 ms per save point at batch 255, against 14 us for a real dtype. On
    # CPU the split only adds a copy per save (up to 7% slower). The split and its
    # inverse below both follow this one flag.
    split = jax.default_backend() == 'gpu'
    structures = (jax.eval_shape(save, ts[0], y0), jax.eval_shape(lambda y: y, y0))
    # which leaves of each saved tree are complex: the split and the restore both
    # follow this, so they cannot disagree
    complex_leaves = [
        [jnp.issubdtype(x.dtype, jnp.complexfloating) for x in jtu.tree_leaves(s)]
        for s in structures
    ]

    def to_saved(tree: PyTree, is_complex: list[bool]) -> list[Array]:
        leaves = jtu.tree_leaves(tree)
        if not split:
            return leaves
        return [
            jnp.stack([x.real, x.imag], axis=-1) if c else x
            for x, c in zip(leaves, is_complex, strict=True)
        ]

    def from_saved(
        saved: list[Array], structure: PyTree, is_complex: list[bool]
    ) -> PyTree:
        leaves = saved
        if split:
            leaves = [
                jax.lax.complex(x[..., 0], x[..., 1]).astype(s.dtype) if c else x
                for x, s, c in zip(
                    saved, jtu.tree_leaves(structure), is_complex, strict=True
                )
            ]
        return jtu.tree_unflatten(jtu.tree_structure(structure), leaves)

    def restore(ys: tuple) -> tuple[PyTree, PyTree]:
        return tuple(
            from_saved(*args)
            for args in zip(ys, structures, complex_leaves, strict=True)
        )

    subsaveat_a = dx.SubSaveAt(
        ts=ts,
        fn=lambda t, y, args: to_saved(save(t, y), complex_leaves[0]),  # noqa: ARG005
    )
    subsaveat_b = dx.SubSaveAt(
        t1=True,
        fn=lambda t, y, args: to_saved(y, complex_leaves[1]),  # noqa: ARG005
    )
    return dx.SaveAt(subs=[subsaveat_a, subsaveat_b]), restore


class _PIDController(dx.PIDController):
    # Two changes to Diffrax's controller.
    #
    # Diffrax's controller never shrinks the step after an accepted step. When
    # stability limits the step (a large Hilbert space, a strong dissipation), the
    # error then grows from step to step until a step is rejected, again and again.
    # This controller also shrinks the step after an accepted step whose error is
    # about to reach the tolerance. The factor has the formula of Diffrax's I
    # controller, `safety * error**(-1 / order)`, which is then between `safety` and
    # 1. The shrunk step is not clipped to `dtmin`, which dynamiqs does not set.
    # It reads Diffrax's controller state, whose first entry is one over the scaled
    # error of the last accepted step: `test_step_after_accepted_step` fails if a
    # Diffrax release changes it.
    #
    # It also retries a rejected step with an earlier end. When the step is only a
    # few ULP of the time (a short, strong `dq.pwc` bin late in a float32 time axis),
    # Diffrax's factor times its length can round back to the same end, and the same
    # step is then rejected until `max_steps`.

    def adapt_step_size(
        self,
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        y1_candidate: Y,
        args: Args,
        y_error: Y | None,
        error_order: RealScalarLike,
        controller_state: tuple,
    ) -> tuple:
        keep_step, next_t0, next_t1, made_jump, state, result = super().adapt_step_size(
            t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state
        )
        # one over the scaled error of this step, if it is accepted (Diffrax stores 1
        # for a zero error: no shrink), and of the last accepted step before it
        inv_error, prev_inv_error = state[0], controller_state[0]
        order = error_order if self.error_order is None else self.error_order
        # if the last two accepted steps have the same size and the error keeps
        # growing at the same rate, the next step of that size has an error of
        # error**2 / prev_error: shrink the step if it reaches 1
        shrink = keep_step & (inv_error > 1) & (inv_error**2 <= prev_inv_error)
        factor = jnp.minimum(self.safety * inv_error ** (1 / order), 1.0)
        factor = jax.lax.stop_gradient(factor).astype(jnp.result_type(next_t1))
        shrunk_t1 = next_t0 + (next_t1 - next_t0) * factor
        next_t1 = jnp.where(shrink, shrunk_t1, next_t1)
        # at least one ULP shorter than the rejected step, but not empty: an empty
        # step has no error and can't grow again
        retry_t1 = jnp.minimum(next_t1, eqxi.prevbefore(t1))
        retry_t1 = jnp.maximum(retry_t1, eqxi.nextafter(next_t0))
        next_t1 = jnp.where(keep_step, next_t1, retry_t1)
        return keep_step, next_t0, next_t1, made_jump, state, result


def pid_controller(method: _DEAdaptiveStep) -> dx.PIDController:
    return _PIDController(
        rtol=method.rtol,
        atol=method.atol,
        safety=method.safety_factor,
        factormin=method.min_factor,
        factormax=method.max_factor,
        # rejects the failed steps on complex states, which Diffrax up to at least
        # 0.7.2 turns into a NaN step size (see `error_norm`)
        norm=error_norm,
    )


class DiffraxIntegrator(BaseIntegrator, AbstractSaveMixin, AbstractTimeInterface):
    """Integrator using the Diffrax library."""

    diffrax_solver: dx.AbstractSolver
    fixed_step: bool

    @property
    def stepsize_controller(self) -> dx.AbstractStepSizeController:
        if self.fixed_step:
            return dx.ConstantStepSize()

        else:
            controller = pid_controller(cast(_DEAdaptiveStep, self.method))

            # Clip the steps to the discontinuities of the vector field (e.g. the
            # boundaries of a piecewise constant Hamiltonian). Without this, the
            # adaptive controller must discover each discontinuity by rejecting
            # steps.
            disc_ts = self.discontinuity_ts
            jump_ts = disc_ts if disc_ts.size > 0 else None
            return JumpClipController(controller, jump_ts=jump_ts)

    @property
    def dt0(self) -> float | None:
        if self.fixed_step:
            method = cast(_DEFixedStep, self.method)
            return method.dt
        return None

    @property
    def max_steps(self) -> int:
        if self.fixed_step:
            # TODO: fix hard-coded max_steps for fixed methods
            return 100_000
        else:
            return cast(_DEAdaptiveStep, self.method).max_steps

    @property
    @abstractmethod
    def terms(self) -> dx.AbstractTerm:
        pass

    @property
    def adjoint(self) -> dx.AbstractAdjoint:
        if self.gradient is None:
            return dx.RecursiveCheckpointAdjoint()
        elif isinstance(self.gradient, BackwardCheckpointed):
            return dx.RecursiveCheckpointAdjoint(self.gradient.ncheckpoints)
        elif isinstance(self.gradient, Forward):
            return dx.ForwardMode()
        elif isinstance(self.gradient, Direct | HigherOrder):
            return dx.DirectAdjoint()
        else:
            raise TypeError(f'Unknown gradient type {obj_type_str(self.gradient)}.')

    @property
    def solver(self) -> dx.AbstractSolver:
        # the unrolled solvers adapt to the gradient
        if isinstance(self.diffrax_solver, _UnrolledERK):
            return replace(self.diffrax_solver, gradient=self.gradient)
        return self.diffrax_solver

    def diffeqsolve(
        self,
        t0: Scalar,
        t1: Scalar,
        y0: PyTree,
        saveat: dx.SaveAt,
        event: dx.Event | None = None,
        dtmax: float | None = None,
        throw: bool = True,
    ) -> dx.Solution:
        with warnings.catch_warnings():
            # TODO: remove once complex support is stabilized in diffrax
            warnings.simplefilter('ignore', UserWarning)

            # === prepare stepsize controller
            stepsize_controller = self.stepsize_controller
            if dtmax is not None:
                # Diffrax's ClipStepSizeController and PIDController have different
                # APIs for setting dtmax, so we need to handle them separately
                get_dtmax = (
                    (lambda c: c.controller.dtmax)
                    if isinstance(stepsize_controller, dx.ClipStepSizeController)
                    else (lambda c: c.dtmax)
                )
                stepsize_controller = eqx.tree_at(
                    get_dtmax, stepsize_controller, dtmax, is_leaf=lambda x: x is None
                )

            # === end the solve just before a jump at t1
            # For a jump at t1 or one ULP before, Diffrax stops without saving at t1
            # and the state saved there stays `inf` (diffrax issue #791). So the solve
            # ends one ULP before such a jump, and the later save times move onto this
            # end. This also avoids the steps Diffrax rejects before such a jump (74
            # steps against 16 on a two-bin pwc ending at the last save time).
            # To remove once Diffrax fixes both: the strict xfail
            # `test_diffrax_saves_at_jump_at_t1` then fails. Raise the `diffrax` lower
            # bound, then remove this block, its counterpart in `event_integrator.py`
            # and that test.
            if not self.fixed_step and self.discontinuity_ts.size > 0:
                jump_ts = self.discontinuity_ts
                # `prevbefore` needs a float, and the save times can be integers
                t1 = jnp.asarray(t1, jnp.result_type(t1, float))
                t1_value = jax.lax.stop_gradient(t1)
                at_end = (jump_ts >= eqxi.prevbefore(t1_value)) & (jump_ts <= t1_value)
                # a solve that starts in the last ULP would otherwise end before t0
                at_end = at_end & (jump_ts > t0)
                end = jnp.min(jnp.where(at_end, eqxi.prevbefore(jump_ts), t1_value))
                t1 = t1 + jax.lax.stop_gradient(end - t1)
                is_sub = lambda x: isinstance(x, dx.SubSaveAt)
                saveat = eqx.tree_at(
                    lambda s: [
                        sub.ts
                        for sub in jtu.tree_leaves(s.subs, is_leaf=is_sub)
                        if sub.ts is not None
                    ],
                    saveat,
                    replace_fn=lambda ts: jnp.minimum(ts, t1),
                )

            # === jit the vector field: Diffrax and the unrolled solvers evaluate it
            # several times (per stage, in init, for shapes), and JAX then traces and
            # differentiates it once; it is inlined when lowered, so XLA compiles the
            # same program
            terms = self.terms
            if isinstance(terms, dx.ODETerm):
                terms = eqx.tree_at(
                    lambda term: term.vector_field,
                    terms,
                    jax.jit(terms.vector_field, inline=_INLINE),
                )

            # === solve differential equation with diffrax
            return dx.diffeqsolve(
                terms,
                self.solver,
                t0=t0,
                t1=t1,
                dt0=self.dt0,
                y0=y0,
                saveat=saveat,
                stepsize_controller=stepsize_controller,
                adjoint=self.adjoint,
                event=event,
                max_steps=self.max_steps,
                throw=throw,
                progress_meter=progress_meter_to_diffrax(
                    cast(AbstractProgressMeter, self.options.progress_meter)
                ),
            )

    def run(self) -> Result:
        # === prepare diffrax arguments: save the solution regularly, and the last state
        saveat, restore = _saveat(self.ts, self.save, self.y0)

        # === solve differential equation
        solution = self.diffeqsolve(self.t0, self.t1, self.y0, saveat)

        # === collect and return results
        saved = self.postprocess_saved(*restore(cast(tuple, solution.ys)))
        return self.result(saved, infos=self.infos(solution.stats))

    def infos(self, stats: dict[str, Array]) -> PyTree:
        if self.fixed_step:
            return FixedStepInfos(stats['num_steps'])
        else:
            return AdaptiveStepInfos(
                stats['num_steps'],
                stats['num_accepted_steps'],
                stats['num_rejected_steps'],
            )


def call_diffeqsolve(
    ts: Array,
    y0: PyTree,
    terms: dx.AbstractTerm,
    method: Method,
    gradient: Gradient | None,
    options: Options,
    discontinuity_ts: Array,
    event: dx.Event | None = None,
    save: Callable | None = None,
    dtmax: float | None = None,
) -> dx.Solution:
    # === define custom diffrax integrator
    class BasicDiffraxIntegrator(DiffraxIntegrator):
        @property
        def terms(self) -> dx.AbstractTerm:
            return terms

        @property
        def discontinuity_ts(self) -> Array:
            return discontinuity_ts

        def save(self, t: Scalar, y: PyTree) -> PyTree:
            pass

        def postprocess_saved(self, saved: PyTree, ylast: PyTree) -> PyTree:
            pass

    # === set Diffrax solver
    solvers: dict[type[Method], tuple[dx.AbstractSolver, bool]] = {
        Euler: (dx.Euler(), True),
        Dopri5: (UnrolledDopri5(), False),
        Dopri8: (UnrolledDopri8(), False),
        Tsit5: (UnrolledTsit5(), False),
        Kvaerno3: (dx.Kvaerno3(), False),
        Kvaerno5: (dx.Kvaerno5(), False),
    }
    diffrax_solver, fixed_step = solvers[type(method)]

    # === init integrator
    integrator = BasicDiffraxIntegrator(
        ts=ts,
        y0=y0,
        method=method,
        gradient=gradient,
        result_class=Result,
        options=options,
        diffrax_solver=diffrax_solver,
        fixed_step=fixed_step,
    )

    if save is None:
        save = lambda t, y: y  # noqa: ARG005
    saveat, restore = _saveat(ts, save, y0)

    # === run integrator
    solution = integrator.diffeqsolve(
        ts[0], ts[-1], y0, saveat, event=event, dtmax=dtmax
    )
    return eqx.tree_at(lambda s: s.ys, solution, restore(cast(tuple, solution.ys)))


class SEDiffraxIntegrator(DiffraxIntegrator, SEInterface):
    """Integrator solving the Schrödinger equation with Diffrax."""

    @property
    def terms(self) -> dx.AbstractTerm:
        # define Schrödinger term d|psi>/dt = - i H |psi>
        vector_field = lambda t, y, _: -1j * self.H(t) @ y
        return dx.ODETerm(vector_field)


class SEPropagatorDiffraxIntegrator(SEDiffraxIntegrator, PropagatorSaveMixin):
    """Integrator computing the propagator of the Schrödinger equation using the Diffrax
    library.
    """


sepropagator_euler_integrator_constructor = partial(
    SEPropagatorDiffraxIntegrator, diffrax_solver=dx.Euler(), fixed_step=True
)
sepropagator_dopri5_integrator_constructor = partial(
    SEPropagatorDiffraxIntegrator, diffrax_solver=UnrolledDopri5(), fixed_step=False
)
sepropagator_dopri8_integrator_constructor = partial(
    SEPropagatorDiffraxIntegrator, diffrax_solver=UnrolledDopri8(), fixed_step=False
)
sepropagator_tsit5_integrator_constructor = partial(
    SEPropagatorDiffraxIntegrator, diffrax_solver=UnrolledTsit5(), fixed_step=False
)
sepropagator_kvaerno3_integrator_constructor = partial(
    SEPropagatorDiffraxIntegrator, diffrax_solver=dx.Kvaerno3(), fixed_step=False
)
sepropagator_kvaerno5_integrator_constructor = partial(
    SEPropagatorDiffraxIntegrator, diffrax_solver=dx.Kvaerno5(), fixed_step=False
)


class SESolveDiffraxIntegrator(SEDiffraxIntegrator, SolveSaveMixin, SolveInterface):
    """Integrator computing the time evolution of the Schrödinger equation using the
    Diffrax library.
    """


sesolve_euler_integrator_constructor = partial(
    SESolveDiffraxIntegrator, diffrax_solver=dx.Euler(), fixed_step=True
)
sesolve_dopri5_integrator_constructor = partial(
    SESolveDiffraxIntegrator, diffrax_solver=UnrolledDopri5(), fixed_step=False
)
sesolve_dopri8_integrator_constructor = partial(
    SESolveDiffraxIntegrator, diffrax_solver=UnrolledDopri8(), fixed_step=False
)
sesolve_tsit5_integrator_constructor = partial(
    SESolveDiffraxIntegrator, diffrax_solver=UnrolledTsit5(), fixed_step=False
)
sesolve_kvaerno3_integrator_constructor = partial(
    SESolveDiffraxIntegrator, diffrax_solver=dx.Kvaerno3(), fixed_step=False
)
sesolve_kvaerno5_integrator_constructor = partial(
    SESolveDiffraxIntegrator, diffrax_solver=dx.Kvaerno5(), fixed_step=False
)


class MESolveDiffraxIntegrator(
    DiffraxIntegrator, MEInterface, SolveSaveMixin, SolveInterface
):
    """Integrator computing the time evolution of the Lindblad master equation using the
    Diffrax library.
    """

    @property
    def terms(self) -> dx.AbstractTerm:
        # define Lindblad term drho/dt

        # The Lindblad equation for a single loss channel is:
        # (1) drho/dt = -i [H, rho] + L @ rho @ Ld - 0.5 Ld @ L @ rho - 0.5 rho @ Ld @ L
        # An alternative but similar equation is:
        # (2) drho/dt = (-i H @ rho + 0.5 L @ rho @ Ld - 0.5 Ld @ L @ rho) + h.c.
        # While (1) and (2) are equivalent assuming that rho is hermitian, they differ
        # once you take into account numerical errors.
        # Decomposing rho = rho_s + rho_a with Hermitian rho_s and anti-Hermitian rho_a,
        # we get that:
        #  - if rho evolves according to (1), both rho_s and rho_a also evolve
        #    according to (1);
        #  - if rho evolves according to (2), rho_s evolves closely to (1) up
        #    to a constant error that depends on rho_a (which is small up to numerical
        #    precision), while rho_a is strictly constant.
        # In practice, we use (2) if `options.assume_hermitian = True` because it
        # involves fewer matrix multiplications, and is thus more efficient with only
        # a negligible numerical error induced on the dynamics. If however
        # `options.assume_hermitian = False`, we resort back to (1).
        # Implicit solvers always use (1): (2) is not holomorphic in rho (it contains
        # rho†), but their Newton iterations use the complex Jacobian of the vector
        # field, which only exists for a holomorphic one. With (2) this Jacobian is
        # wrong and the iterations converge slowly or diverge.

        # When H and the jump operators are in sparse DIA format, we use (1) in both
        # cases (also holomorphic, for implicit solvers), computed by
        # `lindbladian_sparsedia_terms`. It takes one fused pass over rho, or a few
        # when its terms read many shifted copies of rho. Each product of (2), and its
        # transpose, takes its own pass.

        def vector_field_unvec_sparsedia(t, y, _):  # noqa: ANN001, ANN202
            L, H = self.L(t), self.H(t)
            half_LdL = 0.5 * sum([_L.dag() @ _L for _L in L])
            return lindbladian_sparsedia_terms(
                -1j * H - half_LdL, 1j * H - half_LdL, L, y
            )

        def vector_field_unvec_standard(t, y, _):  # noqa: ANN001, ANN202
            L, H = self.L(t), self.H(t)
            half_LdL = 0.5 * sum([_L.dag() @ _L for _L in L])
            nojump_term = (-1j * H - half_LdL) @ y + y @ (1j * H - half_LdL)
            jump_term = sum([_L @ y @ _L.dag() for _L in L])
            return nojump_term + jump_term

        def vector_field_unvec_hermitian(t, y, _):  # noqa: ANN001, ANN202
            L, H = self.L(t), self.H(t)
            Hnh = -1j * H - 0.5 * sum([_L.dag() @ _L for _L in L])
            tmp = Hnh @ y + 0.5 * sum([_L @ y @ _L.dag() for _L in L])
            return tmp + tmp.dag()

        def vector_field_vec(t, y, _):  # noqa: ANN001, ANN202
            L, H = self.L(t), self.H(t)
            return slindbladian(H, L) @ y

        if self.options.interaction_picture:
            return self._interaction_picture_terms()

        implicit = isinstance(self.diffrax_solver, dx.AbstractImplicitSolver)
        if self.options.vectorized:
            vector_field = vector_field_vec
        elif self._are_operators_sparsedia():
            vector_field = vector_field_unvec_sparsedia
        elif self.options.assume_hermitian and not implicit:
            vector_field = vector_field_unvec_hermitian
        else:
            vector_field = vector_field_unvec_standard

        return dx.ODETerm(vector_field)

    def _interaction_picture_terms(self) -> dx.AbstractTerm:
        # the Lindblad term with H -> H_I - D and L -> L_I, that is A_I + iD and
        # B_I - iD for A = -iH - LdL/2 and B = iH - LdL/2
        d = frame_diagonal(self.H, self.t0)
        fused = self._are_operators_sparsedia()

        def vector_field(t, y, _):  # noqa: ANN001, ANN202
            # the phases of the frame are not a tensor product: a composite operator
            # becomes a full matrix
            L, H = [_L._materialize() for _L in self.L(t)], self.H(t)._materialize()
            half_LdL = 0.5 * sum([_L.dag() @ _L for _L in L])
            operators = [-1j * H - half_LdL, 1j * H - half_LdL, *L]
            shifts = [1j, -1j, *[0.0] * len(L)]
            A, B, *L = to_frame(operators, shifts, d, t - self.t0)
            if fused:
                return lindbladian_sparsedia_terms(A, B, L, y)
            if self.options.assume_hermitian:
                tmp = A @ y + 0.5 * sum([_L @ y @ _L.dag() for _L in L])
                return tmp + tmp.dag()
            return A @ y + y @ B + sum([_L @ y @ _L.dag() for _L in L])

        return dx.ODETerm(vector_field)

    def _from_frame(self, t: Scalar, y: PyTree) -> PyTree:
        return from_frame(y, frame_diagonal(self.H, self.t0), t - self.t0)

    def _are_operators_sparsedia(self) -> bool:
        # whether H(t), the jump operators and the state allow the fused Lindbladian
        # (the layout of a time-qarray's value does not depend on t)
        # On CPU, the products run on one thread and the fused sum on several. On a
        # Xeon 8581C, for a driven cavity with one jump operator, the fused sum is
        # faster from n = 160 in single and double precision, also when other processes
        # share the cores (x0.80 at n = 192); below, it can be up to 12% slower. With
        # one thread, it is slower at every n: fuse only with several threads.
        backend, n = jax.default_backend(), self.y0.shape[-1]
        fused_on_cpu = (
            backend == 'cpu' and n >= _MIN_DIMENSION_FUSED_ON_CPU and _cpu_threads() > 1
        )
        if not (backend == 'gpu' or fused_on_cpu):
            return False
        t = self.ts[0]
        operators = [self.H(t), *self.L(t)]
        if self.options.interaction_picture:
            operators = [x._materialize() for x in operators]
        data = [getattr(x, 'data', None) for x in operators]
        return all(isinstance(x, SparseDIADataArray) for x in data) and isinstance(
            getattr(self.y0, 'data', None), DenseDataArray
        )

    def __post_init__(self):
        # convert y0 to a density matrix
        self.y0 = self.y0.todm()
        if self.options.assume_hermitian:
            self.y0 = check_hermitian(self.y0, 'y0')

        if self.options.vectorized:
            self.y0 = vectorize(self.y0)  # (n^2, 1)

    def save(self, t: Scalar, y: PyTree) -> SolveSaved:
        # TODO: implement bexpect for vectorized operators and convert at the end
        # instead of at each step
        if self.options.vectorized:
            y = unvectorize(y)
        if self.options.interaction_picture:
            y = self._from_frame(t, y)
        return super().save(t, y)

    def postprocess_saved(self, saved: SolveSaved, ylast: PyTree) -> SolveSaved:
        if self.options.vectorized:
            ylast = unvectorize(ylast)
        if self.options.interaction_picture:
            ylast = self._from_frame(self.t1, ylast)
        return super().postprocess_saved(saved, ylast)


mesolve_euler_integrator_constructor = partial(
    MESolveDiffraxIntegrator,
    diffrax_solver=dx.Euler(),
    fixed_step=True,
    result_class=MESolveResult,
)
mesolve_dopri5_integrator_constructor = partial(
    MESolveDiffraxIntegrator,
    diffrax_solver=UnrolledDopri5(),
    fixed_step=False,
    result_class=MESolveResult,
)
mesolve_dopri8_integrator_constructor = partial(
    MESolveDiffraxIntegrator,
    diffrax_solver=UnrolledDopri8(),
    fixed_step=False,
    result_class=MESolveResult,
)
mesolve_tsit5_integrator_constructor = partial(
    MESolveDiffraxIntegrator,
    diffrax_solver=UnrolledTsit5(),
    fixed_step=False,
    result_class=MESolveResult,
)
mesolve_kvaerno3_integrator_constructor = partial(
    MESolveDiffraxIntegrator,
    diffrax_solver=dx.Kvaerno3(),
    fixed_step=False,
    result_class=MESolveResult,
)
mesolve_kvaerno5_integrator_constructor = partial(
    MESolveDiffraxIntegrator,
    diffrax_solver=dx.Kvaerno5(),
    fixed_step=False,
    result_class=MESolveResult,
)


class MEPropagatorDiffraxIntegrator(
    DiffraxIntegrator, MEInterface, PropagatorSaveMixin
):
    """Integrator computing the propagator of the Lindblad master equation using the
    Diffrax library.
    """

    @property
    def terms(self) -> dx.AbstractTerm:
        # define vector field for Lindblad equation in superoperator form
        # drho/dt = \mathcal{L}(\rho)

        def vector_field(t, y, _):  # noqa: ANN001, ANN202
            L, H = self.L(t), self.H(t)
            return slindbladian(H, L) @ y

        return dx.ODETerm(vector_field)


mepropagator_euler_integrator_constructor = partial(
    MEPropagatorDiffraxIntegrator, diffrax_solver=dx.Euler(), fixed_step=True
)
mepropagator_dopri5_integrator_constructor = partial(
    MEPropagatorDiffraxIntegrator, diffrax_solver=UnrolledDopri5(), fixed_step=False
)
mepropagator_dopri8_integrator_constructor = partial(
    MEPropagatorDiffraxIntegrator, diffrax_solver=UnrolledDopri8(), fixed_step=False
)
mepropagator_tsit5_integrator_constructor = partial(
    MEPropagatorDiffraxIntegrator, diffrax_solver=UnrolledTsit5(), fixed_step=False
)
mepropagator_kvaerno3_integrator_constructor = partial(
    MEPropagatorDiffraxIntegrator, diffrax_solver=dx.Kvaerno3(), fixed_step=False
)
mepropagator_kvaerno5_integrator_constructor = partial(
    MEPropagatorDiffraxIntegrator, diffrax_solver=dx.Kvaerno5(), fixed_step=False
)


class SteadyStateInfos(eqx.Module):
    converged: Array
    time: Array
    steps: FixedStepInfos | AdaptiveStepInfos

    def __str__(self) -> str:
        if self.converged.ndim >= 1:
            nconverged = f'{self.converged.sum()}/{self.converged.size} converged'
            return f'{nconverged} | {self.steps}'
        status = 'converged' if self.converged else 'not converged'
        return f'{status} at t={self.time:.3g} | {self.steps}'


class SteadyStateDiffraxIntegrator(MESolveDiffraxIntegrator):
    """Integrator evolving the Lindblad master equation until its steady state using
    the Diffrax library.
    """

    time_evolution: TimeEvolution

    @property
    def adjoint(self) -> dx.AbstractAdjoint:
        # forward mode only, also without a gradient: reverse mode through the time
        # evolution is wrong at the tolerances the stopping criterion requires
        return dx.ForwardMode()

    def run(self) -> Result:
        # 2‖H‖ + 2Σ‖L_k‖² in spectral norm bounds the norm of the Lindbladian induced
        # by the Frobenius norm; the stopping criterion carries no gradient
        H = self.H(self.t0).to_jax()
        LdLs = [(L.dag() @ L).to_jax() for L in self.L(self.t0)]
        norm = 2 * jnp.abs(jnp.linalg.eigvalsh(H)).max()
        norm += 2 * sum(jnp.linalg.eigvalsh(LdL).max() for LdL in LdLs)
        method = self.time_evolution
        threshold = jax.lax.stop_gradient(method.atol + method.rtol * norm)

        vector_field = cast(dx.ODETerm, self.terms).vector_field

        def cond_fn(t, y, args, **kwargs):  # noqa: ANN001, ANN202
            residual = vector_field(t, y, args).to_jax()
            return jnp.linalg.norm(residual) <= threshold

        saveat = dx.SaveAt(t1=True)
        solution = self.diffeqsolve(
            self.t0, self.t1, self.y0, saveat, event=dx.Event(cond_fn), throw=False
        )

        # === collect and return results
        state = jtu.tree_map(lambda x: x[0], solution.ys)
        if self.options.vectorized:
            state = unvectorize(state)
        extra = self.options.save_extra(state) if self.options.save_extra else None
        Esave = None
        if self.Es is not None:
            Esave = jnp.stack([expect(E, state) for E in self.Es])
        saved = SolveSaved(state, extra, Esave)
        infos = SteadyStateInfos(
            converged=solution.result == dx.RESULTS.event_occurred,
            time=cast(Array, solution.ts)[0],
            steps=self.infos(solution.stats),
        )
        return self.result(saved, infos=infos)

    def result(self, saved: SolveSaved, infos: PyTree | None = None) -> Result:
        return self.result_class(
            self.ts, self.time_evolution, self.gradient, self.options, saved, infos
        )


steadystate_euler_integrator_constructor = partial(
    SteadyStateDiffraxIntegrator,
    diffrax_solver=dx.Euler(),
    fixed_step=True,
    result_class=SteadyStateResult,
)
steadystate_dopri5_integrator_constructor = partial(
    SteadyStateDiffraxIntegrator,
    diffrax_solver=UnrolledDopri5(),
    fixed_step=False,
    result_class=SteadyStateResult,
)
steadystate_dopri8_integrator_constructor = partial(
    SteadyStateDiffraxIntegrator,
    diffrax_solver=UnrolledDopri8(),
    fixed_step=False,
    result_class=SteadyStateResult,
)
steadystate_tsit5_integrator_constructor = partial(
    SteadyStateDiffraxIntegrator,
    diffrax_solver=UnrolledTsit5(),
    fixed_step=False,
    result_class=SteadyStateResult,
)
steadystate_kvaerno3_integrator_constructor = partial(
    SteadyStateDiffraxIntegrator,
    diffrax_solver=dx.Kvaerno3(),
    fixed_step=False,
    result_class=SteadyStateResult,
)
steadystate_kvaerno5_integrator_constructor = partial(
    SteadyStateDiffraxIntegrator,
    diffrax_solver=dx.Kvaerno5(),
    fixed_step=False,
    result_class=SteadyStateResult,
)
