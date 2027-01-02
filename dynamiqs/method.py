from __future__ import annotations

from enum import Enum
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray
from optimistix import AbstractRootFinder

from ._utils import tree_str_inline
from .gradient import (
    BackwardCheckpointed,
    Direct,
    Forward,
    Gradient,
    HigherOrder,
    Implicit,
)
from .qarrays.qarray import QArray, QArrayLike
from .qarrays.utils import asqarray

__all__ = [
    'Dopri5',
    'Dopri8',
    'Euler',
    'EulerJump',
    'EulerMaruyama',
    'Expm',
    'JumpMonteCarlo',
    'DiffusiveMonteCarlo',
    'LinearSolver',
    'LowRank',
    'Kvaerno3',
    'Kvaerno5',
    'Rouchon1',
    'Rouchon2',
    'Rouchon3',
    'Tsit5',
    'Event',
    'TimeEvolution',
    'LyapunovGMRES',
    'Method',
]


_TupleGradient = tuple[type[Gradient], ...]


# === generic methods options
class Method(eqx.Module):
    """Base class of all methods.

    Every method of `dq.method` is an instance of this class, which is useful for type
    annotations.
    """

    # should be eqx.AbstractClassVar, but this conflicts with the __future__ imports
    SUPPORTED_GRADIENT: ClassVar[_TupleGradient]

    @classmethod
    def supports_gradient(cls, gradient: Gradient | None) -> bool:
        return isinstance(gradient, cls.SUPPORTED_GRADIENT)

    @classmethod
    def assert_supports_gradient(cls, gradient: Gradient | None) -> None:
        if gradient is not None and not cls.supports_gradient(gradient):
            support_str = ', '.join(f'`{x.__name__}`' for x in cls.SUPPORTED_GRADIENT)
            raise ValueError(
                f'Method `{cls.__name__}` does not support gradient'
                f' `{type(gradient).__name__}` (supported gradient types:'
                f' {support_str}).'
            )

    def __str__(self) -> str:
        return tree_str_inline(self)


# === expm method options
class Expm(Method):
    r"""Explicit matrix exponentiation to compute propagators.

    Explicitly compute the propagators for all time intervals in `tsave`, then apply
    them iteratively. On GPU, all propagators are computed in one batch. On CPU, a
    propagator is computed only when it changes, at a discontinuity of the Hamiltonian
    or jump operators or for an interval of a different length, and is otherwise
    reused. The propagators are applied:

    - starting from the initial state for [`dq.sesolve()`][dynamiqs.sesolve] and
      [`dq.mesolve()`][dynamiqs.mesolve], to compute states for all times in `tsave`,
    - starting from the identity matrix for [`dq.sepropagator()`][dynamiqs.sepropagator]
      and [`dq.mepropagator()`][dynamiqs.mepropagator], to compute propagators for all
      times in `tsave`.

    For the Schrödinger equation with constant Hamiltonian $H$, the propagator from
    time $t_0$ to time $t_1$ is an $n\times n$ matrix given by
    $$
        U(t_0, t_1) = \exp(-i (t_1 - t_0) H).
    $$

    For the Lindblad master equation with constant Liouvillian $\mathcal{L}$, the
    problem is vectorized and the propagator from time $t_0$ to time $t_1$ is an
    $n^2\times n^2$ matrix given by
    $$
        \mathcal{U}(t_0, t_1) = \exp((t_1 - t_0)\mathcal{L}).
    $$

    Warning:
        If the Hamiltonian or jump operators are sparse qarrays, they will be silently
        converted to dense qarrays before computing their matrix exponentials.

    Warning:
        This method is not recommended for open systems of large dimension, due to
        the $\mathcal{O}(n^6)$ scaling of computing the Liouvillian exponential.

    Warning:
        This method only supports constant or piecewise constant Hamiltonian and jump
        operators.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct] (default).
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = (Direct,)

    # dummy init to have the signature in the documentation
    def __init__(self):
        pass


# === generic ODE/SDE methods options
class _DEMethod(Method):
    pass


class _DEFixedStep(_DEMethod):
    dt: float


class _DEAdaptiveStep(_DEMethod):
    rtol: float = 1e-6
    atol: float = 1e-6
    safety_factor: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 5.0
    max_steps: int = eqx.field(static=True, default=100_000)


_DIFFRAX_ODE_GRADIENTS = (Direct, BackwardCheckpointed, Forward)
# TODO: `HigherOrder` is currently restricted to the explicit adaptive ODE methods whose
# higher-order AD path is tested. Validate implicit solvers (e.g. `Kvaerno3`/`Kvaerno5`)
# and `LowRank` before broadening this; if all `Direct`-compatible methods turn out
# compatible with higher-order differentiation, it could fold back into `Direct`.
_DIFFRAX_EXPLICIT_ODE_GRADIENTS = (*_DIFFRAX_ODE_GRADIENTS, HigherOrder)
_ROUCHON_GRADIENTS = (Direct, BackwardCheckpointed, Forward)
_FIXED_STEP_SDE_GRADIENTS = (Direct, BackwardCheckpointed, Forward)


# === public methods options
class Euler(_DEFixedStep):
    """Euler method (fixed step size ODE method).

    This method is implemented by the [Diffrax](https://docs.kidger.site/diffrax/)
    library, see [`diffrax.Euler`](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Euler).

    Args:
        dt: Fixed time step.

    Warning:
        This method is not recommended for general use.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default),
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward]
        and [`dq.gradient.HigherOrder`][dynamiqs.gradient.HigherOrder].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_EXPLICIT_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(self, dt: float):
        super().__init__(dt)


class EulerJump(_DEFixedStep):
    r"""Euler-Jump method (fixed step size SDE method).

    Args:
        dt: Fixed time step.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _FIXED_STEP_SDE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(self, dt: float):
        super().__init__(dt)


class EulerMaruyama(_DEFixedStep):
    r"""Euler-Maruyama method (fixed step size SDE method).

    It has weak order of convergence 1 and strong order of convergence 1/2 in the
    fixed step size $\dt$.

    Args:
        dt: Fixed time step.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _FIXED_STEP_SDE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(self, dt: float):
        super().__init__(dt)


class Rouchon1(_DEFixedStep):
    r"""First-order Rouchon method (fixed step size ODE/SDE method).

    Args:
        dt: Fixed time step.
        normalize: If True, the scheme is trace-preserving to machine precision, which
            is the recommended option because it is much more stable. Otherwise, it is
            only trace-preserving to the scheme order in $\dt$.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _ROUCHON_GRADIENTS

    normalize: bool = eqx.field(static=True, default=True)

    # dummy init to have the signature in the documentation
    def __init__(self, dt: float, normalize: bool = True):
        super().__init__(dt)
        self.normalize = normalize


class Rouchon2(_DEFixedStep, _DEAdaptiveStep):
    r"""Second-order Rouchon method (fixed or adaptive step size ODE method).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.
        dt: Fixed time step, if specified all arguments specific to adaptive step sizing
            are ignored (`rtol`, `atol`, `safety_factor`, `min_factor`, `max_factor`
            and `max_steps`).
        normalize: If True, the scheme is trace-preserving to machine precision, which
            is the recommended option because it is much more stable. Otherwise, it is
            only trace-preserving to the scheme order in the numerical step size.

    Note:
        By default the scheme is using adaptive step size. The error is estimated
        using the difference between the first-order and second-order. To use a fixed
        step size second-order method (without evaluating the first-order), set the `dt`
        argument.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward]. With
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct], first-order derivatives are
        only available in reverse mode, use
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward] for forward mode.
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _ROUCHON_GRADIENTS

    # `dt=None` selects the adaptive step size
    dt: float | None = eqx.field(static=True, default=None)  # ty: ignore[incompatible-attribute-override]
    normalize: bool = eqx.field(static=True, default=True)

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
        dt: float | None = None,
        normalize: bool = True,
    ):
        self.dt = dt

        _DEAdaptiveStep.__init__(
            self, rtol, atol, safety_factor, min_factor, max_factor, max_steps
        )
        self.normalize = normalize


class Rouchon3(_DEFixedStep, _DEAdaptiveStep):
    r"""Third-order Rouchon method (fixed or adaptive step size ODE method).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.
        dt: Fixed time step, if specified all arguments specific to adaptive step sizing
            are ignored (`rtol`, `atol`, `safety_factor`, `min_factor`, `max_factor`
            and `max_steps`).
        normalize: If True, the scheme is trace-preserving to machine precision, which
            is the recommended option because it is much more stable. Otherwise, it is
            only trace-preserving to the scheme order in the numerical step size.

    Note:
        By default the scheme is using adaptive step size. The error is estimated
        using the difference between the second-order and third-order. To use a fixed
        step size third-order method (without evaluating the second-order), set the `dt`
        argument.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward]. With
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct], first-order derivatives are
        only available in reverse mode, use
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward] for forward mode.
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _ROUCHON_GRADIENTS

    # `dt=None` selects the adaptive step size
    dt: float | None = eqx.field(static=True, default=None)  # ty: ignore[incompatible-attribute-override]
    normalize: bool = eqx.field(static=True, default=True)

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
        dt: float | None = None,
        normalize: bool = True,
    ):
        self.dt = dt

        _DEAdaptiveStep.__init__(
            self, rtol, atol, safety_factor, min_factor, max_factor, max_steps
        )
        self.normalize = normalize


class Dopri5(_DEAdaptiveStep):
    """Dormand-Prince method of order 5 (adaptive step size ODE method).

    This method is implemented by the [Diffrax](https://docs.kidger.site/diffrax/)
    library, see [`diffrax.Dopri5`](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Dopri5).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default),
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward]
        and [`dq.gradient.HigherOrder`][dynamiqs.gradient.HigherOrder].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_EXPLICIT_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
    ):
        super().__init__(rtol, atol, safety_factor, min_factor, max_factor, max_steps)


class Dopri8(_DEAdaptiveStep):
    """Dormand-Prince method of order 8 (adaptive step size ODE method).

    This method is implemented by the [Diffrax](https://docs.kidger.site/diffrax/)
    library, see [`diffrax.Dopri8`](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Dopri8).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default),
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward]
        and [`dq.gradient.HigherOrder`][dynamiqs.gradient.HigherOrder].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_EXPLICIT_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
    ):
        super().__init__(rtol, atol, safety_factor, min_factor, max_factor, max_steps)


class Tsit5(_DEAdaptiveStep):
    """Tsitouras method of order 5 (adaptive step size ODE method).

    This method is implemented by the [Diffrax](https://docs.kidger.site/diffrax/)
    library, see [`diffrax.Tsit5`](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Tsit5).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default),
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward]
        and [`dq.gradient.HigherOrder`][dynamiqs.gradient.HigherOrder].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_EXPLICIT_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
    ):
        super().__init__(rtol, atol, safety_factor, min_factor, max_factor, max_steps)


class Kvaerno3(_DEAdaptiveStep):
    """Kvaerno's method of order 3 (adaptive step size and implicit ODE method).

    This method is suitable for stiff problems, typically those with Hamiltonians or
    Liouvillians that have eigenvalues spanning different orders of magnitudes. This is
    for instance the case with problems involving high-order polynomials of the bosonic
    annihilation and creation operators, in large dimensions.

    This method is implemented by the [Diffrax](https://docs.kidger.site/diffrax/)
    library, see [`diffrax.Kvaerno3`](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Kvaerno3).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.

    Warning:
        If you find that your simulation is slow or that the progress bar gets stuck,
        consider switching to double-precision with
        [`dq.set_precision('double')`][dynamiqs.set_precision]. See more details in
        [The sharp bits 🔪](../../documentation/getting_started/sharp-bits.md) tutorial.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
    ):
        super().__init__(rtol, atol, safety_factor, min_factor, max_factor, max_steps)


class Kvaerno5(_DEAdaptiveStep):
    """Kvaerno's method of order 5 (adaptive step size and implicit ODE method).

    This method is suitable for stiff problems, typically those with Hamiltonians or
    Liouvillians that have eigenvalues spanning different orders of magnitudes. This is
    for instance the case with problems involving high-order polynomials of the bosonic
    annihilation and creation operators, in large dimensions.

    This method is implemented by the [Diffrax](https://docs.kidger.site/diffrax/)
    library, see [`diffrax.Kvaerno5`](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#diffrax.Kvaerno5).

    Args:
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        safety_factor: Safety factor for adaptive step sizing.
        min_factor: Minimum factor for adaptive step sizing.
        max_factor: Maximum factor for adaptive step sizing.
        max_steps: Maximum number of steps.

    Warning:
        If you find that your simulation is slow or that the progress bar gets stuck,
        consider switching to double-precision with
        [`dq.set_precision('double')`][dynamiqs.set_precision]. See more details in
        [The sharp bits 🔪](../../documentation/getting_started/sharp-bits.md) tutorial.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward].
    """

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-6,
        safety_factor: float = 0.9,
        min_factor: float = 0.2,
        max_factor: float = 5.0,
        max_steps: int = 100_000,
    ):
        super().__init__(rtol, atol, safety_factor, min_factor, max_factor, max_steps)


class Event(_DEMethod):
    r"""Event method for the jump SSE.

    This method uses the [Diffrax](https://docs.kidger.site/diffrax/) library event
    handling to interrupt the no-click integration at the next sampled click time,
    apply the corresponding measurement backaction to the state, and continue the
    no-click integration until the subsequent sampled click time.

    Args:
        noclick_method: Method for the no-click evolution. Defaults to
            [`dq.method.Tsit5`][dynamiqs.method.Tsit5] (supported:
            [`Tsit5`][dynamiqs.method.Tsit5], [`Dopri5`][dynamiqs.method.Dopri5],
            [`Dopri8`][dynamiqs.method.Dopri8],
            [`Kvaerno3`][dynamiqs.method.Kvaerno3],
            [`Kvaerno5`][dynamiqs.method.Kvaerno5],
            [`Euler`][dynamiqs.method.Euler]).
        dtmax: Maximum step size for the no-click evolution, defaults to `None`.
        root_finder: Root finder to refine the click times, defaults to `None`
            (precision determined by the integration step size).
        smart_sampling: If `True`, the no-click trajectory is sampled only once, and
            `result.states` contains only trajectories with one or more clicks.
            Information about the no-click trajectory are stored in `result.infos`:

            - `result.infos.noclick_states` _(qarray of shape (..., nsave, n, 1))_ -
                No-click trajectory.
            - `result.infos.noclick_prob` _(array of shape (...))_ - Probability of
                the no-click trajectory.
            - `result.infos.noclick_expects` _(array of shape
                (..., len(exp_ops), ntsave) or None)_ - No-click trajectory expectation
                values.

    Warning: Click times precision
        When using adaptive step size solvers for the no-click integration, you must
        specify either `dtmax` or `root_finder` to control the precision of the click
        times. Otherwise, the adaptive solver may choose to take very large step sizes,
        which results in imprecise click times. You can either:

        - specify `dtmax` to limit the maximum step size of the no-click evolution,
        - or use the `root_finder` argument to refine the exact click times to a chosen
          precision, see for example the
          [optimistix library Newton root finder](https://docs.kidger.site/optimistix/api/root_find/#optimistix.Newton).

    Warning: Small `dtmax` in single precision
        Each step of the no-click evolution reduces the norm of the state by a relative
        amount of order $\gamma\,\Delta t$, with $\gamma$ the click rate and $\Delta t$
        the step size, at most `dtmax`. In single precision, this reduction is lost to
        round-off unless it is well above the `float32` resolution of about $10^{-7}$:
        clicks are otherwise sampled at a wrong rate, or not at all, and no error is
        raised. For such a small click rate, use a larger `dtmax` or switch to
        double-precision with [`dq.set_precision('double')`][dynamiqs.set_precision].

    Warning: Click statistics with smart sampling
        With `smart_sampling=True`, every saved trajectory has at least one click, so
        the statistics of `result.states`, `result.expects`, `result.clicktimes` and
        `result.nclicks` are conditional on a click having occurred. For example, the
        mean of `result.nclicks` is larger than the mean number of clicks.
        `result.mean_states()` and `result.mean_expects()` already account for this. For
        any other per-trajectory quantity $f$, recover its unconditional mean with
        $$
            \mathbb{E}[f] = p_0 f_0 + (1 - p_0)\,\bar f,
        $$
        where $p_0$ is `result.infos.noclick_prob`, $f_0$ is the value of $f$ on the
        no-click trajectory (for instance $f_0 = 0$ for the number of clicks) and
        $\bar f$ is the average of $f$ over the saved trajectories.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct] and
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default), in reverse mode only.

    Examples:
        Limit the no-click step size to control the precision of the click times, and
        sample the no-click trajectory only once:

        >>> method = dq.method.Event(dtmax=1e-2, smart_sampling=True)

        Then pass it to [`dq.jssesolve()`][dynamiqs.jssesolve] with
        `method=method`.
    """

    noclick_method: Method = Tsit5()
    dtmax: float | None = eqx.field(static=True, default=None)
    root_finder: AbstractRootFinder | None = eqx.field(static=True, default=None)
    smart_sampling: bool = eqx.field(static=True, default=False)

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = (Direct, BackwardCheckpointed)

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        noclick_method: Method = Tsit5(),  # noqa: B008
        dtmax: float | None = None,
        root_finder: AbstractRootFinder | None = None,
        smart_sampling: bool = False,
    ):
        self.noclick_method = noclick_method
        self.dtmax = dtmax
        self.root_finder = root_finder
        self.smart_sampling = smart_sampling

        # `Rouchon2` and `Rouchon3` are both `_DEFixedStep` and `_DEAdaptiveStep`
        supported = (Tsit5, Dopri5, Dopri8, Kvaerno3, Kvaerno5, Euler)
        if not isinstance(self.noclick_method, supported):
            supported_str = ', '.join(f'`{x.__name__}`' for x in supported)
            raise TypeError(
                f'Argument `noclick_method` must be one of {supported_str}, but has '
                f'type `{type(self.noclick_method).__name__}`.'
            )

        if self.dtmax is not None and isinstance(self.noclick_method, _DEFixedStep):
            raise ValueError(
                'Setting `dtmax` is not compatible with fixed step size methods to '
                'solve the no-click evolution for the `Event` method.'
            )

        if (
            self.dtmax is None
            and self.root_finder is None
            and isinstance(self.noclick_method, _DEAdaptiveStep)
        ):
            raise ValueError(
                'You have to specify either `dtmax` or `root_finder` for the '
                '`Event` method to control the click times precision when using '
                'adaptive step size solvers for the no-click integration. See the '
                '`Event` method documentation for more details.'
            )


class JumpMonteCarlo(_DEMethod):
    """Jump Monte Carlo method for the Lindblad master equation.

    This method calls [`dq.jssesolve()`][dynamiqs.jssesolve] to compute stochastic
    trajectories of the unit-efficiency jump unraveling of the Lindblad master equation
    (ME). These trajectories are then averaged to obtain an approximation of the ME
    solution.

    Args:
        keys (list of PRNG keys): PRNG keys used for the jump SSE solver. See
            [`dq.jssesolve()`][dynamiqs.jssesolve] for more details.
        jsse_method: Method used for the jump SSE solver. See
            [`dq.jssesolve()`][dynamiqs.jssesolve] for more details.
        jsse_nmaxclick: Maximum buffer size for `result.clicktimes`. See
            [`dq.jssesolve()`][dynamiqs.jssesolve] for more details.

    Note:
        This method is solely a wrapper around [`dq.jssesolve()`][dynamiqs.jssesolve].
        If you are looking for direct access to individual trajectories, use
        [`dq.jssesolve()`][dynamiqs.jssesolve] instead.

    Note-: Supported gradients
        See the documentation of the chosen `jsse_method`.

    Examples:
        Average 100 trajectories, with a maximum step size `dtmax` to control the
        precision of the click times:

        >>> keys = jax.random.split(jax.random.key(42), 100)
        >>> sse_method = dq.method.Event(dtmax=1e-2)
        >>> method = dq.method.JumpMonteCarlo(keys, sse_method)

        Then pass it to [`dq.mesolve()`][dynamiqs.mesolve] with `method=method`.
    """

    keys: PRNGKeyArray
    jsse_method: Method
    jsse_nmaxclick: int = eqx.field(static=True, default=10_000)

    # dummy variable, the proper check of gradient support will be done by `jsse_method`
    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = (
        Direct,
        BackwardCheckpointed,
        Forward,
    )

    # dummy init to have the signature in the documentation
    def __init__(
        self, keys: PRNGKeyArray, jsse_method: Method, jsse_nmaxclick: int = 10_000
    ):
        self.keys = keys
        self.jsse_method = jsse_method
        self.jsse_nmaxclick = jsse_nmaxclick


class DiffusiveMonteCarlo(_DEMethod):
    """Diffusive Monte Carlo method for the Lindblad master equation.

    This method calls [`dq.dssesolve()`][dynamiqs.dssesolve] to compute stochastic
    trajectories of the unit-efficiency diffusive unraveling of the Lindblad master
    equation (ME). These trajectories are then averaged to obtain an approximation of
    the ME solution.

    Args:
        keys (list of PRNG keys): PRNG keys used for the diffusive SSE solver. See
            [`dq.dssesolve()`][dynamiqs.dssesolve] for more details.
        dsse_method: Method used for the diffusive SSE solver. See
            [`dq.dssesolve()`][dynamiqs.dssesolve] for more details.

    Note:
        This method is solely a wrapper around [`dq.dssesolve()`][dynamiqs.dssesolve].
        If you are looking for direct access to individual trajectories, use
        [`dq.dssesolve()`][dynamiqs.dssesolve] instead.

    Note-: Supported gradients
        See the documentation of the chosen `dsse_method`.

    Examples:
        Average 100 trajectories, each solved with a fixed step size:

        >>> keys = jax.random.split(jax.random.key(42), 100)
        >>> sse_method = dq.method.EulerMaruyama(dt=1e-2)
        >>> method = dq.method.DiffusiveMonteCarlo(keys, sse_method)

        Then pass it to [`dq.mesolve()`][dynamiqs.mesolve] with `method=method`.
    """

    keys: PRNGKeyArray
    dsse_method: Method

    # dummy variable, the proper check of gradient support will be done by `dsse_method`
    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = (
        Direct,
        BackwardCheckpointed,
        Forward,
    )

    # dummy init to have the signature in the documentation
    def __init__(self, keys: PRNGKeyArray, dsse_method: Method):
        self.keys = keys
        self.dsse_method = dsse_method


class LinearSolver(Enum):
    r"""Linear solver of the [`LowRank`][dynamiqs.method.LowRank] method.

    At each evaluation of the vector field, the low-rank method solves least-squares
    systems involving the factor $m(t)$. Two solvers are available, accessed as
    `dq.method.LowRank.qr` and `dq.method.LowRank.cholesky`:

    - `qr`: QR factorization of $m(t)$ (CholeskyQR2 in double precision). Stable, this
      is the default.
    - `cholesky`: Cholesky factorization of the normal equations $m^\dag m$. Usually
      faster, but it squares the condition number of $m(t)$ and may be unstable in
      single precision.
    """

    QR = 'qr'
    CHOLESKY = 'cholesky'

    def __repr__(self) -> str:
        return self.value

    def __str__(self) -> str:
        return repr(self)


class LowRank(Method):
    r"""Low-rank method for the Lindblad master equation.

    This method solves the low-rank Lindblad master equation by evolving factors
    $m(t)$ such that $\rho(t) = m(t) m(t)^\dag$, following Goutte, Savona (2025)
    [arXiv:2508.18114](https://arxiv.org/abs/2508.18114). The low-rank method is
    available via [`dq.mesolve()`][dynamiqs.mesolve] by passing
    `method=dq.method.LowRank(...)`.

    Args:
        rank: Rank of the low-rank approximation (number of columns of $m(t)$).
        ode_method: ODE solver used for the low-rank evolution (supported:
            [`Tsit5`][dynamiqs.method.Tsit5], [`Dopri5`][dynamiqs.method.Dopri5],
            [`Dopri8`][dynamiqs.method.Dopri8], [`Kvaerno3`][dynamiqs.method.Kvaerno3],
            [`Kvaerno5`][dynamiqs.method.Kvaerno5], [`Euler`][dynamiqs.method.Euler]).
        linear_solver: Linear solver used for the low-rank evolution, see
            [`dq.method.LinearSolver`][dynamiqs.method.LinearSolver]. Supported values
            are `LowRank.qr` and `LowRank.cholesky`. Defaults to `LowRank.qr`.
            `LowRank.cholesky` is usually faster but may lead to instabilities.
        perturbation_scale: Regularization parameter for the initialization of
            the low-rank factors. This appends random orthonormalized states of
            norm `perturbation_scale` to avoid $m^\dag m$ being singular. Defaults
            to `1e-5` in double precision, and to `1e-3` in single precision, where
            smaller values can give NaN or wrong gradients.
        key: PRNG key used for random initialization of the low-rank factors.
        is_save_extra_low_rank: If `True`, the `save_extra` function passed to
            [`dq.mesolve()`][dynamiqs.mesolve] receives the low-rank factor $m(t)$ as
            second argument directly instead of the full-rank density matrix
            $\rho(t)$, avoiding its reconstruction. Defaults to `False`.

    Note:
        The low-rank factors can be accessed from
        `result.lowrank_states`.
        `result.states` computes and returns the full-rank density matrices.

    Warning:
        Differentiation may be unstable and return wrong results or overflow: verify
        stability before using in production.

    Warning:
        The `LowRank.cholesky` linear solver may lead to instabilities and the
        progress bar getting stuck when using single precision.

    Warning:
        On GPU, the eigendecomposition of some initial density matrices returns NaN
        ([jax-ml/jax#32641](https://github.com/jax-ml/jax/issues/32641)), and the
        solver then raises an error.

    Warning:
        The low-rank method is more sensitive to time-step error. If the accuracy does
        not improve when increasing the `rank`, consider tightening the tolerances of
        the chosen `ode_method`.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Direct`][dynamiqs.gradient.Direct],
        [`dq.gradient.BackwardCheckpointed`][dynamiqs.gradient.BackwardCheckpointed]
        (default)
        and [`dq.gradient.Forward`][dynamiqs.gradient.Forward], for all supported
        `ode_method`.

    Examples:
        Approximate the density matrix by a rank-4 factor:

        >>> method = dq.method.LowRank(rank=4, key=jax.random.key(0))

        Then pass it to [`dq.mesolve()`][dynamiqs.mesolve] with `method=method`.
    """

    qr: ClassVar[LinearSolver] = LinearSolver.QR
    cholesky: ClassVar[LinearSolver] = LinearSolver.CHOLESKY

    ode_method: Method
    rank: int = eqx.field(static=True)
    key: PRNGKeyArray
    linear_solver: LinearSolver = eqx.field(static=True, default=LinearSolver.QR)
    perturbation_scale: float | None = eqx.field(static=True, default=None)
    is_save_extra_low_rank: bool = eqx.field(static=True, default=False)

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = _DIFFRAX_ODE_GRADIENTS

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        rank: int,
        ode_method: Method = Tsit5(),  # noqa: B008
        linear_solver: LinearSolver = LinearSolver.QR,
        perturbation_scale: float | None = None,
        *,
        key: PRNGKeyArray,
        is_save_extra_low_rank: bool = False,
    ):
        self.ode_method = ode_method

        if not jnp.issubdtype(type(rank), jnp.integer):
            raise TypeError('Argument `rank` must be an int.')
        rank = int(rank)
        if rank <= 0:
            raise ValueError(
                f'Argument `rank` must be a positive integer, but is {rank}.'
            )
        self.rank = rank

        if not isinstance(linear_solver, LinearSolver):
            raise TypeError(
                'Argument `linear_solver` must be `LowRank.qr` or'
                f' `LowRank.cholesky`, but is `{linear_solver!r}`.'
            )
        self.linear_solver = linear_solver

        if perturbation_scale is not None:
            try:
                perturbation_scale = float(perturbation_scale)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    'Argument `perturbation_scale` must be a float.'
                ) from exc
            if perturbation_scale < 0.0:
                raise ValueError(
                    'Argument `perturbation_scale` must be non-negative, but is '
                    f'{perturbation_scale}.'
                )
        self.perturbation_scale = perturbation_scale

        self.key = jnp.asarray(key)
        self.is_save_extra_low_rank = is_save_extra_low_rank


class TimeEvolution(Method):
    r"""Time evolution method for the steady state of the Lindblad master equation.

    This method integrates the Lindblad master equation from an initial state
    $\rho_0$ until the residual $\|\mathcal{L}(\rho)\|$ is small enough, where
    $\mathcal{L}$ is the Lindbladian and $\|\cdot\|$ the Frobenius norm. The
    integration stops at the first step where
    $$
        \|\mathcal{L}(\rho)\| \leq \mathrm{atol} + \mathrm{rtol}\,\|\mathcal{L}\|,
    $$
    with $\|\mathcal{L}\| = 2\|H\| + 2\sum_k \|L_k\|^2$ (in spectral norm) an upper
    bound of the norm of the Lindbladian. The relative tolerance `rtol` is thus
    dimensionless, and independent of the frequency scale of the problem.

    Warning: Accuracy and Liouvillian gap
        A small residual does not imply a small error on the state: the error on
        $\rho$ is of order $\|\mathcal{L}(\rho)\|/\Delta$, with $\Delta$ the
        Liouvillian gap, i.e. the slowest relaxation rate of the system. For a system
        with a small gap compared to $\|\mathcal{L}\|$ (e.g. metastable states,
        cat qubits), decrease `rtol` accordingly.

    Warning: Tolerances of the ODE method
        The tolerances of `ode_method` must be well below `rtol`, typically by a
        factor 1000. Otherwise, close to the steady state, explicit methods take
        steps at the edge of their stability region, the residual stalls above the
        stopping criterion, and the method does not converge.

    Args:
        rho0 (qarray-like of shape (n, 1) or (n, n), optional): Initial state, must
            have the dense layout. When the steady state is not unique, it selects the
            steady state that is reached. Defaults to the maximally mixed state
            $I/n$.
        ode_method: ODE method used for the time evolution (supported:
            [`Tsit5`][dynamiqs.method.Tsit5], [`Dopri5`][dynamiqs.method.Dopri5],
            [`Dopri8`][dynamiqs.method.Dopri8], [`Kvaerno3`][dynamiqs.method.Kvaerno3],
            [`Kvaerno5`][dynamiqs.method.Kvaerno5], [`Euler`][dynamiqs.method.Euler]).
            Its `max_steps` bounds the number of steps before giving up. Defaults to
            [`Tsit5(rtol=1e-9, atol=1e-9)`][dynamiqs.method.Tsit5].
        atol: Absolute tolerance on the residual, in units of rate. Defaults to `0.0`.
        rtol: Relative tolerance on the residual, relative to $\|\mathcal{L}\|$.
            Defaults to `1e-6`.

    Note-: Supported gradients
        This method only supports
        [`dq.gradient.Forward`][dynamiqs.gradient.Forward], use it with
        `jax.jacfwd()` or `jax.jvp()`. Reverse mode (e.g. `jax.grad()`) is not
        supported: with the tight tolerances that `ode_method` needs to meet the
        stopping criterion, differentiating the adaptive time evolution in reverse
        mode returns wrong gradients. The gradient is computed by differentiating
        through every step of the time evolution, and is less accurate than the
        state: the sensitivity
        $\partial\rho(t)/\partial\theta$ converges more slowly than $\rho(t)$, so
        the error on the gradient is typically 10 to 100 times the error on the
        state. Decrease `rtol` (and the tolerances of `ode_method`) accordingly.
    """

    rho0: QArray | None
    ode_method: Method
    atol: float
    rtol: float

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = (Forward,)

    def __init__(
        self,
        rho0: QArrayLike | None = None,
        ode_method: Method = Tsit5(rtol=1e-9, atol=1e-9),  # noqa: B008
        atol: float = 0.0,
        rtol: float = 1e-6,
    ):
        self.rho0 = None if rho0 is None else asqarray(rho0)
        self.ode_method = ode_method
        self.atol = atol
        self.rtol = rtol


class LyapunovGMRES(Method):
    r"""Preconditioned GMRES for the steady state of the Lindblad master equation.

    This method solves the linear system satisfied by the steady state with restarted
    GMRES. The Lindbladian $\mathcal{L}$ is singular, so the method solves the deflated
    system
    $$
        \mathcal{L}(\rho) - \sigma \tr{\rho}\, I = -\sigma I,
    $$
    whose unique solution is the unit-trace steady state when the steady state is
    unique. The rate $\sigma = \|\mathcal{L}\| / n$ gives the trace term the units of
    the Lindbladian, so the result does not depend on the frequency units.

    GMRES is right-preconditioned by the inverse of the no-jump part
    $\mathcal{S}(X) = H_\mathrm{nh} X + X H_\mathrm{nh}^\dag$ of the Lindbladian, with
    $H_\mathrm{nh} = -iH - \frac12 \sum_k L_k^\dag L_k$. This Lyapunov equation is
    solved approximately with the squared Smith method, so each application of the
    preconditioner costs about 10 to 50 $n\times n$ matrix products, the most for fast
    oscillations compared to the decay rates. In the preconditioner, the decay rate
    $0.1\,\|\sum_k L_k^\dag L_k\|_F / n$ is added to $H_\mathrm{nh}$, so that it remains
    invertible when $H_\mathrm{nh}$ has a dark state, as the vacuum for
    $H\propto a^\dag a$ and $L\propto a$.

    The method stops when
    $$
        \|\mathcal{L}(\rho) - \sigma (\tr{\rho} - 1) I\| \leq \mathrm{atol}
        + \mathrm{rtol}\,\|\mathcal{L}\|,
    $$
    the stopping criterion of [`dq.method.TimeEvolution`][dynamiqs.method.TimeEvolution]
    up to the trace term, with the same norms: `rtol` is dimensionless and `atol` is
    a rate.

    Args:
        atol: Absolute tolerance on the residual, in units of rate. Defaults to `0.0`.
        rtol: Relative tolerance on the residual, relative to $\|\mathcal{L}\|$.
            Defaults to `1e-6`.
        krylov_size: Size of the Krylov space built at each GMRES cycle. Defaults to
            `32`.
        recycling: Number of vectors of the Krylov space passed to the next cycle.
            Defaults to `8`.
        max_iter: Maximum number of GMRES cycles. Defaults to `100`.

    Note-: Supported gradients
        This method supports differentiation with
        [`dq.gradient.Implicit`][dynamiqs.gradient.Implicit] (default). The tangent and
        cotangent linear systems are solved with the same preconditioned GMRES. Their
        solution $x$ can be much larger than their right-hand side $b$, so their
        tolerance is relative to the larger of the two. The gradient is NaN if one of
        them does not converge, or if a mode is too slow to be resolved with the
        numerical precision used.
    """

    atol: float = 0.0
    rtol: float = 1e-6
    krylov_size: int = eqx.field(static=True, default=32)
    recycling: int = eqx.field(static=True, default=8)
    max_iter: int = eqx.field(static=True, default=100)

    SUPPORTED_GRADIENT: ClassVar[_TupleGradient] = (Implicit,)

    # dummy init to have the signature in the documentation
    def __init__(
        self,
        atol: float = 0.0,
        rtol: float = 1e-6,
        krylov_size: int = 32,
        recycling: int = 8,
        max_iter: int = 100,
    ):
        if krylov_size < 2:
            raise ValueError(
                f'Argument `krylov_size` must be an integer >= 2, but is {krylov_size}.'
            )
        if recycling < 0:
            raise ValueError(
                f'Argument `recycling` must be an integer >= 0, but is {recycling}.'
            )
        if max_iter < 1:
            raise ValueError(
                f'Argument `max_iter` must be an integer >= 1, but is {max_iter}.'
            )

        self.atol = atol
        self.rtol = rtol
        self.krylov_size = krylov_size
        self.recycling = recycling
        self.max_iter = max_iter
