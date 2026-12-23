from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import ArrayLike, PyTree, ScalarLike

import dynamiqs as dq
from dynamiqs import QArray, asqarray, dense
from dynamiqs.gradient import Gradient
from dynamiqs.method import Method
from dynamiqs.progress_meter import AbstractProgressMeter
from dynamiqs.qarrays.layout import Layout
from dynamiqs.result import Result
from dynamiqs.time_qarray import TimeQArray

from ._system import System
from .closed_system import Cavity


class OpenSystem(System):
    @abstractmethod
    def Ls(self, params: PyTree) -> list[QArray | TimeQArray]:
        """Compute the jump operators."""

    def run(
        self,
        method: Method,
        *,
        gradient: Gradient | None = None,
        params: PyTree | None = None,
        save_states: bool = True,
        cartesian_batching: bool = True,
        progress_meter: AbstractProgressMeter | bool | None = None,
        t0: ScalarLike | None = None,
        save_extra: Callable[[Array, Array], PyTree] | None = None,
        vectorized: bool = False,
        assume_hermitian: bool = True,
    ) -> Result:
        params = self.params_default if params is None else params
        H = self.H(params)
        Ls = self.Ls(params)
        y0 = self.y0(params)
        Es = self.Es(params)
        return dq.mesolve(
            H,
            Ls,
            y0,
            self.tsave,
            exp_ops=Es,
            method=method,
            gradient=gradient,
            save_states=save_states,
            cartesian_batching=cartesian_batching,
            progress_meter=progress_meter,
            t0=t0,
            save_extra=save_extra,
            vectorized=vectorized,
            assume_hermitian=assume_hermitian,
        )


class OCavity(OpenSystem):
    class Params(NamedTuple):
        delta: float
        alpha0: float
        kappa: float

    def __init__(
        self,
        *,
        n: int,
        delta: float,
        alpha0: float,
        kappa: float,
        tsave: ArrayLike,
        layout: Layout,
    ):
        self.n = n
        self.delta = delta
        self.alpha0 = alpha0
        self.kappa = kappa
        self.tsave = tsave
        self.layout = layout

        # define default gradient parameters
        self.params_default = self.Params(delta, alpha0, kappa)

    def H(self, params: PyTree) -> QArray | TimeQArray:
        return params.delta * dq.number(self.n, layout=self.layout)

    def Ls(self, params: PyTree) -> list[QArray | TimeQArray]:
        return [jnp.sqrt(params.kappa) * dq.destroy(self.n, layout=self.layout)]

    def y0(self, params: PyTree) -> QArray:
        return dq.coherent(self.n, params.alpha0)

    def Es(self, params: PyTree) -> list[QArray]:  # noqa: ARG002
        return [
            dq.position(self.n, layout=self.layout),
            dq.momentum(self.n, layout=self.layout),
        ]

    def _alpha(self, params: PyTree, t: float) -> Array:
        return params.alpha0 * jnp.exp(-1j * params.delta * t - 0.5 * params.kappa * t)

    def _state(self, params: PyTree, t: float) -> QArray:
        # analytical state as a function of the parameters
        return dq.coherent_dm(self.n, self._alpha(params, t))

    def state(self, t: float) -> QArray:
        return self._state(self.params_default, t)

    def _expect(self, params: PyTree, t: float) -> Array:
        # analytical expectation values (<x>, <p>) as a function of the parameters
        alpha_t = self._alpha(params, t)
        return jnp.array([alpha_t.real, alpha_t.imag])

    def expect(self, t: float) -> Array:
        return self._expect(self.params_default, t)

    def loss_state(self, state: QArray) -> Array:
        return dq.expect(dq.number(self.n, layout=self.layout), state).real

    def grads_state(self, t: float) -> PyTree:
        def _loss_state(params: PyTree) -> Array:
            return self.loss_state(self._state(params, t))

        return jax.grad(_loss_state)(self.params_default)

    def grads_expect(self, t: float) -> PyTree:
        return jax.jacrev(self._expect)(self.params_default, t)

    def hessian_expect(self, t: float) -> PyTree:
        return jax.hessian(self._expect)(self.params_default, t)


class MixedOCavity(OCavity):
    # starts from the mixture p |alpha0><alpha0| + (1 - p) |i alpha0><i alpha0|: each
    # coherent state evolves as in `OCavity`, so the state stays such a mixture
    def __init__(self, *, p: float, **kwargs):
        super().__init__(**kwargs)
        self.p = p

    def _mixture(self, f: Callable, params: PyTree, *args) -> PyTree:
        params_i = params._replace(alpha0=1j * params.alpha0)
        return self.p * f(params, *args) + (1 - self.p) * f(params_i, *args)

    def y0(self, params: PyTree) -> QArray:
        return self._mixture(lambda q: OCavity.y0(self, q).todm(), params)

    def _state(self, params: PyTree, t: float) -> QArray:
        return self._mixture(super()._state, params, t)

    def _expect(self, params: PyTree, t: float) -> Array:
        return self._mixture(super()._expect, params, t)


class CompositeOCavity(OCavity):
    # `OCavity` next to a second cavity, of detuning 2 delta and starting from
    # i alpha0, with every operator a composite qarray: the state stays the product of
    # the two coherent states
    def H(self, params: PyTree) -> QArray | TimeQArray:
        N_a, N_b = dq.number(self.n, self.n, layout=self.layout, composite=True)
        return params.delta * (N_a + 2 * N_b)

    def Ls(self, params: PyTree) -> list[QArray | TimeQArray]:
        # kappa enters a factor of the first operator and the coefficient of the
        # second, so that the gradient test covers both
        a = jnp.sqrt(params.kappa) * dq.destroy(self.n, layout=self.layout)
        I = dq.eye(self.n, layout=self.layout)
        _, b = dq.destroy(self.n, self.n, layout=self.layout, composite=True)
        return [dq.tensor(a, I, composite=True), jnp.sqrt(params.kappa) * b]

    def y0(self, params: PyTree) -> QArray:
        alpha0 = params.alpha0
        return dq.tensor(dq.coherent(self.n, alpha0), dq.coherent(self.n, 1j * alpha0))

    def Es(self, params: PyTree) -> list[QArray]:  # noqa: ARG002
        x = dq.position(self.n, layout=self.layout)
        p = dq.momentum(self.n, layout=self.layout)
        I = dq.eye(self.n, layout=self.layout)
        return [dq.tensor(x, I, composite=True), dq.tensor(I, p, composite=True)]

    def _beta(self, params: PyTree, t: float) -> Array:
        decay = jnp.exp(-2j * params.delta * t - 0.5 * params.kappa * t)
        return 1j * params.alpha0 * decay

    def _state(self, params: PyTree, t: float) -> QArray:
        rho_a = dq.coherent_dm(self.n, self._alpha(params, t))
        rho_b = dq.coherent_dm(self.n, self._beta(params, t))
        return dq.tensor(rho_a, rho_b)

    def _expect(self, params: PyTree, t: float) -> Array:
        # analytical expectation values (<x_a>, <p_b>) as a function of the parameters
        alpha_t, beta_t = self._alpha(params, t), self._beta(params, t)
        return jnp.array([alpha_t.real, beta_t.imag])

    def loss_state(self, state: QArray) -> Array:
        N = dq.number(self.n, layout=self.layout)
        I = dq.eye(self.n, layout=self.layout)
        return dq.expect(dq.tensor(N, I) + dq.tensor(I, N), state).real


class RingupOCavity(OCavity):
    # `OCavity` with a drive eps (a + a^dag): a coherent state stays coherent, and its
    # amplitude relaxes to alpha_ss = -i eps / (i delta + kappa / 2)
    def __init__(self, *, eps: float, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps

    def H(self, params: PyTree) -> QArray | TimeQArray:
        a = dq.destroy(self.n, layout=self.layout)
        return super().H(params) + self.eps * (a + a.dag())

    def _alpha(self, params: PyTree, t: float) -> Array:
        s = 1j * params.delta + 0.5 * params.kappa
        alpha_ss = -1j * self.eps / s
        return alpha_ss + (params.alpha0 - alpha_ss) * jnp.exp(-s * t)


class OTDQubit(OpenSystem):
    class Params(NamedTuple):
        eps: float
        omega: float
        gamma: float

    def __init__(self, *, eps: float, omega: float, gamma: float, tsave: ArrayLike):
        self.n = 2
        self.eps = eps
        self.omega = omega
        self.gamma = gamma
        self.tsave = tsave

        # define default gradient parameters
        self.params_default = self.Params(eps, omega, gamma)

    def H(self, params: PyTree) -> QArray | TimeQArray:
        f = lambda t: params.eps * jnp.cos(params.omega * t) * dq.sigmax()
        return dq.timecallable(f)

    def Ls(self, params: PyTree) -> list[QArray | TimeQArray]:
        return [jnp.sqrt(params.gamma) * dq.sigmax()]

    def y0(self, params: PyTree) -> QArray:  # noqa: ARG002
        return dq.fock(2, 0)

    def Es(self, params: PyTree) -> list[QArray]:  # noqa: ARG002
        return [dq.sigmax(), dq.sigmay(), dq.sigmaz()]

    def _theta(self, params: PyTree, t: float) -> float:
        return 2 * params.eps / params.omega * jnp.sin(params.omega * t)

    def _eta(self, params: PyTree, t: float) -> float:
        return jnp.exp(-2 * params.gamma * t)

    def _state(self, params: PyTree, t: float) -> QArray:
        # analytical state as a function of the parameters
        theta = self._theta(params, t)
        eta = self._eta(params, t)
        rho_00 = 0.5 * (1 + eta * jnp.cos(theta))
        rho_11 = 0.5 * (1 - eta * jnp.cos(theta))
        rho_01 = 0.5j * eta * jnp.sin(theta)
        rho_10 = -0.5j * eta * jnp.sin(theta)
        return asqarray([[rho_00, rho_01], [rho_10, rho_11]])

    def state(self, t: float) -> QArray:
        return self._state(self.params_default, t)

    def _expect(self, params: PyTree, t: float) -> Array:
        # analytical expectation values (<x>, <y>, <z>) as a function of the parameters
        theta = self._theta(params, t)
        eta = self._eta(params, t)
        return jnp.array([0.0, -eta * jnp.sin(theta), eta * jnp.cos(theta)])

    def expect(self, t: float) -> Array:
        return self._expect(self.params_default, t)

    def loss_state(self, state: QArray) -> Array:
        return dq.expect(dq.sigmaz(), state).real

    def grads_state(self, t: float) -> PyTree:
        def _loss_state(params: PyTree) -> Array:
            return self.loss_state(self._state(params, t))

        return jax.grad(_loss_state)(self.params_default)

    def grads_expect(self, t: float) -> PyTree:
        return jax.jacrev(self._expect)(self.params_default, t)

    def hessian_expect(self, t: float) -> PyTree:
        return jax.hessian(self._expect)(self.params_default, t)


class NoJumpCavity(OpenSystem, Cavity):
    # `Cavity` solved by `mesolve` with no jump operators: the state stays pure
    def Ls(self, params: PyTree) -> list[QArray | TimeQArray]:  # noqa: ARG002
        return []

    def y0(self, params: PyTree) -> QArray:
        return super().y0(params).todm()

    def _state(self, params: PyTree, t: float) -> QArray:
        return super()._state(params, t).todm()


# # we choose `t_end` not coinciding with a full period (`t_end=1.0`) to avoid null
# # gradients
Hz = 2 * jnp.pi
tsave = np.linspace(0.0, 0.3, 11)
dense_ocavity = OCavity(
    n=8, delta=1.0 * Hz, alpha0=0.5, kappa=1.0 * Hz, tsave=tsave, layout=dense
)
dia_ocavity = OCavity(
    n=8, delta=1.0 * Hz, alpha0=0.5, kappa=1.0 * Hz, tsave=tsave, layout=dq.dia
)
dense_nojump_cavity = NoJumpCavity(
    n=8, delta=1.0 * Hz, alpha0=0.5, tsave=tsave, layout=dense
)
dia_nojump_cavity = NoJumpCavity(
    n=8, delta=1.0 * Hz, alpha0=0.5, tsave=tsave, layout=dq.dia
)
dense_composite_ocavity = CompositeOCavity(
    n=8, delta=1.0 * Hz, alpha0=0.5, kappa=1.0 * Hz, tsave=tsave, layout=dense
)
dia_composite_ocavity = CompositeOCavity(
    n=8, delta=1.0 * Hz, alpha0=0.5, kappa=1.0 * Hz, tsave=tsave, layout=dq.dia
)
dense_ringup_ocavity = RingupOCavity(
    eps=3.0 * Hz,
    n=40,
    delta=1.0 * Hz,
    alpha0=0.0,
    kappa=1.0 * Hz,
    tsave=tsave,
    layout=dense,
)
mixed_ocavity = MixedOCavity(
    p=0.7, n=8, delta=1.0 * Hz, alpha0=0.5, kappa=1.0 * Hz, tsave=tsave, layout=dense
)

tsave = np.linspace(0.0, 1.0, 11)
otdqubit = OTDQubit(eps=3.0, omega=10.0, gamma=1.0, tsave=tsave)
