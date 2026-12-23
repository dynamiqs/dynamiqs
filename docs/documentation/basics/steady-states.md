# Steady states

An open quantum system driven at constant parameters relaxes to a stationary state, its **steady state**. This tutorial defines it, explains the two ways to compute it, and shows how to compute it with [`dq.steadystate()`][dynamiqs.steadystate] instead of running [`dq.mesolve()`][dynamiqs.mesolve] to long times.

```python
import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt
import dynamiqs as dq

dq.plot.mplstyle(dpi=150)  # set custom matplotlib style
```

## The steady state

A **steady state** $\rho_\infty$ is a density matrix left unchanged by the Lindblad master equation $\dd\rho/\dt = \mathcal{L}(\rho)$ (see the [Open systems](open-systems.md) tutorial):
$$
    \mathcal{L}(\rho_\infty) = -i[H, \rho_\infty] + \sum_{k=1}^N \left(L_k \rho_\infty L_k^\dag - \frac{1}{2} L_k^\dag L_k \rho_\infty - \frac{1}{2} \rho_\infty L_k^\dag L_k\right) = 0.
$$
In finite dimension, a steady state always exists. When it is unique, every initial state converges to it, at a rate set by the **Liouvillian gap**: the smallest non-zero $|\mathrm{Re}\,\lambda|$ among the eigenvalues $\lambda$ of $\mathcal{L}$.

!!! Example "Example for a two-level system"
    For $H=\frac{\omega}{2}\sigma_z$ and $L=\sqrt\gamma\sigma_-$, the unique steady state is the ground state $\rho_\infty=\ket{g}\bra{g}$.

When the steady state is **not unique**, the system keeps a memory of its initial state through conserved quantities. A cat qubit stabilized by two-photon loss is an example: its steady states span a whole qubit.

## Computing the steady state numerically

### Integrating until the state stops changing

The first approach integrates the master equation from an initial state, as [`dq.mesolve()`][dynamiqs.mesolve] does, and stops once $\mathcal{L}(\rho)$ is small enough. The number of steps grows as the inverse of the Liouvillian gap. Explicit ODE methods only apply $\mathcal{L}$ to $n\times n$ matrices. Implicit ODE methods can take larger steps as the state settles, but each of their steps solves an $n^2\times n^2$ linear system.

^^Space complexity^^: $O(n^2)$ for explicit methods, $O(n^4)$ for implicit methods with a dense linear solver.

^^Time complexity^^: $O(n^3\times\text{number of time steps})$ for explicit methods, $O(n^6\times\text{number of time steps})$ for implicit methods with a dense linear solver.

### Solving the linear system

The second approach solves $\mathcal{L}(\rho)=0$ as a linear system. The Liouvillian is singular, so the system is first deflated with the condition $\tr{\rho}=1$, which makes it invertible when the steady state is unique. A dense solver costs $O(n^6)$ in time and $O(n^4)$ in memory, which is prohibitive beyond $n\approx 100$.

An iterative solver such as GMRES avoids this cost, because it only applies $\mathcal{L}$ to $n\times n$ matrices. It converges in few iterations with a good **preconditioner**, a cheap approximation of $\mathcal{L}^{-1}$. Dynamiqs uses the inverse of the no-jump part of the Liouvillian, $\mathcal{S}(X)=H_\mathrm{nh}X+XH_\mathrm{nh}^\dag$ with $H_\mathrm{nh}=-iH-\frac12\sum_kL_k^\dag L_k$, which it inverts approximately with a few tens of $n\times n$ matrix products (squared Smith method).

^^Space complexity^^: $O(n^2\times\text{Krylov space size})$.

^^Time complexity^^: $O(n^3\times\text{number of iterations})$.

## Using Dynamiqs

[`dq.steadystate()`][dynamiqs.steadystate] takes the same Hamiltonian, jump operators and expectation operators as [`dq.mesolve()`][dynamiqs.mesolve], all time-independent, but no initial state or save times. Consider a cavity with detuning $\Delta$, driven with amplitude $\epsilon$ and losing photons at rate $\kappa$:
$$
    H = \Delta a^\dag a + \epsilon(a + a^\dag), \qquad L = \sqrt\kappa\, a.
$$
Its unique steady state is the coherent state $\ket{\alpha}$ with $\alpha = -i\epsilon/(i\Delta+\kappa/2)$:

```pycon
>>> n = 16
>>> a = dq.destroy(n)
>>> delta, eps, kappa = 1.0, 0.5, 1.0
>>> H = delta * a.dag() @ a + eps * (a + a.dag())
>>> jump_ops = [jnp.sqrt(kappa) * a]
>>> exp_ops = [a.dag() @ a, a]
>>> result = dq.steadystate(H, jump_ops, exp_ops=exp_ops)
>>> photon_number, amplitude = result.expects  # numerical expectation values
>>> print(f'{photon_number.real:.3f}, {amplitude:.3f}')
0.200, -0.400-0.200j
>>> alpha = -1j * eps / (1j * delta + 0.5 * kappa)
>>> print(f'{abs(alpha) ** 2:.3f}, {alpha:.3f}')  # analytical expectation values
0.200, -0.400-0.200j
```

The result holds the state in `result.state` and its expectation values in `result.expects`. A computation that does not converge raises no error: it returns the last state, with `result.infos.converged` set to `False`. Always check this flag, which batched computations set for each element:

```pycon
>>> result.infos.converged
Array(True, dtype=bool)
```

### Choosing a method

The `method` argument selects one of two methods:

| Method | Approach | When to use it |
| --- | --- | --- |
| [`TimeEvolution`][dynamiqs.method.TimeEvolution] (default) | Integrates the master equation, with `Tsit5` by default, until $\mathcal{L}(\rho)$ is small enough. | Small systems, non-unique steady states, and systems on which `LyapunovGMRES` does not converge. |
| [`LyapunovGMRES`][dynamiqs.method.LyapunovGMRES] | Solves the deflated linear system with preconditioned GMRES. | Large systems with a unique steady state, especially with a small Liouvillian gap, and reverse-mode gradients. |

The initial state and the ODE method of the time evolution are arguments of the method, as in `dq.method.TimeEvolution(rho0=rho0, ode_method=dq.method.Dopri8(rtol=1e-9, atol=1e-9))`. Continuing the last example with `LyapunovGMRES`:

```pycon
>>> method = dq.method.LyapunovGMRES()
>>> result = dq.steadystate(H, jump_ops, exp_ops=exp_ops, method=method)
>>> print(result)
==== SteadyStateResult ====
Method  : LyapunovGMRES
Infos   : converged after 1 GMRES cycles
State   : QArray complex64 (16, 16) | 2.0 Kb
Expects : Array complex64 (2,) | 0.0 Kb
>>> photon_number, amplitude = result.expects
>>> print(f'{photon_number.real:.3f}, {amplitude:.3f}')
0.200, -0.400-0.200j
```

Both methods stop when $\|\mathcal{L}(\rho)\| \leq \mathrm{atol} + \mathrm{rtol}\,\|\mathcal{L}\|$, with $\|\mathcal{L}(\rho)\|$ the Frobenius norm and $\|\mathcal{L}\| = 2\|H\| + 2\sum_k\|L_k\|^2$ (spectral norms) a bound on the norm of the Lindbladian. `LyapunovGMRES` adds a term on the trace of $\rho$ to the residual. By default `rtol` is `1e-6` and `atol` is `0`, so the criterion does not depend on the unit of the frequencies. A small residual does not imply a small error, because the error on the state is about $\|\mathcal{L}(\rho)\|$ divided by the Liouvillian gap. When the gap is small compared to $\|\mathcal{L}\|$, as for cat qubits, decrease `rtol`. With `TimeEvolution`, keep the tolerances of `ode_method` about 1000 times below `rtol`, in double precision if needed.

!!! Warning "Very slow modes in single precision"
    Single precision cannot resolve a mode that relaxes much more slowly than the rest of the system. When the Liouvillian gap is below about $10^{-5}$ times the other rates, `LyapunovGMRES` can report `converged=True` with a wrong state, and its gradient is NaN. Use double precision in this case (see [Devices and precision](devices-and-precision.md)). A gradient is also NaN if one of its linear solves does not converge, even when the state converged.

### Non-unique steady states

When the steady state is not unique, the one reached is the long-time limit of `rho0`, the initial state of [`TimeEvolution`][dynamiqs.method.TimeEvolution], which defaults to the maximally mixed state $I/n$. For example, two-photon loss $L=a^2$ conserves the photon number parity, and relaxes every state into the space spanned by $\ket0$ and $\ket1$, coherences included:

```pycon
>>> n = 8
>>> a = dq.destroy(n)
>>> H = dq.zeros(n)
>>> jump_ops = [a @ a]
>>> exp_ops = [a.dag() @ a]
>>> result = dq.steadystate(H, jump_ops, exp_ops=exp_ops)  # from I/n
>>> print(f'{result.expects[0].real:.3f}')
0.500
>>> method = dq.method.TimeEvolution(rho0=dq.fock(n, 3))
>>> result = dq.steadystate(H, jump_ops, exp_ops=exp_ops, method=method)
>>> print(f'{result.expects[0].real:.3f}')
1.000
>>> rho0 = dq.unit(dq.fock(n, 2) + dq.fock(n, 3))
>>> method = dq.method.TimeEvolution(rho0=rho0)
>>> result = dq.steadystate(H, jump_ops, method=method)
>>> print(f'{abs(result.state.to_jax()[0, 1]):.3f}')  # coherence between |0> and |1>
0.433
```

From $I/n$, half of the population is in odd Fock states, which gives $(\ket0\bra0+\ket1\bra1)/2$. From $\ket3$, the steady state is $\ket1$. From $(\ket2+\ket3)/\sqrt2$, part of the coherence survives. Use `TimeEvolution` for such systems: [`LyapunovGMRES`][dynamiqs.method.LyapunovGMRES] requires a unique steady state, and can otherwise report `converged=True` for a solution of $\mathcal{L}(\rho)=0$ which is not a density matrix, with negative eigenvalues.

## Batching steady state computations

The Hamiltonian and the jump operators can be batched as in [`dq.mesolve()`][dynamiqs.mesolve] (see the [Batching simulations](batching-simulations.md) tutorial). For example, the steady state photon number of a driven Kerr oscillator, $H = -\Delta a^\dag a + K a^{\dag2}a^2 + \epsilon(a + a^\dag)$, as a function of the detuning:

```python
n = 32
a = dq.destroy(n)
K, eps, kappa = 0.1, 1.0, 1.0
deltas = jnp.linspace(-2.0, 4.0, 61)

H = -deltas[:, None, None] * a.dag() @ a + K * a.dag() @ a.dag() @ a @ a
H = H + eps * (a + a.dag())
jump_ops = [jnp.sqrt(kappa) * a]
exp_ops = [a.dag() @ a]
method = dq.method.LyapunovGMRES()
result = dq.steadystate(H, jump_ops, exp_ops=exp_ops, method=method)

plt.plot(deltas, result.expects[:, 0].real)
plt.gca().set(xlabel=r'Detuning $\Delta$', ylabel=r'$\langle a^\dagger a\rangle$')
```

<!-- invisible-code-block: python
renderfig('steady-state-kerr-detuning')
-->

![steady-state-kerr-detuning](../../figs_docs/steady-state-kerr-detuning.png){.fig}

The Kerr term shifts the cavity frequency by about $2K\braket{a^\dag a}$, which pulls the resonance towards positive detunings and makes it asymmetric.

## Computing gradients

Each method supports one gradient:

- [`LyapunovGMRES`][dynamiqs.method.LyapunovGMRES] uses [`dq.gradient.Implicit`][dynamiqs.gradient.Implicit], which differentiates the equation $\mathcal{L}(\rho_\infty)=0$ instead of the iterations that reached $\rho_\infty$. It supports both forward and reverse modes.
- [`TimeEvolution`][dynamiqs.method.TimeEvolution] only supports [`dq.gradient.Forward`][dynamiqs.gradient.Forward], which differentiates through every step of the time evolution. Use `jax.jacfwd()` or `jax.jvp()`: reverse mode, such as `jax.grad()`, raises an error. The cost grows with the number of parameters.

For the driven cavity above, $\braket{a^\dag a}=|\alpha|^2$ is proportional to $\epsilon^2$, so its derivative is $2|\alpha|^2/\epsilon$:

```pycon
>>> n = 16
>>> a = dq.destroy(n)
>>> delta, eps, kappa = 1.0, 0.5, 1.0
>>> def photon_number(eps, method):
...     H = delta * a.dag() @ a + eps * (a + a.dag())
...     jump_ops = [jnp.sqrt(kappa) * a]
...     result = dq.steadystate(H, jump_ops, exp_ops=[a.dag() @ a], method=method)
...     return result.expects[0].real
>>> grad = jax.grad(photon_number)(eps, dq.method.LyapunovGMRES())  # reverse mode
>>> print(f'{grad:.3f}')
0.800
>>> grad = jax.jacfwd(photon_number)(eps, dq.method.TimeEvolution())  # forward mode
>>> print(f'{grad:.3f}')
0.800
>>> alpha = -1j * eps / (1j * delta + 0.5 * kappa)
>>> print(f'{2 * abs(alpha) ** 2 / eps:.3f}')  # analytical gradient
0.800
```

The implicit gradient requires a unique steady state. For a non-unique one, use `TimeEvolution`, whose gradient differentiates the evolution from `rho0`. With `TimeEvolution`, the gradient is less accurate than the state, typically by a factor of 10 to 100: decrease `rtol` accordingly. See the [Performance](performance.md#compute-steady-states-with-lyapunovgmres) tutorial for the cost of each method.
