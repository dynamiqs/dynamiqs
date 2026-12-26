import diffrax as dx
import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.method import Event, Tsit5

from ..order import TEST_SHORT

# The Hamiltonians below are proportional to sigma_x at all times, so H(t) commutes
# with itself and the exact solution is exp(-i theta(t) sigma_x) |psi0> with
# theta(t) the integral of the modulation.


def square_wave(t):
    # square wave of period 1, discontinuous at every multiple of 0.5 and of vanishing
    # integral over each period
    return jnp.where(jnp.sin(2 * jnp.pi * t) >= 0, 1.0, -1.0)


def solve(H, tsave, **kwargs):
    psi0 = dq.fock(2, 0)
    return dq.sesolve(H, psi0, tsave, method=Tsit5(), progress_meter=False, **kwargs)


@pytest.mark.run(order=TEST_SHORT)
def test_declared_discontinuities_improve_adaptive_stepping():
    # both Hamiltonians define the exact same vector field, but only the first one
    # declares where it jumps. The square wave has a vanishing integral over each
    # period, so the exact state is |psi0> at every integer time.
    tsave = jnp.arange(6.0)
    disc_ts = 0.5 * jnp.arange(11)
    declared = solve(
        dq.modulated(square_wave, dq.sigmax(), discontinuity_ts=disc_ts), tsave
    )
    hidden = solve(dq.modulated(square_wave, dq.sigmax()), tsave)
    psi0 = dq.fock(2, 0)
    error = lambda result: jnp.abs(result.states.to_jax() - psi0.to_jax()).max()
    assert declared.infos.nrejected < 0.5 * hidden.infos.nrejected
    assert error(declared) < error(hidden)


@pytest.mark.run(order=TEST_SHORT)
def test_repeated_discontinuity_ts():
    # `discontinuity_ts` is sorted but not deduplicated, here because both terms of the
    # sum jump at the same times
    times = jnp.linspace(0.0, 1.0, 6)
    values = jnp.array([1.0, -3.0, 5.0, -2.0, 4.0])
    H = dq.pwc(times, values, dq.sigmax()) + dq.pwc(times, values, dq.sigmax())
    assert len(H.discontinuity_ts) == 2 * len(times)

    tsave = jnp.linspace(0.0, 1.0, 11)
    states = solve(H, tsave).states
    expected = solve(dq.pwc(times, 2 * values, dq.sigmax()), tsave).states
    assert jnp.allclose(states.to_jax(), expected.to_jax(), atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_gradient_wrt_discontinuity_time():
    # the vector field depends on the switching time tau only through where it jumps,
    # so the derivative vanishes unless the steps are clipped to tau
    v0, v1 = 1.3, -0.7

    def population(tau):
        H = dq.pwc(jnp.stack([0.0, tau, 1.0]), jnp.array([v0, v1]), dq.sigmax())
        result = solve(H, jnp.array([0.0, 1.0]), gradient=dq.gradient.Forward())
        return jnp.abs(result.states[-1].to_jax()[0, 0]) ** 2

    # |⟨0|psi(1)⟩|² = cos²(theta) with theta = v0 tau + v1 (1 - tau)
    tau = 0.37
    theta = v0 * tau + v1 * (1 - tau)
    expected = -jnp.sin(2 * theta) * (v0 - v1)
    assert jnp.allclose(jax.jacfwd(population)(tau), expected, rtol=1e-3)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    'progress_meter', [dq.TqdmProgressMeter(), dq.TextProgressMeter()]
)
def test_gradient_wrt_discontinuity_time_with_progress_meter(progress_meter):
    # the progress meters display the solver's time, which depends on tau: the
    # derivative must go through them as without a meter
    def population(tau, meter):
        H = dq.pwc(jnp.stack([0.0, tau, 1.0]), jnp.array([1.3, -0.7]), dq.sigmax())
        result = dq.sesolve(
            H,
            dq.fock(2, 0),
            jnp.array([0.0, 1.0]),
            method=Tsit5(),
            gradient=dq.gradient.Forward(),
            progress_meter=meter,
        )
        return jnp.abs(result.states[-1].to_jax()[0, 0]) ** 2

    expected = jax.jacfwd(lambda tau: population(tau, False))(0.37)
    assert jnp.allclose(
        jax.jacfwd(lambda tau: population(tau, progress_meter))(0.37), expected
    )


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('ulps', [0, 1])
@pytest.mark.parametrize('jump_trajectories', [False, True])
def test_discontinuity_at_last_save_time(ulps, jump_trajectories):
    # The drive drops to zero exactly at the last save time, or one ULP (unit in the
    # last place) before it. Every saved state must still be exact.
    tsave = jnp.linspace(0.0, 3.0, 11)
    edge = tsave[-1]
    for _ in range(ulps):
        edge = jnp.nextafter(edge, -jnp.inf)
    H = dq.pwc(jnp.stack([0.0, 1.5, edge]), jnp.array([1.6, -1.1]), dq.sigmax())
    # The tight tolerances are on purpose: with the default ones, this test also
    # passes without the workaround for Diffrax.
    psi0, method = dq.fock(2, 0), Tsit5(rtol=1e-9, atol=1e-9)
    if jump_trajectories:
        # The jump operator is proportional to the identity, so a click does not
        # change the state. Every trajectory must be exact, whatever its clicks.
        jump_ops = [jnp.sqrt(0.5) * dq.eye(2)]
        keys = jax.random.split(jax.random.key(42), 4)
        method = Event(noclick_method=method, dtmax=0.1)
        result = dq.jssesolve(H, jump_ops, psi0, tsave, keys, method=method)
    else:
        result = dq.sesolve(H, psi0, tsave, method=method, progress_meter=False)

    theta = jnp.where(tsave < 1.5, 1.6 * tsave, 2.4 - 1.1 * (tsave - 1.5))
    expected = jnp.stack([jnp.cos(theta), -1j * jnp.sin(theta)], axis=-1)[..., None]
    assert jnp.allclose(result.states.to_jax(), expected, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('ulps', [[2], [1, 3]])
def test_close_discontinuities_at_last_save_time(ulps):
    # Drives that drop to zero a few ULP before the last save time, as when their edges
    # and the save times are computed in different ways: the solve must end before all
    # these jumps.
    tsave = jnp.linspace(0.0, 3.0, 11)
    H = dq.zeros(2)
    for n in ulps:
        edge = tsave[-1]
        for _ in range(n):
            edge = jnp.nextafter(edge, -jnp.inf)
        edges = jnp.stack([0.0, 1.5, edge])
        H = H + dq.pwc(edges, jnp.array([1.6, -1.1]) / len(ulps), dq.sigmax())

    # tight tolerances, as in the test above
    method = Tsit5(rtol=1e-9, atol=1e-9)
    result = dq.sesolve(H, dq.fock(2, 0), tsave, method=method, progress_meter=False)

    theta = jnp.where(tsave < 1.5, 1.6 * tsave, 2.4 - 1.1 * (tsave - 1.5))
    expected = jnp.stack([jnp.cos(theta), -1j * jnp.sin(theta)], axis=-1)[..., None]
    assert jnp.allclose(result.states.to_jax(), expected, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_short_bins_at_last_save_time():
    # At a late time in single precision, each bin of the drive lasts 13 ULP: the solve
    # must end before the last jump, not before all of them.
    t0, nbins = 1e5, 200
    edges = jnp.linspace(t0, t0 + 20.0, nbins + 1, dtype=jnp.float32)
    H = dq.pwc(edges, jnp.full(nbins, 0.05), dq.sigmax())
    tsave = jnp.linspace(t0, t0 + 20.0, 5, dtype=jnp.float32)
    method = Tsit5(rtol=1e-3, atol=1e-3)

    result = dq.sesolve(H, dq.fock(2, 0), tsave, method=method, progress_meter=False)

    # the time between two jumps is only known to a few ULP: the tolerance is loose
    theta = 0.05 * (tsave - t0)
    expected = jnp.stack([jnp.cos(theta), -1j * jnp.sin(theta)], axis=-1)[..., None]
    assert jnp.allclose(result.states.to_jax(), expected, atol=0.2)


@pytest.fixture
def _double_precision():
    prev_x64 = jax.config.read('jax_enable_x64')
    dq.set_precision('double')
    yield
    dq.set_precision('double' if prev_x64 else 'single')


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.usefixtures('_double_precision')
def test_discontinuity_with_single_precision_save_times():
    H = dq.pwc([0.0, 1.0, 3.0], [1.6, -1.1], dq.sigmax())
    tsave = jnp.linspace(0.0, 2.0, 5)

    states = solve(H, tsave.astype(jnp.float32)).states.to_jax()

    assert jnp.allclose(states, solve(H, tsave).states.to_jax())


@pytest.mark.run(order=TEST_SHORT)
def test_discontinuity_with_integer_save_times():
    H = dq.pwc(jnp.array([0.0, 1.0, 3.0]), jnp.array([1.6, -1.1]), dq.sigmax())
    tsave = jnp.arange(4)

    result = solve(H, tsave)

    theta = jnp.where(tsave < 1, 1.6 * tsave, 1.6 - 1.1 * (tsave - 1))
    expected = jnp.stack([jnp.cos(theta), -1j * jnp.sin(theta)], axis=-1)[..., None]
    assert jnp.allclose(result.states.to_jax(), expected, atol=1e-5)


@pytest.mark.run(order=TEST_SHORT)
def test_gradient_wrt_last_save_time_at_discontinuity():
    # The drive ends at 3, the last save time T, so the solve ends one ULP before T.
    # The derivative with respect to T must still be that of the state at T.
    H = dq.pwc(jnp.array([0.0, 1.5, 3.0]), jnp.array([1.6, -1.1]), dq.sigmax())

    def population(T):
        result = solve(H, jnp.stack([0.0, 1.0, T]), gradient=dq.gradient.Forward())
        return jnp.abs(result.states[-1].to_jax()[0, 0]) ** 2

    # |⟨0|psi(T)⟩|² = cos²(theta) with theta = 1.6 * 1.5 - 1.1 (T - 1.5)
    theta = 2.4 - 1.1 * 1.5
    expected = 1.1 * jnp.sin(2 * theta)
    assert jnp.allclose(jax.jacfwd(population)(3.0), expected, rtol=1e-4)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.xfail(
    reason='diffrax#791: with a jump at t1, the saved state at t1 stays `inf`; an '
    'XPASS means the installed Diffrax saves it: remove the block "end the solve '
    'just before a jump at t1" of `DiffraxIntegrator.diffeqsolve`',
    raises=AssertionError,
    strict=True,
)
def test_diffrax_saves_at_jump_at_t1():
    # Diffrax alone, in single precision: a rotation at speed 1.6 up to 1.5, -1.1
    # up to 3, then 0, solved up to t1 = 3 with both jump times declared
    def f(t, y, args):
        h = jnp.where(t < 1.5, 1.6, jnp.where(t < 3.0, -1.1, 0.0))
        return h * jnp.stack([-y[1], y[0]])

    controller = dx.ClipStepSizeController(
        dx.PIDController(rtol=1e-9, atol=1e-9), jump_ts=jnp.array([1.5, 3.0])
    )
    saveat = dx.SaveAt(ts=jnp.linspace(0.0, 3.0, 11))
    solution = dx.diffeqsolve(
        dx.ODETerm(f),
        dx.Tsit5(),
        0.0,
        3.0,
        None,
        jnp.array([1.0, 0.0]),
        saveat=saveat,
        stepsize_controller=controller,
    )
    assert jnp.all(jnp.isfinite(solution.ys[-1]))
