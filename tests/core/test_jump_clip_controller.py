import diffrax as dx
import diffrax._step_size_controller.clip as dx_clip
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dynamiqs as dq
from dynamiqs.integrators.core.jump_clip_controller import (
    JumpClipController,
    _find_idx_by_counting,
    private_search_available,
)

from ..order import TEST_INSTANT, TEST_LONG, TEST_SHORT


@pytest.mark.run(order=TEST_INSTANT)
def test_find_idx_matches_diffrax():
    # the loop-free search returns Diffrax's index, wherever t falls (before, between,
    # on and after the jump times) and whatever the hint
    ts = jnp.array([0.1, 0.4, 0.4, 0.7, 1.5])
    for t in [-1.0, 0.1, 0.25, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]:
        for hint in range(len(ts) + 1):
            expected = dx_clip._find_idx_with_hint(t, ts, jnp.array(hint))
            assert int(_find_idx_by_counting(t, ts, jnp.array(hint))) == int(expected)
    assert _find_idx_by_counting(0.3, None, 0) == np.int64(0)


@pytest.mark.run(order=TEST_INSTANT)
def test_private_search_exists():
    # JumpClipController replaces this private function of Diffrax; if a release moved
    # or renamed it, the controller falls back to Diffrax's search (with while loops):
    # find its new home, or drop the controller if the new search has no while loop
    assert private_search_available()


@pytest.mark.run(order=TEST_INSTANT)
def test_private_clip_state():
    # the private state `_drop_step_tangent` reads: if this fails, update it
    step_ts = jnp.array([0.5, 0.8])
    controller = dx.ClipStepSizeController(
        dx.PIDController(rtol=1e-3, atol=1e-3),
        step_ts=step_ts,
        jump_ts=jnp.array([0.9]),
    )
    term = dx.ODETerm(lambda t, y, args: -y)  # noqa: ARG005
    y0 = jnp.array(1.0)
    _, state = controller.init(term, 0.0, 1.0, y0, 0.5, None, term.vf, 5)
    keep_step, next_t0, *_, state, _ = controller.adapt_step_size(
        0.0, 0.5, y0, y0, None, jnp.array(0.0), 5, state
    )
    assert keep_step
    assert next_t0 == 0.5
    index, ts = state.step_info
    assert index == 1
    assert jnp.array_equal(ts, step_ts)
    assert state.jump_info is not None
    assert state.reject_info is None


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.xfail(
    reason="diffrax#776: Diffrax's search of the next `step_ts` or `jump_ts` time "
    'compiles to while loops; an XPASS means the installed Diffrax has none: see the '
    'docstring of `jump_clip_controller.py` for what to remove',
    raises=AssertionError,
    strict=True,
)
def test_diffrax_search_is_loop_free():
    # the lowered program, not the jaxpr: a `scan` or `fori_loop` is no `while` in the
    # jaxpr, but still an XLA while loop
    if not private_search_available():
        pytest.skip('Diffrax moved its search: see `test_private_search_exists`')
    ts = jnp.linspace(0.0, 1.0, 10)
    search = jax.jit(lambda t: dx_clip._find_idx_with_hint(t, ts, 0))
    assert 'stablehlo.while' not in search.lower(0.5).as_text()


diffrax_sliver_step = pytest.mark.xfail(
    reason='diffrax#810: a step ends a few rounding errors before a jump time, and '
    'the next step is a sliver; an XPASS means the installed Diffrax fixed it: '
    'see the docstring of `jump_clip_controller.py` for what to remove',
    raises=AssertionError,
    strict=True,
)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    'controller',
    [
        pytest.param(dx.ClipStepSizeController, marks=diffrax_sliver_step),
        JumpClipController,
    ],
    ids=['diffrax', 'dynamiqs'],
)
def test_no_sliver_step_before_jump(controller):
    # y' = -y with 23 equally spaced jump times and a step that cannot grow: every
    # step is one whole interval between two jump times. After a sliver step the step
    # stays a sliver, and the solve stops at `max_steps`.
    edges = jnp.linspace(0.0, 1.0, 25)
    stepsize_controller = controller(
        dx.PIDController(rtol=1e-3, atol=1e-3, factormax=1.0), jump_ts=edges[1:-1]
    )
    sol = dx.diffeqsolve(
        dx.ODETerm(lambda t, y, args: -y),  # noqa: ARG005
        dx.Tsit5(),
        0.0,
        1.0,
        1 / 24,
        jnp.array(1.0),
        stepsize_controller=stepsize_controller,
        max_steps=100,
        throw=False,
    )
    assert sol.stats['num_steps'] == 24


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize(
    ('start', 'stop', 'error', 'accepted'),
    [(1000, 0, 1.03, False), (12, 8, 0.0, True)],
    ids=['rejected', 'tiny'],
)
def test_step_before_jump_is_not_stretched(start, stop, error, accepted):
    # The step from `start` to `stop` (in ULP before the jump) leads to a proposed step
    # that ends a few ULP short of the jump. Stretching it onto the jump would undo the
    # rejection, or double the tiny step. `safety=1.0` keeps the retry of the rejected
    # step close to the rejected end.
    jump = jnp.float32(1000.5)
    end = jnp.nextafter(jump, 0.0)
    ulp = jump - end
    t0, t1 = end - start * ulp, end - stop * ulp
    controller = JumpClipController(
        dx.PIDController(rtol=0.0, atol=1.0, safety=1.0, factormax=1.0),
        jump_ts=jump[None],
    )
    y = jnp.float32(0.0)
    _, state = controller.init(None, t0, jump + 1, y, t1 - t0, None, None, 5)

    keep_step, _, next_t1, *_ = controller.adapt_step_size(
        t0, t1, y, y, None, jnp.float32(error), 5, state
    )

    assert keep_step == accepted
    assert next_t1 < end


diffrax_tangent_blowup = pytest.mark.xfail(
    reason='diffrax#772: the derivative with respect to close traced jump times blows '
    'up; an XPASS means the installed Diffrax fixed it: see the docstring of '
    '`jump_clip_controller.py` for what to remove',
    raises=AssertionError,
    strict=True,
)


@pytest.fixture
def _double_precision():
    # the `step_ts` half of `_drop_step_tangent` only shows below single precision
    prev_x64 = jax.config.read('jax_enable_x64')
    dq.set_precision('double')
    yield
    dq.set_precision('double' if prev_x64 else 'single')


@pytest.mark.run(order=TEST_LONG)
@pytest.mark.usefixtures('_double_precision')
@pytest.mark.parametrize(
    ('controller', 'mode', 'with_step_ts'),
    [
        # one case is enough to tell when Diffrax is fixed
        pytest.param(
            dx.ClipStepSizeController, 'forward', False, marks=diffrax_tangent_blowup
        ),
        # one case per half of `_drop_step_tangent`
        (JumpClipController, 'forward', False),
        (JumpClipController, 'reverse', True),
    ],
    ids=['diffrax', 'dynamiqs-forward', 'dynamiqs-reverse'],
)
def test_derivative_wrt_close_jump_times(controller, mode, with_step_ts):
    # y' = -20 y + 15 on 7 pulses 0.04 apart, whose 14 edges all move with `shift`;
    # from y(2) = Σ_k 0.75 (exp(-20 (2 - end_k)) - exp(-20 (2 - start_k))),
    # dy(2)/dshift = Σ_k 15 (exp(-20 (2 - end_k)) - exp(-20 (2 - start_k)))
    def edges(shift):
        length = (1.78 - 6 * 0.04) / 7
        starts = 0.1 + jnp.arange(7.0) * (length + 0.04) + shift
        return starts, starts + length

    def y_end(shift):
        starts, ends = edges(shift)

        def vector_field(t, y, args):
            pulses = (t >= starts) & (t < ends)
            return -20.0 * y + 15.0 * jnp.sum(jnp.where(pulses, 1.0, 0.0))

        stepsize_controller = controller(
            dx.PIDController(rtol=1e-8, atol=1e-8),
            jump_ts=jnp.sort(jnp.concatenate([starts, ends])),
            step_ts=jnp.linspace(0.0, 2.0, 101) if with_step_ts else None,
        )
        adjoint = (
            dx.ForwardMode() if mode == 'forward' else dx.RecursiveCheckpointAdjoint()
        )
        sol = dx.diffeqsolve(
            dx.ODETerm(vector_field),
            dx.Tsit5(),
            0.0,
            2.0,
            None,
            0.0,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
        )
        return sol.ys[0]

    shift = 0.013
    starts, ends = edges(shift)
    exact = jnp.sum(
        15.0 * (jnp.exp(-20.0 * (2.0 - ends)) - jnp.exp(-20.0 * (2.0 - starts)))
    )
    if mode == 'forward':
        _, derivative = jax.jvp(y_end, (shift,), (1.0,))
    else:
        derivative = jax.grad(y_end)(shift)
    assert jnp.allclose(derivative, exact, rtol=1e-6)
