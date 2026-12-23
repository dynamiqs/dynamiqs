import diffrax as dx
import jax.numpy as jnp
import pytest

from dynamiqs.integrators.core.diffrax_integrator import pid_controller
from dynamiqs.method import Tsit5

from ..order import TEST_INSTANT, TEST_SHORT

TOL = 1e-4


def controllers() -> tuple[dx.PIDController, dx.PIDController]:
    method = Tsit5(rtol=TOL, atol=TOL)
    diffrax_controller = dx.PIDController(
        rtol=TOL,
        atol=TOL,
        safety=method.safety_factor,
        factormin=method.min_factor,
        factormax=method.max_factor,
    )
    return pid_controller(method), diffrax_controller


def next_factor(controller: dx.PIDController, errors: list[float]) -> float:
    # the size of the step that follows steps of size 0.1 with these scaled errors,
    # over 0.1
    term = dx.ODETerm(lambda t, y, args: -y)  # noqa: ARG005
    y = jnp.array([1.0, 1.0])
    _, state = controller.init(term, 0.0, 0.1, y, 0.1, None, term.vf, 5)
    t0 = 0.0
    for error in errors:
        y_error = jnp.full(2, error * 2 * TOL)  # atol + rtol * |y| = 2 * TOL
        _, next_t0, next_t1, _, state, _ = controller.adapt_step_size(
            t0, t0 + 0.1, y, y, None, y_error, 5, state
        )
        t0 = next_t0
    return float((next_t1 - next_t0) / 0.1)


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize(
    ('errors', 'expected'),
    [
        # the error grows fast enough to reach 1 at the next step: shrink
        ([0.8, 0.9], 0.9 * 0.9**-0.2),
        # the last accepted step counts, not the rejected step in between
        ([0.5, 4.0, 0.9], 0.9 * 0.9**-0.2),
        # the error grows too slowly to reach 1 at the next step: keep the step
        ([0.7, 0.8], 1.0),
        # the error grows, but the usual rule does not ask for a smaller step
        ([0.01, 0.5], 0.9 * 0.5**-0.2),
        # zero error: the step grows by `max_factor`
        ([0.5, 0.0], 5.0),
    ],
    ids=['fast-growth', 'after-rejected', 'slow-growth', 'small-error', 'zero-error'],
)
def test_step_after_accepted_step(errors, expected):
    controller, diffrax_controller = controllers()
    assert next_factor(controller, errors) == pytest.approx(expected, rel=1e-5)
    # Diffrax never shrinks the step after an accepted step
    assert next_factor(diffrax_controller, errors) == pytest.approx(
        max(expected, 1.0), rel=1e-5
    )


@pytest.mark.run(order=TEST_INSTANT)
@pytest.mark.parametrize('ulps', [4, 1])
def test_step_after_rejected_step_of_few_ulps(ulps):
    # a rejected step of a few ULP of the time: the factor times its length rounds
    # back to the same end (4 ULP), or to an empty step (1 ULP)
    controller, _ = controllers()
    term = dx.ODETerm(lambda t, y, args: -y)  # noqa: ARG005
    y = jnp.array([1.0, 1.0])
    t0 = jnp.array(100.0)
    ulp = jnp.spacing(t0)
    t1 = t0 + ulps * ulp
    _, state = controller.init(term, t0, t1, y, ulps * ulp, None, term.vf, 5)
    # a scaled error just above 1 asks for a factor just below `safety_factor`, a
    # large one for `min_factor`
    error = 1.1 if ulps == 4 else 1e6
    y_error = jnp.full(2, error * 2 * TOL)
    keep_step, next_t0, next_t1, *_ = controller.adapt_step_size(
        t0, t1, y, y, None, y_error, 5, state
    )
    assert not keep_step
    assert next_t0 == t0
    # one ULP shorter, or one ULP long if the rejected step was already that short
    assert next_t1 == t0 + max(ulps - 1, 1) * ulp


diffrax_rejects_steps = pytest.mark.xfail(
    reason="Diffrax's controller never shrinks the step after an accepted step, so "
    'it rejects about one step out of five here; an XPASS means the installed '
    'Diffrax does it: raise the `diffrax` lower bound to that release, then remove '
    'the shrink after an accepted step from `_PIDController`',
    raises=AssertionError,
    strict=True,
)


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize(
    'index',
    [pytest.param(1, marks=diffrax_rejects_steps), 0],
    ids=['diffrax', 'dynamiqs'],
)
def test_few_rejected_steps_at_stability_limit(index):
    # y' = a y with a fast decay rate: once the fast entry has decayed, stability
    # limits the step of an explicit method, not accuracy
    rates = jnp.array([-1000.0, -1.0 + 5.0j])
    y0 = jnp.array([1.0 + 0.0j, 1.0 + 0.0j])
    sol = dx.diffeqsolve(
        dx.ODETerm(lambda t, y, args: rates * y),  # noqa: ARG005
        dx.Tsit5(),
        0.0,
        2.0,
        None,
        y0,
        stepsize_controller=controllers()[index],
        max_steps=10_000,
    )
    exact = jnp.exp(rates * 2.0) * y0
    assert jnp.allclose(sol.ys[-1], exact, rtol=0, atol=10 * TOL)
    assert 20 * sol.stats['num_rejected_steps'] < sol.stats['num_steps']
