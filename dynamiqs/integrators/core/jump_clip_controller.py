"""Diffrax's `ClipStepSizeController`, with three workarounds for Diffrax 0.7.2.

1. **Steps after a jump time move with it** (diffrax issue #772, fixed by diffrax pull
   request #773). Without this, derivatives with respect to close jump times are wrong
   by orders of magnitude. See `_drop_step_tangent`.
   To remove: once Diffrax fixes it, move the `diffrax` pin in `pyproject.toml` to
   that release. The strict xfail `test_derivative_wrt_close_jump_times[diffrax]`
   then passes and fails the test suite: remove `_drop_step_tangent`.

2. **The next jump time is found without a loop** (diffrax issue #776, fixed by diffrax
   pull request #777). Diffrax searches it with two `while_loop`s. On GPU, each loop
   iteration copies its condition to the host. `JumpClipController` counts the jump
   times before `t` instead, in one reduction. To do so, it swaps Diffrax's private
   `_find_idx_with_hint` while `adapt_step_size` is traced.
   To remove: once Diffrax has no loops, move the `diffrax` pin to that release. The
   strict xfail `test_diffrax_search_is_loop_free` then passes and fails the test
   suite: remove the swap (`_clip`, `_find_idx_by_counting`,
   `private_search_available` and their tests).

3. **A step that stops just short of a jump time ends where the clip would end it**
   (diffrax issue #810).
   With equally spaced jump times and a constant step, a proposed step can end a few
   rounding errors before the next jump time. Diffrax leaves it alone. The next step
   is then a sliver, and the step size regrows from it. See `_snap_to_jump`.
   To remove: once Diffrax does it, move the `diffrax` pin to that release. The
   strict xfail `test_no_sliver_step_before_jump[diffrax]` then passes and fails the
   test suite: remove `_snap_to_jump`.

Once all three are removed, use `dx.ClipStepSizeController` in `diffrax_integrator.py`
and delete this module and its tests.

This module reads private parts of Diffrax. If a release changes them, a test fails as
a reminder: `test_private_search_exists` for `_find_idx_with_hint` (the controller then
falls back to Diffrax's own search), `test_private_clip_state` for the state of
`ClipStepSizeController` (`step_info`, `jump_info`, `reject_info`).
"""

from __future__ import annotations

import diffrax as dx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import ArrayLike

try:
    import diffrax._step_size_controller.clip as dx_clip
except ImportError:  # moved in a newer Diffrax: fall back to its search
    dx_clip = None


def private_search_available() -> bool:
    """Whether Diffrax's private `_find_idx_with_hint`, which `JumpClipController`
    replaces, is where it expects it.
    """
    return dx_clip is not None and callable(
        getattr(dx_clip, '_find_idx_with_hint', None)
    )


def _find_idx_by_counting(t: ArrayLike, ts: Array | None, hint: ArrayLike) -> ArrayLike:
    # index of the first element of the sorted `ts` strictly greater than `t`, as
    # Diffrax's `_find_idx_with_hint` (whose `hint` is only a starting point)
    if ts is None:
        return 0
    return jnp.sum(ts <= t, dtype=jnp.result_type(hint))


def _get_t(i: ArrayLike, ts: Array) -> Array:
    # `ts[i]`, or `inf` past the end, as Diffrax's clip
    if len(ts) == 0:
        return jnp.asarray(jnp.inf)
    return jnp.where(i == len(ts), jnp.inf, ts[jnp.minimum(i, len(ts) - 1)])


def _drop_step_tangent(
    next_t0: Array,
    next_t1: Array,
    made_jump: Array,
    step_info: tuple[Array, Array] | None,
    jump_info: tuple[Array, Array] | None,
) -> Array:
    # Why: a step clipped to end just before a jump time can be tiny, but the
    # derivative of its length, d(jump) - d(t0), is of order 1. `PIDController` then
    # carries this derivative into every following step.
    # What: after a step that landed on a jump time or a `step_ts` time, give the
    # proposed `next_t1` the derivative of `next_t0`, keeping its value. The following
    # steps then move with the time just landed on.
    # This gives the same values as diffrax#773, bit for bit, including its two
    # exceptions: a `next_t1` clipped to the next jump time keeps the clip's
    # derivative, and so does one clipped to the next `step_ts` time, unless the step
    # landed on a jump.
    # It assumes, as for every controller dynamiqs builds, that the inner controller
    # never reports `made_jump`, and that rejected steps are not stored.
    move = jnp.asarray(False)
    if step_info is not None:
        # `index` is that of the first `step_ts` time after the step's end
        index, ts = step_info
        last = _get_t(index - 1, ts)
        landed = (index > 0) & ((last == next_t0) | (last == eqxi.nextafter(next_t0)))
        move = landed & (next_t1 != _get_t(index, ts))
    move = move | made_jump
    if jump_info is not None:
        index, ts = jump_info
        move = move & (next_t1 != eqxi.prevbefore(_get_t(index, ts)))
    moved_t1 = jax.lax.stop_gradient(next_t1) + (
        next_t0 - jax.lax.stop_gradient(next_t0)
    )
    return jnp.where(move, moved_t1, next_t1)


def _snap_to_jump(
    next_t0: Array, next_t1: Array, jump_info: tuple[Array, Array] | None
) -> Array:
    # Why: with equally spaced jump times and a step the inner controller keeps
    # constant, a proposed step can end a few rounding errors short of the next jump
    # time. The clip leaves it alone, the step after it is the sliver up to the jump,
    # and the inner controller then regrows the step from that sliver.
    # What: end such a step at the clip's end instead, just before the jump time, as
    # the clip does for a longer proposal. The gap must be both
    # - a rounding error: less than 8 machine epsilons of the larger time, which is 8
    #   to 16 ULP of it,
    # - negligible next to the step: stretching a step of a few ULP onto the jump time
    #   can multiply its length, and get it rejected.
    # A `step_ts` time that close before a jump time is stepped over.
    if jump_info is None:
        return next_t1
    index, ts = jump_info
    end = eqxi.prevbefore(_get_t(index, ts))
    gap = end - next_t1
    scale = jnp.maximum(jnp.abs(next_t0), jnp.abs(end))
    rounding_error = gap < 8 * jnp.finfo(next_t1.dtype).eps * scale
    negligible = gap < 0.01 * (next_t1 - next_t0)
    return jnp.where(rounding_error & negligible, end, next_t1)


class JumpClipController(dx.ClipStepSizeController):
    """Diffrax's `ClipStepSizeController`, with steps that move with the jump and
    `step_ts` times they land on, a loop-free search of the next jump, and no sliver
    step before a jump.
    """

    def __init__(
        self,
        controller: dx.AbstractAdaptiveStepSizeController,
        step_ts: ArrayLike | None = None,
        jump_ts: ArrayLike | None = None,
    ):
        super().__init__(controller, step_ts=step_ts, jump_ts=jump_ts)

    def adapt_step_size(self, *args, **kwargs) -> tuple:
        keep_step, next_t0, next_t1, made_jump, state, result = self._clip(
            *args, **kwargs
        )
        assert state.reject_info is None  # see `_drop_step_tangent`
        # A rejected step is retried shorter: stretching the retry back to the same
        # end would reject it again, until `max_steps`.
        snapped_t1 = _snap_to_jump(next_t0, next_t1, state.jump_info)
        next_t1 = jnp.where(keep_step, snapped_t1, next_t1)
        next_t1 = _drop_step_tangent(
            next_t0, next_t1, made_jump, state.step_info, state.jump_info
        )
        return keep_step, next_t0, next_t1, made_jump, state, result

    def _clip(self, *args, **kwargs) -> tuple:
        clip = dx_clip
        if clip is None or not private_search_available():
            return super().adapt_step_size(*args, **kwargs)
        # swap Diffrax's search while this method is traced
        find_idx = clip._find_idx_with_hint
        clip._find_idx_with_hint = _find_idx_by_counting  # ty: ignore[invalid-assignment]
        try:
            return super().adapt_step_size(*args, **kwargs)
        finally:
            clip._find_idx_with_hint = find_idx
