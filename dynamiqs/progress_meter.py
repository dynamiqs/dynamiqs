from abc import abstractmethod

import diffrax as dx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import PyTree
from tqdm import tqdm

__all__ = ['NoProgressMeter', 'TextProgressMeter', 'TqdmProgressMeter']


class AbstractProgressMeter(eqx.Module):
    """Abstract base class for progress meters.

    Implement this class to define a custom progress meter. Pass an instance to a
    deterministic solver ([`dq.sesolve()`][dynamiqs.sesolve],
    [`dq.mesolve()`][dynamiqs.mesolve], [`dq.sepropagator()`][dynamiqs.sepropagator],
    [`dq.mepropagator()`][dynamiqs.mepropagator] or [`dq.floquet()`][dynamiqs.floquet])
    via the `progress_meter` argument. The stochastic solvers have no progress meter.
    """

    @abstractmethod
    def to_diffrax(self) -> dx.AbstractProgressMeter:
        pass


class NoProgressMeter(AbstractProgressMeter):
    """Progress meter that produces no output.

    Pass to a deterministic solver via `progress_meter=dq.NoProgressMeter()` (or
    equivalently `progress_meter=False`) to suppress all progress output.
    """

    # dummy init to have the signature in the documentation
    def __init__(self):
        pass

    def to_diffrax(self) -> dx.AbstractProgressMeter:
        return dx.NoProgressMeter()


class TextProgressMeter(AbstractProgressMeter):
    """Plain-text progress meter that prints to standard output.

    Prints a simple text line updated in place during the integration. Useful in
    environments where tqdm is not available or not desired.
    """

    # dummy init to have the signature in the documentation
    def __init__(self):
        pass

    def to_diffrax(self) -> dx.AbstractProgressMeter:
        return dx.TextProgressMeter()


def _format_duration(duration_s: float) -> str:
    hours, remainder = divmod(duration_s, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = seconds * 1000

    if hours > 0:  # e.g. 34h07m37s
        return f'{hours:02.0f}h{minutes:02.0f}m{seconds:02.0f}s'
    elif minutes > 0:  # e.g. 07m37s
        return f'{minutes:02.0f}m{seconds:02.0f}s'
    elif seconds >= 1:  # e.g. 56.79s
        return f'{seconds:.2f}s'
    else:  # e.g. 789.12ms
        return f'{milliseconds:.2f}ms'


class _TqdmCustom(tqdm):
    @property
    def format_dict(self):  # noqa: ANN202
        d = super().format_dict

        # compute and format remaining
        n, total, rate, elapsed = (d[k] for k in ['n', 'total', 'rate', 'elapsed'])
        if elapsed == 0:
            remaining_custom = '?'
        else:
            remaining = (total - n) / rate if rate and total else 0
            remaining_custom = _format_duration(remaining)

        # format elapsed
        elapsed_custom = _format_duration(elapsed)

        # update dict
        d.update(elapsed_custom=elapsed_custom, remaining_custom=remaining_custom)

        return d


class _DiffraxTqdmProgressMeter(dx.TqdmProgressMeter):
    @staticmethod
    def _init_bar() -> tqdm:
        bar_format = (
            '|{bar}| {percentage:5.1f}% ◆ elapsed {elapsed_custom} '
            '◆ remaining {remaining_custom}'
        )
        # with the default `miniters`, tqdm learns a minimum progress increment from
        # the fastest rate seen, and the bar freezes if the solve then slows down
        return _TqdmCustom(total=100, unit='%', bar_format=bar_format, miniters=0)

    @staticmethod
    def _step_bar(bar: tqdm, progress: float | Array | np.ndarray) -> None:
        # update already redraws at most every mininterval, so skip refresh
        bar.n = round(100 * float(progress), 2)
        bar.update(n=0)


class TqdmProgressMeter(AbstractProgressMeter):
    """tqdm progress bar (default progress meter).

    Displays a rich progress bar powered by [tqdm](https://github.com/tqdm/tqdm),
    showing percentage completion, elapsed time, and estimated remaining time.

    This is the default progress meter of all deterministic solvers when
    `progress_meter=None` (unless overridden globally with
    [`dq.set_progress_meter()`][dynamiqs.set_progress_meter]).

    Pass `progress_meter=True` or `progress_meter=dq.TqdmProgressMeter()` explicitly
    to force it.
    """

    # dummy init to have the signature in the documentation
    def __init__(self):
        pass

    def to_diffrax(self) -> dx.AbstractProgressMeter:
        return _DiffraxTqdmProgressMeter()


class _StopGradientProgressMeter(dx.AbstractProgressMeter):
    """Wraps a Diffrax progress meter: the progress it displays carries no tangent.

    Diffrax computes the progress from the solver's times, which depend on traced
    jump times (e.g. a pulse edge passed as `discontinuity_ts`). Its meters then
    reduce the progress over the batch with `unvmap` primitives that have no
    differentiation rule, so forward-mode derivatives with respect to those times
    raise `NotImplementedError`. The progress is only displayed: drop its tangent.
    """

    meter: dx.AbstractProgressMeter

    def init(self) -> PyTree:
        return self.meter.init()

    def step(self, state: PyTree, progress: float | Array | np.ndarray) -> PyTree:
        return self.meter.step(state, jax.lax.stop_gradient(jnp.asarray(progress)))

    def close(self, state: PyTree) -> None:
        self.meter.close(state)


def to_diffrax(progress_meter: AbstractProgressMeter) -> dx.AbstractProgressMeter:
    """The Diffrax progress meter of a dynamiqs one, safe to differentiate through."""
    return _StopGradientProgressMeter(progress_meter.to_diffrax())
