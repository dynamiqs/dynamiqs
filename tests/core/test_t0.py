import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq

from ..order import TEST_SHORT

H, L, psi0 = dq.sigmax(), 0 * dq.sigmaz(), dq.fock(2, 0)
key = jax.random.key(0)


def low_rank(tsave, **kwargs):
    method = dq.method.LowRank(rank=2, key=key)
    return dq.mesolve(H, [L], psi0, tsave, method=method, **kwargs).expects


def event(tsave, **kwargs):
    method = dq.method.Event(dtmax=1e-2)
    return dq.jssesolve(H, [L], psi0, tsave, key[None], method=method, **kwargs).expects


def event_noclick(tsave, **kwargs):
    method = dq.method.Event(dtmax=1e-2, smart_sampling=True)
    result = dq.jssesolve(H, [L], psi0, tsave, key[None], method=method, **kwargs)
    return result.infos.noclick_expects


@pytest.mark.run(order=TEST_SHORT)
@pytest.mark.parametrize('solve', [low_rank, event, event_noclick])
def test_t0(solve):
    # the solve starts at t0, before the first save time: <sz> = cos(2 (t - t0))
    tsave = jnp.array([0.5, 1.0])
    expects = solve(tsave, exp_ops=[dq.sigmaz()], t0=0.2)
    expected = jnp.cos(2 * (tsave - 0.2))
    assert jnp.allclose(expects.real.squeeze(), expected, atol=1e-4)
