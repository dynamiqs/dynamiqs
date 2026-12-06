import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.method import Tsit5

from ..order import TEST_SHORT


@pytest.mark.run(order=TEST_SHORT)
def test_max_steps_error_message():
    tsave = jnp.linspace(0.0, 10.0, 3)
    method = Tsit5(max_steps=3)
    with pytest.raises(RuntimeError, match='method steps has been reached'):
        dq.sesolve(
            dq.sigmax(), dq.fock(2, 0), tsave, method=method, progress_meter=False
        )
