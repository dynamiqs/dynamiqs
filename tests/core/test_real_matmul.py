import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.integrators.core.diffrax_integrator import (
    _MIN_DIMENSION_REAL_MATMUL,
    _matmul,
)

from ..order import TEST_SHORT


@pytest.mark.run(order=TEST_SHORT)
def test_real_matmul():
    # on CPU, `_matmul` multiplies complex matrices of this size as real ones
    n = _MIN_DIMENSION_REAL_MATMUL
    keys = jax.random.split(jax.random.key(0))
    x = jax.random.normal(keys[0], (n, n), dtype=complex)
    y = jax.random.normal(keys[1], (3, n, n), dtype=complex)
    x, y = dq.asqarray(x, dims=(2, n // 2)), dq.asqarray(y, dims=(2, n // 2))
    result, expected = _matmul(x, y), x @ y
    assert result.dims == expected.dims
    assert result.dtype == expected.dtype
    assert jnp.allclose(result.to_jax(), expected.to_jax(), atol=1e-3)
