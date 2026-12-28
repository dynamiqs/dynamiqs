import jax
import pytest

import dynamiqs as dq

from ..order import TEST_INSTANT


@pytest.mark.run(order=TEST_INSTANT)
def test_set_matmul_precision_low():
    try:
        dq.set_matmul_precision('low')
        assert jax.config.jax_default_matmul_precision == 'bfloat16'
    finally:
        dq.set_matmul_precision('highest')
