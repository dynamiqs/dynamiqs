import jax
import jax.numpy as jnp
import pytest

import dynamiqs as dq
from dynamiqs.gradient import BackwardCheckpointed
from dynamiqs.method import Expm, Rouchon2, Tsit5

from ..integrator_tester import IntegratorTester
from ..order import TEST_LONG
from ..systems import dense_composite_ocavity, dia_composite_ocavity


@pytest.mark.run(order=TEST_LONG)
class TestMESolveComposite(IntegratorTester):
    # `Expm` builds the full Liouvillian, the others apply the composite operators to
    # the state mode by mode
    @pytest.mark.parametrize('system', [dense_composite_ocavity, dia_composite_ocavity])
    def test_correctness(self, system):
        self._test_correctness(system, Tsit5())

    @pytest.mark.parametrize('method', [Expm(), Rouchon2(dt=1e-3)])
    def test_correctness_methods(self, method):
        self._test_correctness(dense_composite_ocavity, method)

    def test_gradient(self):
        self._test_gradient(dia_composite_ocavity, Tsit5(), BackwardCheckpointed())

    def test_exp_ops(self):
        # on an A100 with JAX 0.11.0, in double precision, XLA computes wrong
        # expectation values for this solve if the full matrix of `N` is built at each
        # save time
        with jax.enable_x64(True):
            a, b = dq.destroy(2, 6, layout=dq.dense)
            c, _ = dq.destroy(2, 6, layout=dq.dense, composite=True)
            N = c.dag() @ c
            H = 3.5 * b.dag() @ b + 0.3 * (a @ b.dag() + a.dag() @ b)
            H += dq.pwc([0.0, 0.4, 1.0], [1.0, -1.0], b + b.dag())
            H += dq.stack([x * a.dag() @ a for x in (0.0, 0.7, 1.3)])
            psi0 = dq.unit(dq.fock((2, 6), (1, 0)) + dq.fock((2, 6), (0, 1)))

            result = dq.mesolve(H, [0.3 * a], psi0, [0.0, 0.3, 1.0], exp_ops=[N])
            expected = dq.expect(N, result.states)
            assert jnp.allclose(result.expects[:, 0], expected)
