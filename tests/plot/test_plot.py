import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib import pyplot as plt

from dynamiqs import coherent, plot, stack, todm
from dynamiqs.utils.wigner_utils import _diag_element, wigner

from ..order import TEST_SHORT

# TODO : add comparison with analytical wigner for coherent states and cat states


@pytest.mark.run(order=TEST_SHORT)
class TestPlots:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.psis = stack([coherent(10, x) for x in np.linspace(0, 1, 10)])
        self.rhos = stack(list(map(todm, self.psis)))

    @pytest.fixture(autouse=True)
    def _teardown(self):
        # once the test is finished, pytest will go back here and run the code after
        # the yield statement
        yield
        plt.close('all')

    def test_plot_wigner_psi(self):
        plot.wigner(self.psis[0])

    def test_plot_wigner_psis(self):
        plot.wigner_mosaic(self.psis)

    def test_plot_wigner_rho(self):
        plot.wigner(self.rhos[0])

    def test_plot_wigner_rhos(self):
        plot.wigner_mosaic(self.rhos)

    def test_plot_wigner_mosaic_selects_evenly_spaced_states(self):
        # 3 states out of 10 must be the first, middle and last ones
        plot.wigner_mosaic(self.psis, n=3, xmax=2.0, npixels=11)
        images = [ax.images[0].get_array() for ax in plt.gcf().axes]
        _, _, expected = wigner(self.psis[np.array([0, 4, 9])], 2.0, 2.0, 11)
        np.testing.assert_allclose(images, expected.mT, atol=1e-6)

    def test_wigner_gif_matches_gifit(self):
        # `wigner_gif` reuses a single figure, `gifit` creates one per frame
        kwargs = dict(xmax=4.0, ymax=2.0, vmax=0.3, cross=True)
        gif = plot.wigner_gif(self.psis, npixels=21, **kwargs)
        _, _, wig = wigner(self.psis, 4.0, 2.0, 21)
        expected = plot.gifit(plot.wigner_data)(
            wig, w=5.0, h=2.5, colorbar=False, **kwargs
        )
        assert gif.data == expected.data

    def test_diag_element(self):
        mat = jnp.arange(25).reshape(5, 5)
        for diag in range(-4, 5):
            diag_len = 5 - abs(diag)
            for element in range(-diag_len + 1, diag_len):
                x = _diag_element(mat, diag, element)
                y = np.diag(mat, diag)[element]
                err_msg = (
                    f'Failed for diag = {diag}, element = {element}, expected "{y}",'
                    f' got "{x}"'
                )
                assert x == y, err_msg

    def test_wigner_psi_xvec_yvec(self):
        vec = np.linspace(-5, 5, 10)
        wigner(self.psis[0], xvec=vec)
        wigner(self.psis[0], yvec=vec)
        wigner(self.psis[0], xvec=vec, yvec=vec)

    @pytest.mark.parametrize('start', [-3, -1, 0, 2])
    def test_pwc_pulse_time_axis(self, start):
        _, ax = plt.subplots()
        plot.pwc_pulse([start, start + 1, start + 2], [1, 2], ax=ax)
        assert ax.get_xlim() == (start, start + 2)
