import time

import pytest

from dynamiqs.progress_meter import _DiffraxTqdmProgressMeter

from ..order import TEST_SHORT


@pytest.mark.run(order=TEST_SHORT)
def test_tqdm_progress_meter_redraws_after_slowdown(capsys):
    meter = _DiffraxTqdmProgressMeter()
    bar = meter._init_bar()

    # a fast step followed by a much smaller one, each after tqdm's `mininterval`
    for progress in (0.5, 0.501):
        time.sleep(0.15)
        meter._step_bar(bar, progress)

    output = capsys.readouterr().err  # read before `close()`, which also redraws
    bar.close()

    assert '50.1%' in output
