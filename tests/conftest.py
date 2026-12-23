import matplotlib
import pytest

from .order import TEST_INSTANT, TEST_LONG, TEST_SHORT

# rough relative cost per priority, to balance the CI shards (only ratios matter)
SHARDING_WEIGHTS = {TEST_INSTANT: 0.1, TEST_SHORT: 2.0, TEST_LONG: 15.0}


@pytest.fixture(scope='session', autouse=True)
def mpl_backend():
    # use a non-interactive backend for matplotlib, to avoid opening a display window
    matplotlib.use('Agg')


def pytest_collection_modifyitems(config, items):
    # Assign a default priority of INSTANT to unmarked tests
    for item in items:
        marker = item.get_closest_marker('run')
        order = marker.kwargs.get('order') if marker else None
        item.priority = order or TEST_INSTANT

    # Sort items based on their priority
    items.sort(key=lambda x: x.priority)

    # pytest-split (`--splits`) balances the shards with these durations. By default it
    # reads them from a file, and prints that it found none before this hook runs.
    split_plugin = config.pluginmanager.get_plugin('pytestsplitplugin')
    if split_plugin is not None:
        split_plugin.cached_durations = {
            item.nodeid: SHARDING_WEIGHTS[item.priority] for item in items
        }
