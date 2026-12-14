"""Test-wide setup: the network guard (AT-11) is on for every test."""

from collections.abc import Iterator

import netguard
import pytest


@pytest.fixture(autouse=True, scope="session")
def _no_network() -> Iterator[None]:
    netguard.install()
    yield
    netguard.uninstall()
