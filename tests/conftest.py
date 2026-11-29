"""Shared test setup: no test may reach a real spend ledger.

Every test starts with a gate that refuses all paid calls, so a test that
accidentally builds a real (paid) provider fails instead of spending or
writing to a ledger. Tests of the gate install their own.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from echochamber import spend  # noqa: E402


@pytest.fixture(autouse=True)
def _refusing_spend_gate():
    spend.set_gate(spend.SpendGate(ledger=spend._Refuse(), cap_usd=0.0,
                                   config_error="tests use no real spend ledger",
                                   log=lambda s: None))
    yield
    spend.set_gate(None)
