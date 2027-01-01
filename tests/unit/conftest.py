import os

import pytest


@pytest.fixture(autouse=True)
def _serve_env(monkeypatch):
    """A serve installs its resolved HIBANA_* settings into os.environ (launch.run.install_env), so in-process serves
    of several targets in one pytest run would leak them into each other's resolution, and each target's context
    length is now bounded by its own native positions (NemoChonk's 1,048,576 refuses on the 27B). Every test reads and
    writes a private copy of the environment: the real one leaves the test as it entered it, whatever a fixture's
    undo replays."""
    monkeypatch.setattr(os, "environ", dict(os.environ))


@pytest.fixture(autouse=True)
def _cache_invariants(monkeypatch):
    """Every scheduler step in the unit tests ends with the prefix cache's invariants checked (`StateManager.check`:
    one lock per running request, the lock counts, the evictable totals, slot and page ownership, no private snapshot
    between steps, no dead KV), whenever the executor under the
    scheduler has a real StateManager over a radix cache."""
    from hibana.cache.request_state import StateManager
    from hibana.engine.scheduler import Scheduler

    step = Scheduler.step

    def checked(self):
        step(self)
        state = getattr(self.ex, "state", None)
        if isinstance(state, StateManager) and state.cache is not None:
            state.check()

    monkeypatch.setattr(Scheduler, "step", checked)
