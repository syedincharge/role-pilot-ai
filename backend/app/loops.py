"""Event-loop factory. Exists purely because of a Windows/psycopg incompatibility.

Windows' default asyncio loop is ProactorEventLoop, and psycopg 3 REFUSES to run
async on it. A selector-based loop is required. Linux/macOS are unaffected.

We use asyncio.run(..., loop_factory=...) rather than the old
asyncio.set_event_loop_policy(), because event-loop policies are deprecated in
modern Python.
"""

import asyncio
import selectors
import sys
from collections.abc import Callable


def selector_loop_factory() -> Callable[[], asyncio.AbstractEventLoop]:
    """Return a loop factory psycopg can actually use on this platform."""
    if sys.platform == "win32":
        return lambda: asyncio.SelectorEventLoop(selectors.SelectSelector())
    return asyncio.new_event_loop
