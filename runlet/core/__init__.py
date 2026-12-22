"""Domain layer: pure value objects, contracts and the tool loop state machine.

Nothing here imports an adapter, a transport, a database or an HTTP client.
"""

from . import events

__all__ = ["events"]
