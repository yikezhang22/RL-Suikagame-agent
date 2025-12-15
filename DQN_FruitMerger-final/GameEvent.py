"""
GameEvent: Event system for handling user input in the game.
"""

import enum
import typing


class EventType(enum.Enum):
    """Event types for game interactions"""
    LBUTTONDOWN = (1,)  # Left mouse button down
    MOUSEMOVE = (2,)    # Mouse movement
    RBUTTONDOWN = (3,)  # Right mouse button down (restart)


class Event:
    """Base event class"""
    def __init__(self, type: EventType):
        self.type = type

    def __str__(self) -> str:
        keys = [k for k in dir(self) if not k.startswith("__")]
        assert "type" in keys
        kvs = dict([(k, getattr(self, k)) for k in keys if k != "type"])
        return f'Event {self.type.name} {", ".join([f"{k}={v}" for k, v in kvs.items()])}'


class MouseEvent(Event):
    """Mouse event with position"""
    def __init__(self, type: EventType, pos: tuple[int, int]):
        self.pos = pos
        super().__init__(type)


class GameEventBase:
    """Base class for objects that handle events"""
    def __init__(self):
        self.__events = []

    def add_event(self, event: Event):
        """Add event to queue"""
        self.__events.append(event)

    @property
    def events(self) -> typing.List[Event]:
        """Get and clear all queued events"""
        _events = self.__events[:]
        self.__events.clear()
        return _events


if __name__ == "__main__":
    base = GameEventBase()
    base.add_event(MouseEvent(EventType.LBUTTONDOWN, (1, 2)))
    
    for e in base.events:
        print(e)