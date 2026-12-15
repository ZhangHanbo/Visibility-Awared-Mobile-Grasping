from importlib import import_module

__all__ = [
    "robot",
    "samplers",
    "stage_planners",
    "utils",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return import_module(f".{name}", __name__)
