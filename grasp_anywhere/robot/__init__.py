__all__ = ["Fetch"]


def __getattr__(name):
    if name == "Fetch":
        from .fetch import Fetch

        globals()[name] = Fetch
        return Fetch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
