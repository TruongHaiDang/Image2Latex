"""Image2Tex formula recognition."""

__all__ = ["Prediction", "Predictor"]


def __getattr__(name):
    # Keep module entry points and top-level CLI help free of ML imports.
    if name in __all__:
        from . import inference

        return getattr(inference, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
