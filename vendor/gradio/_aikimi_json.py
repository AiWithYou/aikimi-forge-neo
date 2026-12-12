"""JSON used by Gradio component state, responses, and value comparisons."""

from json import JSONDecodeError, loads

import numpy as np
from pydantic_core import PydanticSerializationError, to_json

__all__ = ["JSONDecodeError", "dumps", "loads"]


def dumps(value, *, default=None):
    def fallback(obj):
        if isinstance(obj, (np.ndarray, np.generic)):
            return obj.tolist()
        if default is not None:
            return default(obj)
        raise TypeError(f"Cannot serialize {type(obj).__name__}")

    try:
        return to_json(value, inf_nan_mode="null", fallback=fallback)
    except PydanticSerializationError as exc:
        # Gradio's deep_equal falls back to object equality on TypeError.
        raise TypeError(str(exc)) from exc
