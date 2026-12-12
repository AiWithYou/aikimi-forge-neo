# Gradio dependency compatibility build

This directory builds `gradio==6.17.3+aikimi.2` from the official Gradio 6.17.3 wheel identified by `upstream.json`.

The upstream wheel is downloaded from PyPI and its exact size and SHA-256 are checked before use. `UPSTREAM-METADATA`, `UPSTREAM-WHEEL`, and `LICENSE` preserve its package metadata and Apache-2.0 license.

The build allows Pillow `>=8.0,<14.0` and removes the `orjson` dependency. The routes, utilities, and JSON component (including its type stub) use a private JSON helper. It reads saved component state with the Python standard library and writes UTF-8 responses using Pydantic Core, including support for NumPy arrays and scalars. Non-finite numbers become JSON `null`.

Forge uses Gradio's response class for its preconfigured app, including the startup endpoint. Distribution metadata paths and `RECORD` are regenerated. Frontend assets, entry points, and bundled licenses retain their original bytes. The runtime's `gradio.__version__` remains 6.17.3.
