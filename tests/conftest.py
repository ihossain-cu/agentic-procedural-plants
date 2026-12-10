"""Test doubles: the software-preview runner stands in for Blender."""

import pytest

from flora.preview_runner import PreviewRunner


@pytest.fixture
def runner(tmp_path):
    return PreviewRunner(tmp_path / "ws")


class ScriptedLLM:
    """Returns pre-baked outputs in order; an item may be a pydantic object, an error string, or a
    function of (messages) returning one."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, messages, schema):
        self.calls.append((messages, schema))
        assert self.outputs, f"unexpected extra LLM call for {schema.__name__}"
        item = self.outputs.pop(0)
        if callable(item) and not isinstance(item, type):
            item = item(messages)
        if isinstance(item, str):
            return None, item
        assert isinstance(item, schema), f"expected {schema.__name__}, got {type(item).__name__}"
        return item, None
