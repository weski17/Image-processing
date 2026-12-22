"""Run the lab scripts without a display, a webcam or matplotlib."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import pathlib
import runpy
import shutil
import subprocess
import sys
import tempfile
import types
from unittest import mock

import cv2 as cv

ROOT = pathlib.Path(__file__).resolve().parent.parent

GUI_FUNCTIONS = ("imshow", "waitKey", "destroyAllWindows", "namedWindow",
                 "setMouseCallback", "selectROI")


def stub_pyplot() -> mock.MagicMock:
    """Replace ``matplotlib.pyplot`` with a mock that records the calls."""
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.pyplot = mock.MagicMock()
    sys.modules["matplotlib"] = matplotlib
    sys.modules["matplotlib.pyplot"] = matplotlib.pyplot
    return matplotlib.pyplot


def load(relative_path: str) -> types.ModuleType:
    """Import a lab script as a module without running its main block."""
    stub_pyplot()
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def headless_gui():
    """Mock the OpenCV window functions and yield the mocks by name."""
    with contextlib.ExitStack() as stack:
        yield {name: stack.enter_context(mock.patch.object(cv, name))
               for name in GUI_FUNCTIONS}


def run_script(relative_path: str) -> mock.MagicMock:
    """Run a lab script as ``__main__`` from inside its folder.

    Returns:
        The mock that received the ``pyplot`` calls.
    """
    pyplot = stub_pyplot()
    path = ROOT / relative_path
    previous = os.getcwd()
    os.chdir(path.parent)
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        os.chdir(previous)
    return pyplot


def shown_images(gui: dict) -> dict:
    """Return the images passed to ``imshow``, keyed by window title."""
    return {call.args[0]: call.args[1] for call in gui["imshow"].call_args_list}


def exit_code_without_inputs(relative_path: str) -> int:
    """Run a copy of a script in an empty folder and return its exit code."""
    with tempfile.TemporaryDirectory() as folder:
        script = shutil.copy(ROOT / relative_path, folder)
        return subprocess.run([sys.executable, "-B", script], cwd=folder,
                              capture_output=True, check=False).returncode
