"""LightGBM in a process of its own, because of OpenMP.

LightGBM's macOS wheel does not contain an OpenMP runtime; it expects Homebrew's libomp. PyTorch's
wheel brings its own copy. With both in one process the second runtime aborts the program ("OMP:
Error #15"), and without Homebrew LightGBM does not load at all.

So LightGBM runs in a worker process that never imports torch, started with PyTorch's library
folder on the loader path. The runtime then comes from the locked environment and nothing has to
be installed on the system. Linux uses the same worker, so there is one code path to test.
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import os
import sys
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np

from mlwf.data import Floats

_LOADER_PATH = "DYLD_LIBRARY_PATH"


def _torch_libraries() -> Path:
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        raise RuntimeError("torch is not installed")
    return Path(spec.origin).parent / "lib"


@contextmanager
def _loader_path() -> Iterator[None]:
    """Set the loader path while the worker starts. It has no effect on the current process."""
    if sys.platform != "darwin":
        yield
        return
    before = os.environ.get(_LOADER_PATH)
    os.environ[_LOADER_PATH] = str(_torch_libraries())
    try:
        yield
    finally:
        if before is None:
            del os.environ[_LOADER_PATH]
        else:
            os.environ[_LOADER_PATH] = before


@cache
def worker() -> ProcessPoolExecutor:
    """The worker process, started on first use and reused until the program ends."""
    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    with _loader_path():
        pool.submit(os.getpid).result()
    return pool


def _train(
    settings: Mapping[str, object], rounds: int, x: Floats, y: Floats, x_new: Floats
) -> Floats:
    import lightgbm

    booster = lightgbm.train(dict(settings), lightgbm.Dataset(x, label=y), num_boost_round=rounds)
    return np.asarray(booster.predict(x_new), dtype=np.float64)


def fit_predict(
    settings: Mapping[str, object], rounds: int, x: Floats, y: Floats, x_new: Floats
) -> Floats:
    return worker().submit(_train, settings, rounds, x, y, x_new).result()
