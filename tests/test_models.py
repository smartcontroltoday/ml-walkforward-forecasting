from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from mlwf import lgbm
from mlwf.data import Floats
from mlwf.models import MODELS, Task, fit_logistic
from mlwf.walkforward import log_loss

PARAMS: dict[str, dict[str, float | int]] = {
    "naive": {},
    "logistic": {"l2": 1e-3},
    "lightgbm": {"num_leaves": 7, "min_data_in_leaf": 50, "lambda_l2": 1.0, "rounds": 80},
    "mlp": {"hidden": 8, "weight_decay": 0.01, "epochs": 10},
}


def sample(n: int, seed: int) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.4 + 1.2 * x[:, 0])))).astype(float)
    return x, y


def task(seed: int = 1) -> tuple[Task, Floats]:
    (x, y), (x_new, y_new) = sample(3000, 0), sample(2000, 1)
    return Task(x, y, x_new, seed=seed, threads=2), y_new


@pytest.mark.parametrize("name", ["logistic", "lightgbm", "mlp"])
def test_model_learns_a_real_relation(name: str) -> None:
    work, y_new = task()
    p = MODELS[name].predict(work, PARAMS[name])
    baseline = MODELS["naive"].predict(work, {})
    assert ((p > 0) & (p < 1)).all()
    assert log_loss(y_new, p).mean() < log_loss(y_new, baseline).mean() - 0.05


@pytest.mark.parametrize("name", list(MODELS))
def test_same_seed_gives_identical_predictions(name: str) -> None:
    first, second = (MODELS[name].predict(task()[0], PARAMS[name]) for _ in range(2))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("name", ["lightgbm", "mlp"])
def test_seed_is_used(name: str) -> None:
    first, second = (MODELS[name].predict(task(s)[0], PARAMS[name]) for s in (1, 2))
    assert (first != second).any()


def test_naive_ignores_features() -> None:
    work, _ = task()
    p = MODELS["naive"].predict(work, {})
    assert set(p) == {(work.y.sum() + 1) / (len(work.y) + 2)}


def test_logistic_solution_is_the_minimum() -> None:
    x, y = sample(500, 2)
    l2 = 0.05
    w = fit_logistic(x, y, l2)

    def objective(v: Floats) -> float:
        p = 1 / (1 + np.exp(-(x @ v[:-1] + v[-1])))
        return float(log_loss(y, p).mean() + l2 / 2 * (v[:-1] ** 2).sum())

    best = objective(w)
    for i in range(len(w)):
        for step in (-1e-3, 1e-3):
            moved = w.copy()
            moved[i] += step
            assert objective(moved) > best


def _images() -> list[str]:
    """Shared libraries of the worker process that are OpenMP runtimes (macOS only)."""
    import ctypes

    import lightgbm  # noqa: F401

    dyld = ctypes.CDLL(None)
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    names = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
    return [
        name
        for name in names
        if name.rsplit("/", 1)[-1].startswith(("libomp", "libiomp", "libgomp"))
    ]


def _loaded_torch() -> bool:
    return "torch" in sys.modules


@pytest.mark.skipif(sys.platform != "darwin", reason="inspects the macOS loader")
def test_worker_has_one_openmp_runtime_from_the_environment() -> None:
    images = lgbm.worker().submit(_images).result()
    assert len(images) == 1
    assert images[0].endswith("torch/lib/libomp.dylib")


def test_worker_never_imports_torch() -> None:
    MODELS["lightgbm"].predict(task()[0], PARAMS["lightgbm"])
    assert not lgbm.worker().submit(_loaded_torch).result()


def test_both_libraries_work_in_one_program() -> None:
    """In a fresh interpreter, alternating, because import order matters for OpenMP."""
    code = """
import numpy as np
from mlwf.models import MODELS, Task
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)); y = (x[:, 0] > 0).astype(float)
    job = Task(x, y, x, 1, 2)
    gbm = {"num_leaves": 4, "min_data_in_leaf": 20, "lambda_l2": 1.0, "rounds": 5}
    net = {"hidden": 4, "weight_decay": 0.01, "epochs": 1}
    for _ in range(2):
        MODELS["mlp"].predict(job, net)
        MODELS["lightgbm"].predict(job, gbm)
    print("ok")
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.stdout.strip() == "ok", done.stderr
