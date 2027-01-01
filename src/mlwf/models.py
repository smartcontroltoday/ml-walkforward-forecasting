"""The four models. Each one turns a training set into probabilities of an upward move.

A model has no access to dates, folds or test labels: it receives arrays and returns arrays.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import optuna

from mlwf import lgbm
from mlwf.data import Floats

Params = Mapping[str, float | int]


@dataclass(frozen=True, slots=True)
class Task:
    """One fit: training rows, rows to predict, seed and thread limit."""

    x: Floats
    y: Floats
    x_new: Floats
    seed: int
    threads: int


def base_rate(y: Floats) -> float:
    """Share of upward moves with add-one smoothing, so the log loss is always finite."""
    return float((y.sum() + 1) / (len(y) + 2))


def naive(task: Task, params: Params) -> Floats:
    """Always the training base rate. Uses no feature."""
    return np.full(len(task.x_new), base_rate(task.y))


def _sigmoid(z: Floats) -> Floats:
    out: Floats = np.exp(-np.logaddexp(0.0, -z))
    return out


def fit_logistic(x: Floats, y: Floats, l2: float) -> Floats:
    """Minimise mean log loss + l2/2 * |w|^2 by Newton's method. The intercept (last) is free."""
    design = np.column_stack([x, np.ones(len(x))])
    penalty = np.append(np.full(x.shape[1], l2), 0.0)
    w = np.zeros(design.shape[1])
    for _ in range(50):
        p = _sigmoid(design @ w)
        gradient = design.T @ (p - y) / len(y) + penalty * w
        hessian = (design.T * (p * (1 - p))) @ design / len(y) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        w = w - step
        if np.abs(step).max() < 1e-10:
            return w
    raise RuntimeError("logistic regression did not converge")


def logistic(task: Task, params: Params) -> Floats:
    w = fit_logistic(task.x, task.y, float(params["l2"]))
    return _sigmoid(task.x_new @ w[:-1] + w[-1])


def lightgbm(task: Task, params: Params) -> Floats:
    settings = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": int(params["num_leaves"]),
        "min_data_in_leaf": int(params["min_data_in_leaf"]),
        "lambda_l2": float(params["lambda_l2"]),
        "feature_fraction": 0.7,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "seed": task.seed,
        "num_threads": task.threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    return lgbm.fit_predict(settings, int(params["rounds"]), task.x, task.y, task.x_new)


def mlp(task: Task, params: Params) -> Floats:
    """One hidden layer, AdamW, a fixed number of epochs; the mean of three random starts."""
    import torch

    torch.set_num_threads(1)  # the network is too small to gain from more
    x = torch.from_numpy(task.x.astype(np.float32))
    y = torch.from_numpy(task.y.astype(np.float32))
    x_new = torch.from_numpy(task.x_new.astype(np.float32))
    loss_function = torch.nn.BCEWithLogitsLoss()
    total = np.zeros(len(task.x_new))
    starts = 3
    for start in range(starts):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(task.seed * 1000 + start)
            network = torch.nn.Sequential(
                torch.nn.Linear(x.shape[1], int(params["hidden"])),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(int(params["hidden"]), 1),
            )
            optimizer = torch.optim.AdamW(
                network.parameters(), lr=3e-3, weight_decay=float(params["weight_decay"])
            )
            for _ in range(int(params["epochs"])):
                for batch in torch.split(torch.randperm(len(x)), 512):
                    optimizer.zero_grad()
                    loss = loss_function(network(x[batch]).squeeze(1), y[batch])
                    loss.backward()
                    optimizer.step()
            network.eval()
            with torch.no_grad():
                total += torch.sigmoid(network(x_new).squeeze(1).double()).numpy()
    return total / starts


def _no_params(trial: optuna.Trial) -> Params:
    return {}


def _logistic_space(trial: optuna.Trial) -> Params:
    return {"l2": trial.suggest_float("l2", 1e-4, 10.0, log=True)}


def _lightgbm_space(trial: optuna.Trial) -> Params:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 3, 15),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 500, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-2, 100.0, log=True),
        "rounds": trial.suggest_int("rounds", 10, 150, log=True),
    }


def _mlp_space(trial: optuna.Trial) -> Params:
    return {
        "hidden": trial.suggest_categorical("hidden", [4, 8, 16]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1.0, log=True),
        "epochs": trial.suggest_int("epochs", 2, 15),
    }


@dataclass(frozen=True, slots=True)
class Model:
    predict: Callable[[Task, Params], Floats]
    space: Callable[[optuna.Trial], Params]
    tuned: bool = True


NAIVE = "naive"
MODELS: dict[str, Model] = {
    NAIVE: Model(naive, _no_params, tuned=False),
    "logistic": Model(logistic, _logistic_space),
    "lightgbm": Model(lightgbm, _lightgbm_space),
    "mlp": Model(mlp, _mlp_space),
}
