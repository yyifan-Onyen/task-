"""Inductive low-rank transfer of task edit responses and fixed-information controls."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from tgte.lete_house import unpack_edit
from tgte.tte_panel import ALIASES
from tgte.tte_pool import SEED

TREE = dict(
    max_iter=80,
    learning_rate=0.06,
    max_leaf_nodes=7,
    min_samples_leaf=12,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED,
)
PENALTY = 0.10
RANK = 2


def onehot(key, vocabulary):
    return [int(key == item) for item in vocabulary.split()]


def features(env, m, c):
    """Fixed structural covariates available before a single agent attempts the edit."""
    task = m["task"]
    edit = c["edit"]
    lengths = [len(c["actions"]), len(m["original_actions"]), len(edit)]
    if env == "web":
        ranks = list(m["ranks"].values())
        eligible = c["ranks"]
        cap = next((e["value"] for e in edit if e["field"] == "max_cents"), task["below"])
        return (
            lengths
            + c["simple"]
            + [
                len(task["terms"]),
                len(task["original"]),
                task["below"],
                len(ranks),
                min(ranks),
                min(eligible) == 1,
                min(eligible) <= 10,
                min(eligible) == min(ranks),
                len(eligible) / len(ranks),
                sum(r <= 10 for r in eligible),
                cap / task["below"],
                sum(len(str(e["value"])) for e in edit),
            ]
            + onehot(task["category"], "beauty garden electronics fashion grocery")
        )
    obj, dest, ops = unpack_edit(task["id"], edit)
    _, origin, _ = unpack_edit(task["id"], [])
    places = (
        "Fridge Microwave Cabinet CounterTop SinkBasin DiningTable SideTable Shelf GarbageCan CoffeeMachine"
    )
    return (
        lengths
        + [
            origin != dest,
            len(ops),
            "clean" in ops,
            "cool" in ops,
            "heat" in ops,
            sum(a.startswith("open ") for a in c["actions"]),
            sum(a.startswith("open ") for a in m["original_actions"]),
            sum(a.startswith("go to ") for a in c["actions"]),
        ]
        + onehot(obj, "Apple Egg Tomato Potato Cup Mug Pan Bowl Pot Plate")
        + onehot(dest, places)
        + onehot(origin, places)
    )


def matrix(panel):
    return np.array(
        [[features(panel.env, panel.menus[i], c) for c in panel.menus[i]["choices"]] for i in panel.ids],
        dtype=np.float64,
    )


def augment(x, p):
    """First column = measured success on the unedited parent, repeated within parent."""
    b = np.broadcast_to(np.asarray(p)[..., None], x.shape[:-1])
    return np.concatenate([b[..., None], x], axis=-1)


def fit_sources(x, base, edited):
    """One fit per source. Only training parents enter this function."""
    models = {}
    for alias, b, y in zip(ALIASES, base, edited, strict=True):
        inputs = augment(x, b).reshape(y.size, -1)
        models[alias] = {}
        for label, scores in [("delta", b[:, None] - y), ("absolute", y)]:
            models[alias][label] = HistGradientBoostingRegressor(**TREE).fit(inputs, scores.ravel())
        models[alias]["structural"] = HistGradientBoostingRegressor(**TREE).fit(
            inputs[:, 1:], (b[:, None] - y).ravel()
        )
    return models


def evaluate_functions(models, x):
    shape = x.shape[:-1]
    return np.stack([m.predict(x.reshape(-1, x.shape[-1])).reshape(shape) for m in models], axis=-1)


@dataclass
class Basis:
    """Project h onto g + Z v. With full retained rank, Z is centered and Z'Z / A = I."""

    models: list
    z: np.ndarray

    @classmethod
    def learn(cls, models, reference, rank=RANK):
        raw = evaluate_functions(models, reference)
        centered = raw - raw.mean(axis=-1, keepdims=True)
        a = len(models)
        gram = centered.reshape(-1, a).T @ centered.reshape(-1, a)
        _, vectors = np.linalg.eigh(gram)
        # Recenter even when eigenvalues are tied or the source functions are constant.
        axes = vectors[:, ::-1][:, : min(rank, a - 1)]
        axes -= axes.mean(axis=0)
        return cls(models, np.sqrt(a) * axes)

    def design(self, x):
        raw = evaluate_functions(self.models, x)
        g = raw.mean(axis=-1)
        v = (raw - g[..., None]) @ self.z / len(self.models)
        return g, v


def calibrate(v, y, penalty=PENALTY):
    return np.linalg.solve(v.T @ v + penalty * np.eye(v.shape[1]), v.T @ y)


@dataclass
class Transfer:
    """All source parameters and test designs are fixed before consuming calibration scores."""

    g: np.ndarray
    v: np.ndarray
    absolute: bool

    def predict(self, which, measured, test_idx, base, shared=True, personal=True):
        g = self.g if shared else np.zeros_like(self.g)
        w = self.v[which]
        z = calibrate(w, measured - g[which]) if personal else np.zeros(w.shape[1])
        estimate = g[test_idx] + self.v[test_idx] @ z
        return np.clip(estimate if self.absolute else base[:, None] - estimate, 0, 1), z


def standardize(x):
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)


def apply_standard(x, mean, scale):
    return np.clip((x - mean) / scale, -5, 5)


def target_only(x, y, test):
    if not len(y):
        return test[..., 0]
    transform = standardize(x)
    model = Ridge(alpha=10).fit(apply_standard(x, *transform), y)
    output = model.predict(apply_standard(test.reshape(-1, test.shape[-1]), *transform))
    return np.clip(output.reshape(test.shape[:-1]), 0, 1)


def fit_rasch(x, y):
    """Explanatory one-parameter IRT. Item difficulty is a function of public features.

    x has shape (agents, items, covariates). y holds eight-trial proportions.
    A centered scalar ability per agent is fitted jointly with regularized item effects.
    """
    agents, items, dim = x.shape
    x = x.reshape(-1, dim)
    transform = standardize(x)
    xx = apply_standard(x, *transform)

    def objective(par):
        theta = par[:agents] - par[:agents].mean()
        beta = par[agents:-1]
        logits = (xx @ beta).reshape(agents, items) + par[-1] + theta[:, None]
        loss = np.sum(np.logaddexp(0, logits) - y * logits) * 8
        residual = (expit(logits) - y) * 8
        ability = residual.sum(axis=1)
        grad = np.r_[ability - ability.mean(), xx.T @ residual.ravel(), residual.sum()]
        reg = np.r_[par[:agents], 10 * beta, 0.01 * par[-1]]
        return loss + 0.5 * (par @ reg), grad + reg

    fit = minimize(
        objective,
        np.zeros(agents + dim + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-11},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return transform, fit.x[agents:-1], fit.x[-1]


def rasch_difficulty(fit, x):
    transform, beta, bias = fit
    return -(apply_standard(x, *transform) @ beta + bias)


def rasch_predict(d, y, test):
    # Scalar MAP for a new ability, with N(0, 1) prior. Bracketed Newton steps.
    theta = 0.0
    lo, hi = -50.0, 50.0
    for _ in range(60):
        prob = expit(theta - d)
        grad = theta + 8 * np.sum(prob - y)
        if abs(grad) < 1e-10:
            break
        if grad < 0:
            lo = theta
        else:
            hi = theta
        move = theta - grad / (1 + 8 * np.sum(prob * (1 - prob)))
        theta = move if lo < move < hi else (lo + hi) / 2
    return expit(theta - test)
