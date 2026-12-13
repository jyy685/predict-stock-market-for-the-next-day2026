"""V6 conditional experts, controlled network increments and V7 distribution regressions."""
import numpy as np
from scipy.special import logit, ndtri, softmax
from scipy.spatial.distance import cdist
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from market_models import Forecast, normal_scores, within_day
from snapshot_features import SEED

STATES = ("broad", "concentrated", "panic", "weak", "mixed")
CONTROLS = ("guard_only", "guard_combined")
CANDIDATES = ("V6-A", "V6-B", "V7-A")
OUTCOMES = ["rate", "stay", "bounce"]


def regimes(day):
    """Soft state membership using one market snapshot. No sample-fitted thresholds."""
    b = day.breadth.to_numpy()
    prior = b - day.pulse.to_numpy()
    # Sector concentration mechanically rises when fewer names advance.
    excess = (day.up_concentration.to_numpy() - .36 * (1 - b)) / .055
    division = (day.sector_spread.to_numpy() - .19) / .06
    turnover = (day.turn_iqr.to_numpy() - .41) / .10
    up = (b - .55) / .12
    down = (.37 - b) / .12
    breadth_split = np.clip(.65 * excess + .35 * division, -1.7, 1.7)
    weak = np.clip((.42 - prior) / .10 - .8 * day.pulse.to_numpy(), -1.6, 1.6)
    logits = np.column_stack([up - breadth_split, up + breadth_split,
                              down - weak, down + weak,
                              .42 + .52 * division + .22 * turnover - 1.6 * abs(b - .46)])
    return softmax(logits, axis=1)


def persistence_band(day):
    return np.select([day.persistence > .025, day.persistence < -.025],
                     ["trend", "reversal"], default="neutral")


def confirmed_trend(rows, ids):
    """Second smallest of four observable gaps. One large gap cannot trigger the gate."""
    gaps = []
    for k in range(4):
        current = rows[f"s{k}"].to_numpy()
        previous = rows[f"s{k + 1}"].to_numpy()
        rates = []
        for value in (1, -1):
            mask = (current != 0) & (previous == value)
            total = np.bincount(ids, weights=mask)
            up = np.bincount(ids, weights=mask & (current == 1))
            rates.append(up / np.maximum(total, 1))
        gaps.append(rates[0] - rates[1])
    return np.partition(gaps, 1, axis=0)[1]


def context(day):
    b = day.breadth.to_numpy() - .5
    p = day.persistence.to_numpy()
    spread = day.up_concentration.to_numpy()
    turn = day.turn_iqr.to_numpy()
    return np.column_stack([b, p, day.pulse, day.mean5, spread, turn,
                            b * p, p * turn, p * spread, p * b * spread])


def segmented(day):
    b = day.breadth.to_numpy()
    return np.column_stack([b, np.maximum(b[:, None] - [.25, .5, .75], 0)])


def controls(day):
    b = day.breadth.to_numpy()
    return np.column_stack([b, b * b, day.persistence, day.mean5, day.pulse, day.sector_spread])


def network(day, prefix):
    real = day.filter(regex="^real_").to_numpy()
    random = day.filter(regex="^null_").to_numpy()
    if prefix == "excess":
        return real - random
    return real if prefix == "real" else random


def design(day, key):
    if key == "piecewise":
        return segmented(day)
    if key == "spline":
        return day[["breadth"]].to_numpy()
    if key == "gam":
        return day[["breadth", "persistence", "pulse", "turn_iqr", "up_concentration"]].to_numpy()
    return context(day)


def fit_nonlinear(day, residual):
    models = {}
    for key in ("piecewise", "spline", "gam", "tree", "interactions"):
        x = design(day, key)
        if key in ("spline", "gam"):
            reg = make_pipeline(SplineTransformer(n_knots=4, degree=3, include_bias=False),
                                StandardScaler(), Ridge(alpha=200))
        elif key == "tree":
            reg = GradientBoostingRegressor(n_estimators=32, max_depth=2, min_samples_leaf=18,
                                            learning_rate=.035, random_state=SEED)
        else:
            reg = make_pipeline(StandardScaler(), Ridge(alpha=160))
        models[key] = reg.fit(x, residual)
    return models


def distribution_inputs(day):
    w = day.filter(regex="^w_").to_numpy()
    marginal = w.reshape(len(day), -1, 12)[:, :, [0, 6]].reshape(len(day), -1)
    return {"marginal": marginal, "sliced": w, "embedding": day.filter(regex="^k_").to_numpy()}


class DistributionModel:
    """Only information stored at fit time can be retrieved as a historical neighbor."""
    def fit(self, day):
        self.inputs = distribution_inputs(day)
        self.dates = day.index.to_numpy()
        self.target = day.rate.to_numpy()
        self.offset = self.target.mean()
        widths = self.widths(self.inputs)
        self.reference = np.sort(widths, axis=0)
        anchor = self.anchor(widths)
        self.residual = self.target - Ridge(alpha=10).fit(anchor[:, None], self.target).predict(anchor[:, None])
        self.kernels = {}
        self.bandwidth = {}
        for key, ref in self.inputs.items():
            distance = self.distances(key, ref)
            scale = np.median(distance[np.triu_indices(len(distance), 1)])
            self.bandwidth[key] = max(scale, 1e-8)
            self.kernels[key] = KernelRidge(alpha=2., kernel="precomputed").fit(
                self.kernel(key, distance), self.target - self.offset)
        return self

    @staticmethod
    def widths(inputs):
        # Midpoints 10.5/41 and 30.5/41 are close to the two quartiles.
        quantiles = inputs["marginal"].reshape(len(inputs["marginal"]), 41, 2)
        return quantiles[:, 30] - quantiles[:, 10]

    def anchor(self, widths):
        ranks = np.column_stack([np.searchsorted(ref, x, side="right")
                                 for ref, x in zip(self.reference.T, widths.T)])
        return ndtri(np.clip((ranks - .5) / len(self.reference), .005, .995)).mean(1)

    def distances(self, key, x):
        metric = "euclidean" if key == "embedding" else "cityblock"
        dist = cdist(x, self.inputs[key], metric=metric)
        return dist if key == "embedding" else dist / x.shape[1]

    def kernel(self, key, distance):
        return np.exp(-distance / self.bandwidth[key])

    def predict(self, day):
        if min(day.index) <= self.dates.max() + 1:
            raise ValueError("Historical retrieval must precede the evaluation block by at least two days")
        results = {}
        inputs = distribution_inputs(day)
        corrections = []
        for key, x in inputs.items():
            distance = self.distances(key, x)
            kernel = self.kernel(key, distance)
            results[key] = self.kernels[key].predict(kernel)
            order = np.argsort(distance, axis=1, kind="stable")
            for count in (12, 32):
                ids = order[:, :count]
                weights = np.take_along_axis(kernel, ids, axis=1)
                results[f"{key}_knn{count}"] = np.average(
                    self.target[ids], axis=1, weights=weights) - self.offset
                if count == 32 and key in ("sliced", "embedding"):
                    corrections.append(np.average(self.residual[ids], axis=1, weights=weights))
        # Match the scale of market and stock scores without normalizing over future dates.
        signals = {k: v / .08 for k, v in results.items()}
        signals["width_only"] = self.anchor(self.widths(inputs))
        signals["width_retrieval"] = signals["width_only"] + .25 * np.mean(corrections, axis=0) / .08
        return signals


def stock_experts(rows, ids, rank, state, trend):
    def z(values):
        return within_day(np.asarray(values, dtype=float), ids)

    sign = rows.sign.to_numpy(float)
    momentum = z(sign + .7 * rows.ret_rank + .25 * rows["hist"])
    reversal = z(-rows.ret_rank - .25 * rows.streak)
    # A positive peer signal matters most for a lagging stock.
    catch_up = z(np.maximum(rows.n0.to_numpy() - .5 * rows.n1.to_numpy(), 0.) * (sign < 0))
    broad, concentrated, panic, weak, mixed = state.T
    impulse = trend * (.65 + .35 * (broad + weak))
    oversold = (1 - trend) * (panic + concentrated)
    beta = .05 * (1 + .40 * mixed - .25 * (broad + weak))
    adjusted = rank + .50 * impulse[ids] * momentum + .14 * oversold[ids] * reversal
    return {
        "momentum": z(rank + .50 * impulse[ids] * momentum),
        "reversal": z(rank + .14 * oversold[ids] * reversal),
        "catch_up": z(rank + .15 * catch_up),
        "adaptive": z(adjusted),
        "network": z(adjusted + .15 * (mixed + broad)[ids] * catch_up),
        "beta": beta[ids],
    }


class RegimeModel:
    def fit(self, day, rows):
        if day.index.max() >= 250 or rows.date_enc.max() != day.index.max():
            raise ValueError("Only the Train prefix can be fitted")
        self.v5 = Forecast().fit(day, rows)
        self.distribution = DistributionModel().fit(day)
        base = normal_scores(day, self.v5.reference)[:, :3].mean(1)
        y = logit((day.rate.to_numpy() * day.n.to_numpy() + .5) / (day.n.to_numpy() + 1))
        residual = y - Ridge(alpha=10).fit(base[:, None], y).predict(base[:, None])
        self.nonlinear = fit_nonlinear(day, residual)
        # Partial out the observable breadth and state on both sides of the graph regression.
        control = controls(day)
        remaining = residual - Ridge(alpha=.01).fit(control, residual).predict(control)
        self.graph = {}
        for key in ("real", "null", "excess"):
            x = network(day, key)
            projection = Ridge(alpha=.01).fit(control, x)
            reg = make_pipeline(StandardScaler(), Ridge(alpha=250)).fit(
                x - projection.predict(control), remaining)
            self.graph[key] = projection, reg
        # Estimate small deviations from the common signed breadth slope in each regime.
        signal = normal_scores(day, self.v5.reference)[:, 4]
        self.gate = Ridge(alpha=80).fit(regimes(day) * signal[:, None], residual)
        return self

    def predict(self, day, rows, rank):
        if any(c in day for c in OUTCOMES) or "label" in rows:
            raise ValueError("Remove outcomes before inference")
        ids = day.index.get_indexer(rows.date_enc)
        if np.any(ids < 0) or len(rank) != len(ids):
            raise ValueError("Panel and market dates differ")
        old = self.v5.predict(day, rows, rank)
        scores = {key: old[key] for key in (*CONTROLS, "guard_stock", "guard_breadth", "base")}
        factors = normal_scores(day, self.v5.reference)
        breadth = factors[:, 4]
        base = factors[:, :3].mean(1)
        state = regimes(day)
        broad, concentrated, panic, weak, mixed = state.T
        raw = day.persistence.to_numpy()
        trend = np.tanh(np.maximum(raw, 0.) / .05)
        stable = old["guard_only"] - .05 * rank
        # Mix dispersion, continuation and mean reversion. Strong trends suppress reversal.
        continuation = trend * (.55 + .45 * (broad + weak))
        reversion = (1 - trend) * (concentrated + panic) * np.tanh(np.maximum(-raw, 0.) / .05)
        direction = (.25 * continuation - .10 * reversion) * breadth
        correction = self.gate.predict(state * breadth[:, None])
        market = stable + direction[ids]
        learned = stable + (direction + .35 * (1 - trend) * correction)[ids]
        row = stock_experts(rows, ids, rank, state, trend)
        active = row["beta"] * row["adaptive"]
        scores["momentum_only"] = stable + .05 * row["momentum"]
        scores["reversal_only"] = stable + .05 * row["reversal"]
        scores["catch_up_only"] = stable + .05 * row["catch_up"]
        scores["dynamic_beta"] = stable + row["beta"] * rank
        scores["state_market"] = market + .05 * rank
        scores["state_stock"] = stable + active
        scores["state_fixed_beta"] = market + .05 * row["adaptive"]
        scores["initial_A"] = market + active
        scores["learned_gate"] = learned + active
        scores["trend_expert"] = base[ids] + .25 * breadth[ids] + .05 * rank
        scores["reversal_expert"] = base[ids] - .25 * breadth[ids] + .05 * rank
        for factor in (.5, 1.5):
            scores[f"gate_{factor}"] = stable + factor * direction[ids] + active
        for name, reg in self.nonlinear.items():
            delta = reg.predict(design(day, name))
            scores[name] = scores["initial_A"] + .35 * ((1 - trend) * delta)[ids]
        # Follow-up after the first backtest: require support from three separate transitions.
        gap = confirmed_trend(rows, ids)
        for threshold in (0., .025, .05):
            confidence = np.clip((gap - threshold) / .025, 0., 1.)
            follow = .30 * confidence * continuation * breadth
            scores[f"confirmed_{threshold}"] = stable + follow[ids] + active
        scores["V6-A"] = scores.pop("confirmed_0.025")
        scores["confirmed_fixed"] = scores["V6-A"] - active + .05 * rank
        for key, (projection, reg) in self.graph.items():
            adjusted = network(day, key) - projection.predict(controls(day))
            delta = np.clip(reg.predict(adjusted), -.75, .75)
            change = .30 * ((1 - trend) * delta)[ids]
            scores["graph_" + key] = scores["V6-A"] + change
            scores["initial_graph_" + key] = scores["initial_A"] + change
        catch_up = row["beta"] * (row["network"] - row["adaptive"])
        scores["V6-B"] = scores["graph_excess"] + catch_up
        scores["initial_B"] = scores["initial_graph_excess"] + catch_up
        signals = self.distribution.predict(day)
        for key, signal in signals.items():
            scores[key] = signal[ids] + .05 * rank
        dist = (signals["sliced"] + signals["embedding"] + signals["sliced_knn32"]) / 3
        scores["initial_distribution"] = dist[ids] + .05 * rank
        scores["V7-A"] = scores.pop("width_retrieval")
        scores["distribution_only"] = dist[ids]
        scores["initial_blend_6_7"] = .8 * scores["initial_A"] + .2 * scores["initial_distribution"]
        scores["initial_blend_5_6"] = .5 * (scores["initial_A"] + old["guard_combined"])
        scores["blend_6_7"] = .8 * scores["V6-A"] + .2 * scores["V7-A"]
        scores["blend_5_6"] = .5 * (scores["V6-A"] + old["guard_combined"])
        return scores
