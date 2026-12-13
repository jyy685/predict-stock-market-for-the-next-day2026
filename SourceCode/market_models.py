"""Market-level predictors and conditional stock corrections for V5 and V6."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, ndtri, softmax
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from snapshot_features import (CORE, DIRECTION, LEGACY, NETWORK, NODE, OVERLAP,
                               PRESSURE, SEED, SHAPE, STATE, VOLUME)

BASE = ["base_" + c for c in CORE]
MICRO = DIRECTION + PRESSURE + VOLUME
FULL = MICRO + SHAPE + STATE
LAYER = NETWORK + OVERLAP
DRIVERS = ["network_gap", "network_pressure", "network_follow"]
VARIANTS = {
    "direction": DIRECTION,
    "pressure": PRESSURE,
    "volume": VOLUME,
    "micro": MICRO,
    "shape": SHAPE,
    "transitions": STATE,
    "full": FULL,
    "network": DRIVERS,
    "placebo": [x.replace("network", "random") for x in DRIVERS],
}
INPUTS = BASE + FULL
ROW_BLOCKS = {
    "own": NODE,
    "industry": NODE + NETWORK[:5],
    "shareholder": NODE + NETWORK[5:10],
    "analyst": NODE + NETWORK[10:15],
    "three": NODE + NETWORK,
    "multi": NODE + LAYER,
    "shuffled": NODE + ["null_" + x for x in LAYER],
}
FOLLOWUP = ("guard_only", "guard_breadth", "guard_stock", "guard_combined",
            "guard_state", "orthogonal", "gate_control")


def normal_scores(x, reference):
    result = []
    for col in reference:
        ordered = reference[col]
        pos = np.searchsorted(ordered, x[col].to_numpy(), side="right")
        result.append(ndtri(np.clip((pos - .5) / len(ordered), 1e-4, .9999)))
    return np.column_stack(result)


def solve(objective, size):
    opt = minimize(objective, np.zeros(size), method="L-BFGS-B", jac=True, options={"maxiter": 250})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(opt.message)
    return opt.x


def rank_loss(x, rate, n):
    """Each unordered day pair is weighted by the exact pooled-AUC cost of inversion."""
    i, j = np.triu_indices(len(x), 1)
    diff = rate[i] - rate[j]
    weight = n[i] * n[j] * np.abs(diff)
    weight /= weight.sum()
    delta = (x[i] - x[j]) * np.sign(diff)[:, None]

    def objective(w):
        margin = delta @ w
        cost = weight @ np.logaddexp(0, -margin) + .25 * (w @ w)
        grad = .5 * w - delta.T @ (weight * expit(-margin))
        return cost, grad

    return solve(objective, x.shape[1])


def ordinal_loss(x, rate):
    labels = (rate[:, None] > np.array([.2, .4, .6, .8])).astype(float)

    def objective(w):
        slope = w[:-4]
        logits = (x @ slope)[:, None] + w[-4:]
        loss = np.mean(np.logaddexp(0, logits) - labels * logits) + .12 * (slope @ slope)
        residual = (expit(logits) - labels) / labels.size
        grad = np.r_[x.T @ residual.sum(1) + .24 * slope, residual.sum(0)]
        return loss, grad

    weights = solve(objective, x.shape[1] + 4)
    assert np.all(np.diff(weights[-4:]) <= 1e-6)
    return weights


def robust_loss(x, target):
    groups = np.array_split(np.arange(len(x)), 4)

    def objective(w):
        error = x @ w - target
        mse = np.array([np.mean(error[g] ** 2) for g in groups])
        gradient = np.array([2 * x[g].T @ error[g] / len(g) for g in groups])
        return logsumexp(3 * mse) / 3 + .5 * (w @ w), softmax(3 * mse) @ gradient + w

    return solve(objective, x.shape[1])


def gate(df):
    # Four adjacent flag transitions are observable within each prediction snapshot.
    strength = np.clip(df.persistence.to_numpy() / .10, -3, 3)
    stress = np.abs(df.breadth.to_numpy() - .5) * 5 + np.abs(df.closing.to_numpy()) * 3 - 1
    return softmax(np.column_stack([strength, -strength, stress]), axis=1)


def scaled(x, stats):
    mu, sd = stats
    return np.clip((x - mu) / sd, -5, 5)


def within_day(s, group):
    count = np.bincount(group)
    avg = np.bincount(group, weights=s) / count
    diff = s - avg[group]
    sd = np.sqrt(np.bincount(group, weights=diff ** 2) / np.maximum(count - 1, 1))
    return diff / np.maximum(sd[group], 1e-10)


class Forecast:
    """Fitted using only the current training prefix. All transforms travel with the model."""
    def fit(self, day, rows):
        assert day.index.max() < 250 and rows.date_enc.max() == day.index.max()
        assert day.rate.notna().all() and rows.label.notna().all()
        self.cutoff = int(day.index.max())
        self.reference = {c: np.sort(day[c].to_numpy()) for c in BASE + ["liquidity_iqr", "breadth_decay"]}
        base = normal_scores(day, self.reference)[:, :3].mean(axis=1)
        y = day.rate.to_numpy()
        n = day.n.to_numpy(float)
        target = logit((y * n + .5) / (n + 1))
        self.columns = list(dict.fromkeys(INPUTS + DRIVERS + VARIANTS["placebo"]))
        self.center = day[self.columns].mean()
        self.scale = day[self.columns].std().replace(0., 1.)
        z = self.standardize(day)
        x = z[INPUTS].to_numpy()
        legacy = day[LEGACY].to_numpy(float)
        self.stats = legacy.mean(0), np.maximum(legacy.std(axis=0, ddof=1), 1e-10)
        self.ridge = Ridge(alpha=100).fit(scaled(legacy, self.stats), logit(y))
        residual = target - Ridge(alpha=10).fit(base[:, None], target).predict(base[:, None])
        self.adjust = {k: Ridge(alpha=100).fit(z[cols], residual) for k, cols in VARIANTS.items()}
        self.breadth_projection = Ridge(alpha=10.).fit(z[["breadth", "mean5"]],
                                                       self.adjust["full"].predict(z[FULL]))
        self.linear = Ridge(alpha=100).fit(x, target)
        self.elastic = ElasticNet(alpha=.20, l1_ratio=.15, max_iter=3000).fit(x, target)
        self.tree = GradientBoostingRegressor(n_estimators=40, max_depth=1, min_samples_leaf=15,
                                              learning_rate=.035, random_state=SEED).fit(x, target)
        self.pair = rank_loss(x, y, n)
        self.ordinal = ordinal_loss(x, y)
        self.robust = robust_loss(x, target - target.mean())
        self.experts = [Ridge(alpha=60).fit(x, target, sample_weight=w) for w in gate(day).T]
        self.state = [Ridge(alpha=100).fit(x, logit(day[c].clip(.001, .999))) for c in ("stay", "bounce")]
        self.train_base_sd = np.std(base)
        self.units = {}
        for name, score in self.unanchored(day, x).items():
            self.units[name] = score.mean(), max(score.std(), .00001)
        # Remove the daily market component from the stock target before fitting.
        residual = rows.label.to_numpy() - rows.date_enc.map(day.rate).to_numpy()
        self.row_models = {}
        for key, cols in ROW_BLOCKS.items():
            design = rows[cols].to_numpy(dtype=float)
            scaler = StandardScaler().fit(design)
            model = Ridge(alpha=.02 * len(rows)).fit(scaler.transform(design), residual)
            self.row_models[key] = (scaler, model)
        return self

    def standardize(self, day):
        return ((day[self.columns] - self.center) / self.scale).clip(-4, 4)

    def unanchored(self, day, x):
        thresholds = (x @ self.ordinal[:-4])[:, None] + self.ordinal[-4:]
        exceed = expit(thresholds)
        assert (np.diff(exceed, axis=1) <= 1e-6).all()
        stay, bounce = [expit(model.predict(x)) for model in self.state]
        breadth = day.breadth.to_numpy()
        return {
            "regression": self.linear.predict(x),
            "elastic": self.elastic.predict(x),
            "tree": self.tree.predict(x),
            "rank": x @ self.pair,
            "ordinal": .1 + .2 * exceed.sum(axis=1),
            "robust": x @ self.robust,
            "experts": (gate(day) * np.column_stack([m.predict(x) for m in self.experts])).sum(1),
            "transition": logit(breadth * stay + (1 - breadth) * bounce),
        }

    def predict(self, day, rows, rank, neural=None):
        ids = day.index.get_indexer(rows.date_enc)
        assert ids.min() == 0 and np.all(np.diff(ids) >= 0) and ids.max() == len(day) - 1
        z = self.standardize(day)
        x = z[INPUTS].to_numpy()
        factors = normal_scores(day, self.reference)
        base = factors[:, :3].mean(axis=1)
        levels = {"base": base, "no_liq": factors[:, :2].mean(axis=1),
                  "liq_iqr": factors[:, [0, 1, 3]].mean(axis=1)}
        levels["ridge100"] = self.ridge.predict(scaled(day[LEGACY].to_numpy(float), self.stats))
        for name, cols in VARIANTS.items():
            levels[name] = base + self.adjust[name].predict(z[cols])
        for name, value in self.unanchored(day, x).items():
            mu, sd = self.units[name]
            levels[name] = (value - mu) / sd * self.train_base_sd
        joint = (levels["rank"] + levels["ordinal"] + levels["regression"]) / 3
        levels["joint"] = joint
        levels["mix_rank"] = .75 * base + .25 * levels["rank"]
        levels["mix_ordinal"] = .75 * base + .25 * levels["ordinal"]
        levels["mix_joint"] = .75 * base + .25 * joint
        levels["mix_robust"] = .75 * base + .25 * levels["robust"]
        levels["mix_experts"] = .75 * base + .25 * levels["experts"]
        levels["v5_blend"] = .5 * levels["micro"] + .5 * levels["mix_joint"]
        levels["v6_blend"] = .75 * base + .25 * levels["transition"]
        if neural is not None:
            levels["v6_set"] = neural["set"].astype(float)
        scores = {name: level[ids] + .05 * rank for name, level in levels.items()}
        scores["old_beta"] = base[ids] + .25 * rank
        scores["day_only"] = base[ids]
        stock = {}
        for key, (scaler, model) in self.row_models.items():
            values = model.predict(scaler.transform(rows[ROW_BLOCKS[key]].to_numpy(dtype=float)))
            stock[key] = within_day(values, ids)
            scores["row_" + key] = base[ids] + .05 * stock[key]
        for key in ["multi", "shuffled"]:
            correction = stock[key] - stock["own"]
            scores["correct_" + key] = base[ids] + .05 * within_day(rank + .25 * correction, ids)
        stay, bounce = [expit(model.predict(x)) for model in self.state]
        direction = rows["sign"].to_numpy()
        market = day.breadth.to_numpy() * stay + (1 - day.breadth.to_numpy()) * bounce
        conditional = np.where(direction > 0, stay[ids], np.where(direction < 0, bounce[ids], market[ids]))
        scores["v6_conditional"] = logit(conditional) + .05 * rank
        scores["v6_conditional_blend"] = .75 * scores["base"] + .25 * scores["v6_conditional"]
        scores["v5_integrated"] = levels["v5_blend"][ids] + .05 * within_day(
            rank + .25 * (stock["multi"] - stock["own"]), ids)
        # Follow-up after the first validation pass. Use the four transitions inside
        # the snapshot, never a rolling window over the sparse panel calendar.
        trend = np.tanh(np.maximum(day.persistence.to_numpy(), 0.) / .05)
        rally = .25 * trend * factors[:, 4]
        residual = levels["full"] - base
        levels_protected = base + (1 - trend) * residual
        signs = within_day(rows["sign"].to_numpy(float), ids)
        guarded_rank = within_day(rank + .5 * trend[ids] * signs, ids)
        scores["guard_only"] = levels_protected[ids] + .05 * rank
        scores["gate_control"] = (base + rally)[ids] + .05 * rank
        scores["guard_breadth"] = (levels_protected + rally)[ids] + .05 * rank
        scores["guard_stock"] = levels_protected[ids] + .05 * guarded_rank
        scores["guard_combined"] = (levels_protected + rally)[ids] + .05 * guarded_rank
        state = base + (1 - trend) * (levels["v6_blend"] - base) + rally
        scores["guard_state"] = state[ids] + .05 * guarded_rank
        projected = self.breadth_projection.predict(z[["breadth", "mean5"]])
        scores["orthogonal"] = (base + residual - projected)[ids] + .05 * rank
        if neural is not None:
            for name in ("warm", "cold"):
                nn_score = within_day(neural[name].astype(float), ids)
                scores["v6_" + name] = base[ids] + .05 * within_day(.75 * rank + .25 * nn_score, ids)
        return scores
