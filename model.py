import numpy as np
import pandas as pd
FEATURES = ["amount", "hour", "transactions_last_hour", "distance_km", "online"]

def synthetic_transactions(seed=42, count=4500):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        "amount": rng.lognormal(3.7, 1.0, count).round(2),
        "hour": rng.integers(0, 24, count),
        "transactions_last_hour": rng.poisson(1.4, count),
        "distance_km": rng.exponential(16, count).round(2),
        "online": rng.binomial(1, 0.45, count),
    })
    log_odds = (
        -4.8 + 0.75 * np.log1p(data.amount / 60)
        + 0.28 * data.transactions_last_hour + 0.8 * (data.hour < 5)
        + 0.03 * data.distance_km + 0.6 * data.online
        + 0.65 * ((data.amount > 160) & (data.online == 1))
    )
    data["fraud"] = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return data

def validate(frame):
    if len(frame) < 1 or len(frame) > 10000:
        raise ValueError("Provide between 1 and 10,000 rows.")
    missing = [name for name in FEATURES if name not in frame]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    safe = frame[FEATURES].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    if not np.isfinite(safe.to_numpy()).all() or (safe < 0).any().any():
        raise ValueError("All feature values must be finite, nonnegative numbers.")
    if not safe.hour.isin(range(24)).all() or not safe.online.isin([0, 1]).all():
        raise ValueError("Hours must be integers from 0 to 23. Online must be 0 or 1.")
    if (safe.transactions_last_hour % 1 != 0).any():
        raise ValueError("Recent transaction counts must be whole numbers.")
    return safe

def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))

class Classifier:
    def __init__(self, features, target, neural=False):
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0).clip(min=1e-8)
        x = (features - self.mean) / self.scale
        rng = np.random.default_rng(42)
        self.neural = neural
        if neural:
            self.hidden_weights = rng.normal(0, 0.35, (x.shape[1], 12))
            self.hidden_bias = np.zeros(12)
        self.weights = np.zeros(12 if neural else x.shape[1])
        self.bias = 0.0
        for _ in range(550):
            hidden = self.transform(x)
            error = (sigmoid(hidden @ self.weights + self.bias) - target) / len(target)
            if neural:
                gradient = (error[:, None] * self.weights) * (1 - hidden ** 2)
                self.hidden_weights -= 0.2 * (x.T @ gradient)
                self.hidden_bias -= 0.2 * gradient.sum(axis=0)
            self.weights -= 0.2 * (hidden.T @ error + 0.002 * self.weights)
            self.bias -= 0.2 * error.sum()

    def transform(self, features):
        if self.neural:
            return np.tanh(features @ self.hidden_weights + self.hidden_bias)
        return features

    def predict_proba(self, features):
        scaled = (features.to_numpy() - self.mean) / self.scale
        probability = sigmoid(self.transform(scaled) @ self.weights + self.bias)
        return np.column_stack([1 - probability, probability])

class Clusters:
    def __init__(self, features, count=4):
        x = features.to_numpy()
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0).clip(min=1e-8)
        x = (x - self.mean) / self.scale
        rng = np.random.default_rng(42)
        best_loss = np.inf
        for _ in range(5):
            centers = x[rng.choice(len(x), count, replace=False)].copy()
            for _ in range(70):
                labels = self.distance(x, centers).argmin(axis=1)
                updated = np.array([
                    x[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                    for i in range(count)
                ])
                if np.allclose(centers, updated):
                    break
                centers = updated
            loss = self.distance(x, centers).min(axis=1).sum()
            if loss < best_loss:
                self.centers, best_loss = centers, loss

    @staticmethod
    def distance(features, centers):
        return ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)

    def predict(self, features):
        x = (features.to_numpy() - self.mean) / self.scale
        return self.distance(x, self.centers).argmin(axis=1)

def train():
    data = synthetic_transactions()
    rng = np.random.default_rng(42)
    partitions = [rng.permutation(data.index[data.fraud == label]) for label in (0, 1)]
    test_ids = np.concatenate([indexes[:len(indexes) // 4] for indexes in partitions])
    fit_data = data.drop(index=test_ids)
    features, target = fit_data[FEATURES].to_numpy(), fit_data.fraud.to_numpy()
    models = {
        "Logistic regression": Classifier(features, target),
        "Neural network": Classifier(features, target, neural=True),
    }
    return models, Clusters(fit_data[FEATURES]), data.loc[test_ids, FEATURES], data.loc[test_ids, "fraud"]

def compare(models, test_x, test_y, threshold):
    rows, matrices = [], {}
    actual = test_y.to_numpy().astype(bool)
    for name, model in models.items():
        prediction = model.predict_proba(test_x)[:, 1] >= threshold
        tp = int((actual & prediction).sum())
        fp = int((~actual & prediction).sum())
        fn = int((actual & ~prediction).sum())
        tn = int((~actual & ~prediction).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        rows.append({"Model": name, "Precision": precision, "Recall": recall, "F1": f1})
        matrices[name] = pd.DataFrame(
            [[tn, fp], [fn, tp]], index=["Actual legitimate", "Actual fraud"],
            columns=["Predicted legitimate", "Predicted fraud"]
        )
    return pd.DataFrame(rows), matrices

def score(frame, models, threshold):
    features = validate(frame)
    result = features.copy()
    for name, model in models.items():
        probability = model.predict_proba(features)[:, 1]
        result[f"{name} probability"] = probability.round(4)
        result[f"{name} flagged"] = probability >= threshold
    return result
