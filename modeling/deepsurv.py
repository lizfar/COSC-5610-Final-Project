"""A small two-layer network trained with the Cox survival loss."""

import numpy as np

from config import (
    DEEPSURV_DROPOUT,
    DEEPSURV_EPOCHS,
    DEEPSURV_HIDDEN_1,
    DEEPSURV_HIDDEN_2,
    DEEPSURV_LEARNING_RATE,
    DEEPSURV_PATIENCE,
    DEEPSURV_WEIGHT_DECAY,
    SEED,
)
from modeling.metrics import concordance


def cox_loss_and_gradient(risk, time, event):
    """Negative Cox log partial likelihood and its gradient with respect to risk."""
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    order = np.argsort(-time, kind="mergesort")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    risk_sorted = risk[order]
    time_sorted = time[order]
    event_sorted = event[order]
    gradient_sorted = np.zeros_like(risk_sorted)
    loss = 0.0
    max_risk = np.max(risk_sorted) if risk_sorted.size else 0.0
    shifted = risk_sorted - max_risk
    exp_risk = np.exp(np.clip(shifted, -50, 50))
    risk_set_sum = 0.0
    index = 0
    row_count = risk_sorted.size
    while index < row_count:
        end = index + 1
        while end < row_count and time_sorted[end] == time_sorted[index]:
            end += 1
        risk_set_sum += exp_risk[index:end].sum()
        death_count = int(event_sorted[index:end].sum())
        if death_count and risk_set_sum > 0:
            loss -= float(risk_sorted[index:end][event_sorted[index:end]].sum())
            loss += death_count * (np.log(risk_set_sum) + max_risk)
            share = exp_risk[:end] / risk_set_sum
            gradient_sorted[:end] += death_count * share
            gradient_sorted[index:end][event_sorted[index:end]] -= 1.0
        index = end
    deaths = max(int(event.sum()), 1)
    return loss / deaths, gradient_sorted[inverse] / deaths


class DeepSurv:
    """Two hidden layers, ReLU, dropout, and early stopping on a validation concordance."""

    def __init__(self, random_state=SEED):
        self.random_state = random_state
        self.weights_ = None

    def fit(self, features, time, event, val_features=None, val_time=None, val_event=None):
        try:
            features = np.asarray(features, dtype=float)
            time = np.asarray(time, dtype=float)
            event = np.asarray(event).astype(bool)
            rng = np.random.default_rng(self.random_state)
            input_count = features.shape[1]
            weights = {
                "W1": rng.normal(0, 0.05, size=(input_count, DEEPSURV_HIDDEN_1)),
                "b1": np.zeros(DEEPSURV_HIDDEN_1),
                "W2": rng.normal(0, 0.05, size=(DEEPSURV_HIDDEN_1, DEEPSURV_HIDDEN_2)),
                "b2": np.zeros(DEEPSURV_HIDDEN_2),
                "W3": rng.normal(0, 0.05, size=(DEEPSURV_HIDDEN_2, 1)),
                "b3": np.zeros(1),
            }
            moments = {name: np.zeros_like(value) for name, value in weights.items()}
            velocities = {name: np.zeros_like(value) for name, value in weights.items()}
            best_score = -np.inf
            best_weights = {name: value.copy() for name, value in weights.items()}
            stale_epochs = 0
            step = 0
            for _ in range(DEEPSURV_EPOCHS):
                step += 1
                risk, cache = self._forward(features, weights, rng, training=True)
                _, gradient = cox_loss_and_gradient(risk, time, event)
                self._adam(weights, moments, velocities, self._backward(cache, gradient, weights), step)
                score = self._validation_score(weights, features, time, event, val_features, val_time, val_event)
                if score > best_score + 1e-4:
                    best_score = score
                    best_weights = {name: value.copy() for name, value in weights.items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if stale_epochs >= DEEPSURV_PATIENCE:
                    break
            self.weights_ = best_weights
            return self
        except Exception as exc:
            raise RuntimeError(f"DeepSurv training failed: {exc}") from exc

    def predict(self, features):
        if self.weights_ is None:
            raise RuntimeError("DeepSurv has not been trained.")
        risk, _ = self._forward(np.asarray(features, dtype=float), self.weights_, None, training=False)
        return risk

    def _validation_score(self, weights, features, time, event, val_features, val_time, val_event):
        if val_features is None:
            risk, _ = self._forward(features, weights, None, training=False)
            return concordance(time, event, risk)
        risk, _ = self._forward(val_features, weights, None, training=False)
        return concordance(val_time, val_event, risk)

    def _forward(self, features, weights, rng, training):
        first = features @ weights["W1"] + weights["b1"]
        hidden_1 = np.maximum(first, 0.0)
        mask_1 = None
        if training and DEEPSURV_DROPOUT > 0:
            mask_1 = rng.random(hidden_1.shape) >= DEEPSURV_DROPOUT
            hidden_1 = hidden_1 * mask_1 / (1.0 - DEEPSURV_DROPOUT)
        second = hidden_1 @ weights["W2"] + weights["b2"]
        hidden_2 = np.maximum(second, 0.0)
        mask_2 = None
        if training and DEEPSURV_DROPOUT > 0:
            mask_2 = rng.random(hidden_2.shape) >= DEEPSURV_DROPOUT
            hidden_2 = hidden_2 * mask_2 / (1.0 - DEEPSURV_DROPOUT)
        risk = (hidden_2 @ weights["W3"] + weights["b3"]).ravel()
        cache = (features, first, hidden_1, mask_1, second, hidden_2, mask_2)
        return risk, cache

    def _backward(self, cache, risk_gradient, weights):
        features, first, hidden_1, mask_1, second, hidden_2, mask_2 = cache
        grad_hidden_2 = risk_gradient[:, None] * weights["W3"].T
        if mask_2 is not None:
            grad_hidden_2 = grad_hidden_2 * mask_2 / (1.0 - DEEPSURV_DROPOUT)
        grad_second = grad_hidden_2 * (second > 0)
        grad_hidden_1 = grad_second @ weights["W2"].T
        if mask_1 is not None:
            grad_hidden_1 = grad_hidden_1 * mask_1 / (1.0 - DEEPSURV_DROPOUT)
        grad_first = grad_hidden_1 * (first > 0)
        gradients = {
            "W3": hidden_2.T @ risk_gradient[:, None] + DEEPSURV_WEIGHT_DECAY * weights["W3"],
            "b3": risk_gradient.sum(axis=0, keepdims=True).reshape(weights["b3"].shape),
            "W2": hidden_1.T @ grad_second + DEEPSURV_WEIGHT_DECAY * weights["W2"],
            "b2": grad_second.sum(axis=0),
            "W1": features.T @ grad_first + DEEPSURV_WEIGHT_DECAY * weights["W1"],
            "b1": grad_first.sum(axis=0),
        }
        return gradients

    def _adam(self, weights, moments, velocities, gradients, step):
        beta_1 = 0.9
        beta_2 = 0.999
        for name in weights:
            moments[name] = beta_1 * moments[name] + (1 - beta_1) * gradients[name]
            velocities[name] = beta_2 * velocities[name] + (1 - beta_2) * (gradients[name] ** 2)
            moment_hat = moments[name] / (1 - beta_1 ** step)
            velocity_hat = velocities[name] / (1 - beta_2 ** step)
            weights[name] -= DEEPSURV_LEARNING_RATE * moment_hat / (np.sqrt(velocity_hat) + 1e-8)
