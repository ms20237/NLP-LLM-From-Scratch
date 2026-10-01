"""Step 3: a classifier, written with NumPy only.

Model:    p(y=1|x) = sigmoid(w . x + b)
Loss:     binary cross-entropy + (l2/2) * ||w||^2
Gradient: dL/dw = X^T (p - y) / n + l2 * w        dL/db = mean(p - y)
"""
import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegression:
    def __init__(self, lr=0.5, n_iters=1000, l2=0.01, verbose=False):
        self.lr, self.n_iters, self.l2, self.verbose = lr, n_iters, l2, verbose

    def fit(self, X, y):
        n, d = X.shape
        self.w_, self.b_ = np.zeros(d), 0.0
        self.loss_history_ = []
        eps = 1e-12

        for it in range(self.n_iters):
            p = sigmoid(X @ self.w_ + self.b_)

            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            loss += 0.5 * self.l2 * np.sum(self.w_ ** 2)
            self.loss_history_.append(loss)

            grad_w = X.T @ (p - y) / n + self.l2 * self.w_
            grad_b = np.mean(p - y)
            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b

            if self.verbose and (it % 200 == 0 or it == self.n_iters - 1):
                print(f"  iter {it:4d}  loss {loss:.4f}")
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w_ + self.b_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
