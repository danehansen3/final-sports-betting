"""Logistic models with a market offset and/or a market-decorrelation penalty.

anchored: logit(p) = logit(p_market) + Xw + b   -> the model only learns corrections to the market.
decorr:   minimize logloss + l2*|w|^2 + gamma * corr(p, p_market)^2   (Hubáček & Šír, arXiv 2010.12508):
          a model that is less accurate than the market but decorrelated from it can still find edges.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

EPS = 1e-6


class MarketLogit:
    def __init__(self, anchored: bool, gamma: float = 0.0, l2: float = 1.0):
        self.anchored, self.gamma, self.l2 = anchored, gamma, l2
        self.imputer, self.scaler = SimpleImputer(strategy="median"), StandardScaler()

    def _z(self, Xs: np.ndarray, market: np.ndarray, theta: np.ndarray) -> np.ndarray:
        z = Xs @ theta[:-1] + theta[-1]
        return z + logit(np.clip(market, EPS, 1 - EPS)) if self.anchored else z

    def fit(self, X: np.ndarray, y: np.ndarray, market: np.ndarray) -> "MarketLogit":
        Xs = self.scaler.fit_transform(self.imputer.fit_transform(X))
        n, k = Xs.shape
        mc = market - market.mean()
        msd = mc.std() + EPS

        def loss(theta):
            p = np.clip(expit(self._z(Xs, market, theta)), EPS, 1 - EPS)
            ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            r = (p - y) / n  # d(logloss)/dz
            grad = np.append(Xs.T @ r, r.sum())
            obj = ll + self.l2 * theta[:-1] @ theta[:-1] / n
            grad[:-1] += 2 * self.l2 * theta[:-1] / n
            if self.gamma:
                pc = p - p.mean()
                psd = pc.std() + EPS
                corr = (pc @ mc) / (n * psd * msd)
                # d corr / d p_i, then chain through p_i = sigmoid(z_i)
                dcorr_dp = (mc / (n * psd * msd)) - corr * pc / (n * psd ** 2)
                dz = 2 * self.gamma * corr * dcorr_dp * p * (1 - p)
                obj += self.gamma * corr ** 2
                grad += np.append(Xs.T @ dz, dz.sum())
            return obj, grad

        res = minimize(loss, np.zeros(k + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.theta = res.x
        return self

    def predict(self, X: np.ndarray, market: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(self.imputer.transform(X))
        return expit(self._z(Xs, market, self.theta))
