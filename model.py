import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

class SmartwatchImputer:
    def __init__(self):
        self.imputer = IterativeImputer(max_iter=15, random_state=42)
        self.scaler = StandardScaler()

    def _preprocess(self, data):
        data = [[np.nan if v is None else v for v in row] for row in data]
        X = np.array(data, dtype=float)

        X[:, 0] = np.clip(X[:, 0], 30, 220)
        X[:, 1] = np.clip(X[:, 1], 70, 100)
        X[:, 2] = np.clip(X[:, 2], 0, 10000)
        X[:, 3] = np.clip(X[:, 3], 0, 24)
        X[:, 4] = np.clip(X[:, 4], 0, 100)

        return X

    def impute(self, data):
        X = self._preprocess(data)

        X_scaled = self.scaler.fit_transform(X)
        X_filled = self.imputer.fit_transform(X_scaled)
        X_final = self.scaler.inverse_transform(X_filled)

        return X_final.tolist()
