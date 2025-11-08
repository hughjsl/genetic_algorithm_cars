# src/boxcar/ai/nn.py
from __future__ import annotations
import numpy as np

def _sizes(layer_sizes):
    # number of weights (including bias) per layer
    sizes = []
    for i in range(len(layer_sizes)-1):
        n_in, n_out = layer_sizes[i], layer_sizes[i+1]
        sizes.append((n_in, n_out))
    return sizes

class MLP:
    def __init__(self, layer_sizes, weights: np.ndarray):
        self.layer_sizes = layer_sizes
        self.W, self.b = [], []
        idx = 0
        for n_in, n_out in _sizes(layer_sizes):
            w_cnt = n_in * n_out
            b_cnt = n_out
            W = weights[idx:idx+w_cnt].reshape(n_in, n_out); idx += w_cnt
            b = weights[idx:idx+b_cnt]; idx += b_cnt
            self.W.append(W); self.b.append(b)
        assert idx == weights.size

    @staticmethod
    def param_count(layer_sizes):
        total = 0
        for n_in, n_out in _sizes(layer_sizes):
            total += n_in*n_out + n_out
        return total

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i in range(len(self.W)-1):
            h = np.tanh(h @ self.W[i] + self.b[i])
        # last layer linear → tanh to squash [-1,1]
        y = np.tanh(h @ self.W[-1] + self.b[-1])
        return y
