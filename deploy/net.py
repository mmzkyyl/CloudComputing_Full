"""只用 NumPy 做推理。张量维度按 N, H, W, C 排列。"""
import numpy as np


def windows(x):
    # 每个位置展开为 3×3×C，卷积采用步幅 1，无填充
    patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
    return patches.transpose(0, 1, 2, 4, 5, 3).reshape(-1, 9*x.shape[-1])


def forward(x, weights, training=False):
    w1, b1, w2, b2, w3, b3, w4, b4 = weights
    a = windows(x.reshape(-1, 8, 8, 1))
    h1 = np.maximum(a @ w1 + b1, 0).reshape(-1, 6, 6, 8)
    b = windows(h1)
    h2 = np.maximum(b @ w2 + b2, 0).reshape(-1, 256)
    h3 = np.maximum(h2 @ w3 + b3, 0)
    logits = h3 @ w4 + b4
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob = exp / exp.sum(axis=1, keepdims=True)
    if training:
        return prob, (a, h1, b, h2, h3)
    return prob


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        return [data[f'arr_{i}'] for i in range(8)]
