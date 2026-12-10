import numpy as np
## Early Binding
multipliers = [lambda x, i=i: x+10*i for i in range(4)]
print([func(0) for func in multipliers])

## lambda + filter и map
scores = [0.45, 0.82, 0.91, 0.33, 0.76]

# help(filter)

def filter_and_convert_scores(scores: list[float]) -> list[float]:
    high_scores = list(filter(lambda sc: sc > 0.7, scores))
    res = map(lambda x: round(x*100, 1), high_scores)
    return list(res)

print(filter_and_convert_scores(scores))

## numpy

np.random.seed(42)
X = np.random.randn(5, 4)

X_norm = (X - X.mean(axis=0)) / X.std(axis=0)
print(X.mean(), X.std(), '\n\n', X_norm.mean(), X_norm.std())

W = np.random.randn(4, 3)
b = np.zeros(3)
Z = X_norm @ W + b      # выход линейного слоя

A = Z.copy()
A[A < 0] = 0
print(A)

max_idx = np.argmax(A, axis=1)
print(max_idx)