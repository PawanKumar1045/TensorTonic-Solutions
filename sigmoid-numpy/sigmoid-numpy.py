import numpy as np

def sigmoid(x):
    """
    Sigmoid for a scalar, list, or n-d array of any shape.
    Returns a float for scalar input, otherwise an np.ndarray of the same shape.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)

    pos = x >= 0
    neg = ~pos

    # For x >= 0: 1 / (1 + e^-x)  (e^-x is small, no overflow)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))

    # For x < 0: e^x / (1 + e^x)  (e^x is small, no overflow)
    e = np.exp(x[neg])
    out[neg] = e / (1.0 + e)

    return out if out.ndim else float(out)