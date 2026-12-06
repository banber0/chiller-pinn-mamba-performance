import numpy as np


def derived(c, z, cp):
    qe = c[:,3] * cp * (c[:,0]-z[:,1])
    qc = c[:,4] * cp * (z[:,2]-c[:,1])
    valid = np.isfinite(z).all(1) & (z[:,0] > 0) & (qe > 0) & (qc > 0)
    cop = np.divide(qe, z[:,0], out=np.full(len(z), np.nan), where=valid)
    return {"Qe":qe, "Qc":qc, "COP":cop, "rE":qc-qe-z[:,0], "valid":valid}


def project_numpy(c, z, scale, epsilon, cp):
    scale = np.asarray(scale, dtype=float)
    if not np.isfinite(scale).all() or (scale <= 0).any() or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Positive finite output scales and nonnegative finite epsilon required")
    a = np.stack([-np.ones(len(c)), c[:,3]*cp, c[:,4]*cp], axis=1)
    residual = derived(c,z,cp)["rE"]
    excess = residual - np.clip(residual,-epsilon,epsilon)
    denom = np.sum((a*scale)**2,axis=1)
    correction = a * scale**2 * (excess/denom)[:,None]
    return z-correction
