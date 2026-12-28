import numpy as np

EPS = 1e-12
_I2 = np.eye(2)


def mahalanobis(points, center, cov):
    d = np.asarray(points, float) - np.asarray(center, float)
    S = np.asarray(cov, float)
    inv = np.linalg.inv(S)
    q = (np.einsum("ni,ij,nj->n", d, inv, d) if S.ndim == 2
         else np.einsum("ni,nij,nj->n", d, inv, d))
    return np.sqrt(np.maximum(q, 0.0))


def normalize_det(S):
    S = np.asarray(S, float)
    if S.ndim == 2:
        d = float(np.linalg.det(S))
        return S / np.sqrt(d) if d > EPS else _I2.copy()
    d = np.linalg.det(S)
    out = np.tile(_I2, (len(S), 1, 1))
    ok = d > EPS
    out[ok] = S[ok] / np.sqrt(d[ok])[:, None, None]
    return out


def to_original(S_net, sx, sy):
    T = np.diag([float(sx), float(sy)])
    return normalize_det(T @ np.asarray(S_net, float) @ T)


def assemble(shape, scale, jitter=1e-6):
    s = np.asarray(scale, float).reshape(-1, 1, 1)
    return (s ** 2) * np.asarray(shape, float) + jitter * _I2[None]


def rotation(u):
    u = np.asarray(u, float)
    n = float(np.linalg.norm(u))
    if n < 1e-9:
        return _I2.copy()
    c, s = u[0] / n, u[1] / n
    return np.array([[c, -s], [s, c]])


def aniso_shape(u, rho):
    R = rotation(u)
    return R @ np.diag([rho, 1.0 / rho]) @ R.T


def regularize_eigh(A, eig_floor, cond_max):
    ev, V = np.linalg.eigh(np.asarray(A, float))
    if ev.max() <= EPS:
        return None, np.nan
    ev = np.maximum(ev, eig_floor * float(ev.max()))
    cond = float(ev.max() / max(ev.min(), EPS))
    if cond > cond_max:
        ev = np.maximum(ev, ev.max() / cond_max)
        cond = float(cond_max)
    return (V * (1.0 / ev)) @ V.T, cond


def ellipse(cov, radius):
    S = np.asarray(cov, float)
    single = S.ndim == 2
    Sb = S[None] if single else S
    r = np.atleast_1d(np.asarray(radius, float))
    r = np.repeat(r, len(Sb)) if len(r) == 1 else r
    ev, V = np.linalg.eigh(Sb)
    ax = np.maximum(r, 0.0)[:, None] * np.sqrt(np.maximum(ev, EPS))
    area = np.pi * np.maximum(r, 0.0) ** 2 * np.sqrt(np.maximum(np.linalg.det(Sb), EPS))
    out = dict(a_major=ax.max(1), a_minor=ax.min(1),
               angle_deg=np.degrees(np.arctan2(V[:, 1, 1], V[:, 0, 1])),
               area=area, r_equiv=np.sqrt(area / np.pi))
    return {k: (float(v[0]) if single else v) for k, v in out.items()}


class Regions:
    __slots__ = ("center", "cov", "radius", "info")

    def __init__(self, center, cov, radius, info=None):
        self.center = np.asarray(center, float)
        self.cov = np.asarray(cov, float)
        n = len(self.center)
        if self.cov.ndim == 2:
            self.cov = np.tile(self.cov, (n, 1, 1))
        r = np.atleast_1d(np.asarray(radius, float))
        self.radius = np.repeat(r, n) if len(r) == 1 else r
        self.info = info or {}
        if not (len(self.cov) == len(self.radius) == n):
            raise ValueError("несогласованные длины center / cov / radius")

    def __len__(self): return len(self.center)
    def scores(self, gt): return mahalanobis(gt, self.center, self.cov)
    def covers(self, gt): return self.scores(np.asarray(gt, float)) <= self.radius
    def base_areas(self): return np.pi * np.sqrt(np.maximum(np.linalg.det(self.cov), EPS))
    def areas(self):
        return np.pi * np.maximum(self.radius, 0.0) ** 2 * np.sqrt(
            np.maximum(np.linalg.det(self.cov), EPS))
    def params(self): return ellipse(self.cov, self.radius)