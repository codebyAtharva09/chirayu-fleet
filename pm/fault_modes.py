import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Fan and core shaft speeds are held by the engine controller and drift differently from
# engine to engine even with a single fault (they split FD001/FD002 into fake "modes").
SPEED_SENSORS = {"s8", "s9", "s13", "s14"}


def _unit_rows(D):
    return D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)


class FaultModeFingerprint:
    """Clusters the direction of failed engines' end-of-life deviation vectors. Two
    well-separated directions mean two fault modes; a single-fault reference fleet
    (FD001, HPC degradation) tells which cluster is which."""

    def __init__(self, min_silhouette=0.6):
        self.min_silhouette = min_silhouette

    def fit(self, D_end, sensors, reference=None, reference_name="HPC", other_name="Fan", exclude=SPEED_SENSORS):
        """C-MAPSS defaults; another fleet passes its own mode names and exclude=() ."""
        self.sensors = [s for s in sensors if s not in exclude]
        self.cols = [i for i, s in enumerate(sensors) if s not in exclude]
        S = _unit_rows(D_end[:, self.cols])
        km = KMeans(2, n_init=10, random_state=0).fit(S)
        self.silhouette_ = float(silhouette_score(S, km.labels_))
        self.n_modes_ = 2 if self.silhouette_ >= self.min_silhouette else 1
        if self.n_modes_ == 1:
            self.centroids_ = _unit_rows(S.mean(0, keepdims=True))
            self.names_ = np.array([reference_name])
            return self
        self.centroids_ = _unit_rows(km.cluster_centers_)
        ref = np.array([reference.get(s, 0.0) for s in self.sensors]) if reference else self.centroids_[0]
        first_is_ref = self.centroids_[0] @ ref >= self.centroids_[1] @ ref
        self.names_ = np.array([reference_name, other_name] if first_is_ref else [other_name, reference_name])
        return self

    def predict(self, D):
        return self.names_[(_unit_rows(D[:, self.cols]) @ self.centroids_.T).argmax(1)]


def reference_direction(D_end, sensors):
    """Mean end-of-life deviation direction of a single-fault fleet, keyed by sensor."""
    keep = [i for i, s in enumerate(sensors) if s not in SPEED_SENSORS]
    v = _unit_rows(D_end[:, keep]).mean(0)
    return {sensors[i]: float(x) for i, x in zip(keep, v)}
