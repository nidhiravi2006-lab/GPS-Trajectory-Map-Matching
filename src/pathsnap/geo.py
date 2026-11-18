"""Per-trip metric projection.

Each trip is projected with a local azimuthal-equidistant-like equirectangular
approximation centred on that trip's own GPS centroid:
    x = R * dlon * cos(lat0),  y = R * dlat
Trips span only a few km to tens of km, where this approximation's distance error
is far below GPS noise (<0.1% over ~20 km at this latitude). Because the centre
is chosen per trip, it does not assume one projection works for every trip.
`haversine_m` is provided to validate the approximation in the audit.
"""
from __future__ import annotations

import numpy as np

R_EARTH = 6_371_008.8


class LocalProjection:
    def __init__(self, lon0: float, lat0: float):
        self.lon0 = float(lon0)
        self.lat0 = float(lat0)
        self.kx = np.deg2rad(1.0) * R_EARTH * np.cos(np.deg2rad(lat0))
        self.ky = np.deg2rad(1.0) * R_EARTH

    @classmethod
    def for_track(cls, track: np.ndarray) -> "LocalProjection":
        return cls(np.median(track[:, 0]), np.median(track[:, 1]))

    def fwd(self, lonlat: np.ndarray) -> np.ndarray:
        lonlat = np.asarray(lonlat, float)
        return np.column_stack(((lonlat[:, 0] - self.lon0) * self.kx, (lonlat[:, 1] - self.lat0) * self.ky))

    def inv(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float)
        return np.column_stack((xy[:, 0] / self.kx + self.lon0, xy[:, 1] / self.ky + self.lat0))


def haversine_m(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))
