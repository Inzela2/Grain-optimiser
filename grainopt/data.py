"""Network data for the case study.

Site and port locations are real towns in NSW and Victoria. Stocks, export
orders, capacities and costs are synthetic but sized to look like a busy
post-harvest week. Everything is generated from a fixed seed, so results
are reproducible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GRADES = ["wheat", "barley"]

# Inland receival sites (silos): name, latitude, longitude
SITES = [
    ("Moree", -29.47, 149.84),
    ("Narrabri", -30.33, 149.78),
    ("Gunnedah", -30.98, 150.25),
    ("Coonamble", -30.95, 148.39),
    ("Dubbo", -32.25, 148.60),
    ("Parkes", -33.14, 148.17),
    ("Forbes", -33.38, 148.01),
    ("West Wyalong", -33.92, 147.20),
    ("Temora", -34.45, 147.53),
    ("Junee", -34.87, 147.58),
    ("Echuca", -36.13, 144.75),
    ("Swan Hill", -35.34, 143.55),
    ("Ouyen", -35.07, 142.32),
    ("Horsham", -36.71, 142.20),
]

# Export port terminals: name, latitude, longitude,
# weekly receival capacity (t), minimum tonnage to fill vessels already booked (t)
PORTS = [
    ("Newcastle", -32.92, 151.78, 65_000, 35_000),
    ("Port Kembla", -34.47, 150.90, 50_000, 30_000),
    ("Geelong", -38.15, 144.36, 45_000, 25_000),
    ("Portland", -38.34, 141.60, 35_000, 20_000),
]

ROAD_FACTOR = 1.3          # road km per straight-line km
TRUCK_PAYLOAD_T = 40.0     # B-double payload
COST_PER_KM = 3.10         # $ per truck km (fuel, driver, wear)
LOADING_COST = 120.0       # $ per truck trip (load + unload)
LANE_FIXED_COST = 1_500.0  # $ per site-port lane used this week (scheduling, bookings)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def road_km(lat1, lon1, lat2, lon2) -> float:
    return ROAD_FACTOR * haversine_km(lat1, lon1, lat2, lon2)


@dataclass
class Network:
    sites: pd.DataFrame            # index: site; cols lat, lon, wheat, barley
    ports: pd.DataFrame            # index: port; cols lat, lon, capacity, min_load
    orders: dict                   # grade -> tonnes sold for export this week (any port)
    dist: pd.DataFrame             # road km, sites x ports
    cost_per_km: float = COST_PER_KM
    loading_cost: float = LOADING_COST
    lane_fixed_cost: float = LANE_FIXED_COST
    payload: float = TRUCK_PAYLOAD_T
    grades: list = field(default_factory=lambda: list(GRADES))

    def trip_cost(self, site: str, port: str) -> float:
        """Cost of one loaded trip plus the empty return leg."""
        return 2 * self.dist.loc[site, port] * self.cost_per_km + self.loading_cost


def build_network(seed: int = 7, order_share: float = 0.80) -> Network:
    rng = np.random.default_rng(seed)
    sites = pd.DataFrame(SITES, columns=["site", "lat", "lon"]).set_index("site")
    # Wheat-heavy in the north, more barley in Victoria
    north = sites["lat"] > -33.5
    sites["wheat"] = np.where(north, rng.uniform(9_000, 18_000, len(sites)), rng.uniform(5_000, 12_000, len(sites)))
    sites["barley"] = np.where(north, rng.uniform(2_000, 6_000, len(sites)), rng.uniform(6_000, 13_000, len(sites)))
    sites[GRADES] = sites[GRADES].round(-2)

    ports = pd.DataFrame(PORTS, columns=["port", "lat", "lon", "capacity", "min_load"]).set_index("port")
    # Export orders: a share of total stock per grade, deliverable through any port
    orders = {g: float(round(order_share * sites[g].sum(), -2)) for g in GRADES}

    dist = pd.DataFrame(
        {p: [road_km(s.lat, s.lon, q.lat, q.lon) for s in sites.itertuples()] for p, q in ports.iterrows()},
        index=sites.index,
    ).round(1)
    return Network(sites=sites, ports=ports, orders=orders, dist=dist)


# ---------- Farm pickup routing instance ----------

ROUTING_DEPOT = ("Moree silo", -29.47, 149.84)


def build_farms(n: int = 14, seed: int = 11, radius_km: float = 70.0) -> pd.DataFrame:
    """Farms around the Moree silo, each with a load (t) waiting for pickup."""
    rng = np.random.default_rng(seed)
    _, lat0, lon0 = ROUTING_DEPOT
    rows = []
    for i in range(n):
        r = radius_km * math.sqrt(rng.uniform(0.05, 1.0))
        theta = rng.uniform(0, 2 * math.pi)
        dlat = (r * math.cos(theta)) / 111.0
        dlon = (r * math.sin(theta)) / (111.0 * math.cos(math.radians(lat0)))
        rows.append((f"Farm {i + 1:02d}", lat0 + dlat, lon0 + dlon, float(rng.integers(6, 27))))
    return pd.DataFrame(rows, columns=["farm", "lat", "lon", "load_t"]).set_index("farm")
