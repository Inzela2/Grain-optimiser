"""Farm pickup routing: a capacitated vehicle routing problem (CVRP).

Trucks start and end at the silo, collect each farm's load exactly once and
never carry more than their payload. Formulated as a MIP with
Miller-Tucker-Zemlin (MTZ) load constraints, which also remove subtours.

    x[a,b]  1 if a truck drives from node a to node b      (binary)
    u[b]    load on the truck after leaving farm b         (continuous)

    min   sum dist[a,b] * x[a,b]
    s.t.  every farm entered once and left once
          trucks leaving the depot  ==  trucks returning     <= fleet size
          u[b] >= u[a] + load[b] - Q * (1 - x[a,b])           for farms a != b
          load[b] <= u[b] <= Q
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
import pulp

from .data import ROUTING_DEPOT, road_km

DEPOT = "Depot"


@dataclass
class RoutingResult:
    method: str
    status: str
    km: float
    routes: list            # list of lists of farm names (depot implied at both ends)
    solve_seconds: float = 0.0


def distance_matrix(farms: pd.DataFrame) -> pd.DataFrame:
    _, dlat, dlon = ROUTING_DEPOT
    pts = {DEPOT: (dlat, dlon), **{f: (r.lat, r.lon) for f, r in farms.iterrows()}}
    names = list(pts)
    return pd.DataFrame(
        [[0.0 if a == b else road_km(*pts[a], *pts[b]) for b in names] for a in names], index=names, columns=names
    )


def route_km(d: pd.DataFrame, routes: list) -> float:
    total = 0.0
    for r in routes:
        path = [DEPOT, *r, DEPOT]
        total += sum(d.loc[a, b] for a, b in zip(path, path[1:]))
    return total


def solve_cvrp(farms: pd.DataFrame, payload: float = 40.0, fleet: int = 8, time_limit: int = 120) -> RoutingResult:
    d = distance_matrix(farms)
    F = list(farms.index)
    N = [DEPOT, *F]
    arcs = [(a, b) for a in N for b in N if a != b]
    q = farms["load_t"].to_dict()

    m = pulp.LpProblem("farm_pickup_cvrp", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", arcs, cat="Binary")
    u = {f: pulp.LpVariable(f"u_{f.replace(' ', '_')}", lowBound=q[f], upBound=payload) for f in F}

    m += pulp.lpSum(d.loc[a, b] * x[a, b] for a, b in arcs)
    for f in F:
        m += pulp.lpSum(x[a, f] for a in N if a != f) == 1
        m += pulp.lpSum(x[f, b] for b in N if b != f) == 1
    m += pulp.lpSum(x[DEPOT, f] for f in F) == pulp.lpSum(x[f, DEPOT] for f in F)
    m += pulp.lpSum(x[DEPOT, f] for f in F) <= fleet
    for a in F:
        for b in F:
            if a != b:
                m += u[b] >= u[a] + q[b] - payload * (1 - x[a, b])

    t0 = time.perf_counter()
    m.solve(pulp.HiGHS(msg=False, timeLimit=time_limit))
    secs = time.perf_counter() - t0
    status = pulp.LpStatus[m.status]
    if status != "Optimal":
        raise RuntimeError(f"Solver status: {status}")

    nxt = {a: b for (a, b) in arcs if (x[a, b].value() or 0) > 0.5}
    starts = [b for (a, b) in arcs if a == DEPOT and (x[a, b].value() or 0) > 0.5]
    routes = []
    for s in starts:
        r, cur = [], s
        while cur != DEPOT:
            r.append(cur)
            cur = nxt[cur]
        routes.append(r)
    return RoutingResult("MIP CVRP (HiGHS)", status, route_km(d, routes), routes, secs)


def nearest_neighbour(farms: pd.DataFrame, payload: float = 40.0) -> RoutingResult:
    """Dispatcher's rule of thumb: drive to the nearest farm whose load still fits; go home when nothing fits."""
    d = distance_matrix(farms)
    left = set(farms.index)
    routes = []
    while left:
        cur, load, r = DEPOT, 0.0, []
        while True:
            fits = [f for f in left if load + farms.loc[f, "load_t"] <= payload]
            if not fits:
                break
            f = min(fits, key=lambda k: d.loc[cur, k])
            r.append(f)
            load += farms.loc[f, "load_t"]
            left.remove(f)
            cur = f
        routes.append(r)
    return RoutingResult("Nearest neighbour", "Feasible", route_km(d, routes), routes)
