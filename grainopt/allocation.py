"""Silo-to-port allocation as a mixed-integer program.

A week after harvest, grain sits in inland silos and export sales have been
made by grade. Each port can only receive so much, and each port must take a
minimum tonnage to fill vessels already booked. Which silo should send which
grade to which port, and how many truck trips does that take?

Decision variables
    x[i,j,g]  tonnes of grade g trucked from site i to port j   (continuous, >= 0)
    n[i,j]    truck trips on lane i -> j                        (integer, >= 0)
    y[i,j]    1 if lane i -> j is used this week                (binary)

Objective
    min  sum_ij trip_cost[i,j] * n[i,j]  +  lane_fixed_cost * sum_ij y[i,j]

Constraints
    stock      sum_j x[i,j,g]   <= stock[i,g]        every site i, grade g
    orders     sum_ij x[i,j,g]  == order[g]          every grade g
    capacity   sum_ig x[i,j,g]  <= capacity[j]       every port j
    vessels    sum_ig x[i,j,g]  >= min_load[j]       every port j
    trucks     sum_g x[i,j,g]   <= payload * n[i,j]  every lane
    linking    sum_g x[i,j,g]   <= M[i,j] * y[i,j]   every lane (M = tightest valid bound)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import pandas as pd
import pulp

from .data import Network


@dataclass
class AllocationResult:
    method: str
    status: str
    cost: float
    truck_cost: float
    lane_cost: float
    trucks: int
    lanes: int
    truck_km: float
    flows: pd.DataFrame          # columns: site, port, grade, tonnes
    solve_seconds: float = 0.0

    @property
    def cost_per_tonne(self) -> float:
        return self.cost / self.flows["tonnes"].sum()


def _summarise(net: Network, flows: pd.DataFrame, method: str, status: str, **extra) -> AllocationResult:
    flows = flows[flows["tonnes"] > 1e-6].reset_index(drop=True)
    lane = flows.groupby(["site", "port"], as_index=False)["tonnes"].sum()
    lane["trucks"] = [math.ceil(t / net.payload - 1e-9) for t in lane["tonnes"]]
    lane["trip_cost"] = [net.trip_cost(s, p) for s, p in zip(lane["site"], lane["port"])]
    lane["km"] = [2 * net.dist.loc[s, p] for s, p in zip(lane["site"], lane["port"])]
    truck_cost = float((lane["trucks"] * lane["trip_cost"]).sum())
    lane_cost = float(len(lane) * net.lane_fixed_cost)
    return AllocationResult(
        method=method,
        status=status,
        cost=truck_cost + lane_cost,
        truck_cost=truck_cost,
        lane_cost=lane_cost,
        trucks=int(lane["trucks"].sum()),
        lanes=int(len(lane)),
        truck_km=float((lane["trucks"] * lane["km"]).sum()),
        flows=flows,
        **extra,
    )


def build_model(net: Network, relax: bool = False):
    S, P, G = list(net.sites.index), list(net.ports.index), net.grades
    lanes = [(i, j) for i in S for j in P]
    cat_int = "Continuous" if relax else "Integer"
    cat_bin = "Continuous" if relax else "Binary"

    m = pulp.LpProblem("grain_allocation", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", [(i, j, g) for i, j in lanes for g in G], lowBound=0)
    n = pulp.LpVariable.dicts("n", lanes, lowBound=0, cat=cat_int)
    y = pulp.LpVariable.dicts("y", lanes, lowBound=0, upBound=1, cat=cat_bin)

    m += pulp.lpSum(net.trip_cost(i, j) * n[i, j] for i, j in lanes) + net.lane_fixed_cost * pulp.lpSum(
        y[l] for l in lanes
    )
    for i in S:
        for g in G:
            m += pulp.lpSum(x[i, j, g] for j in P) <= net.sites.loc[i, g], f"stock_{i}_{g}"
    for g in G:
        m += pulp.lpSum(x[i, j, g] for i, j in lanes) == net.orders[g], f"order_{g}"
    for j in P:
        port_in = pulp.lpSum(x[i, j, g] for i in S for g in G)
        m += port_in <= net.ports.loc[j, "capacity"], f"cap_{j}"
        m += port_in >= net.ports.loc[j, "min_load"], f"vessel_{j}"
    for i, j in lanes:
        flow = pulp.lpSum(x[i, j, g] for g in G)
        big_m = min(net.sites.loc[i, G].sum(), net.ports.loc[j, "capacity"])
        m += flow <= net.payload * n[i, j], f"trucks_{i}_{j}"
        m += flow <= big_m * y[i, j], f"link_{i}_{j}"
    return m, x, lanes


def solve_mip(net: Network, time_limit: int = 120, gap: float = 1e-4) -> AllocationResult:
    m, x, lanes = build_model(net)
    t0 = time.perf_counter()
    m.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=gap))
    secs = time.perf_counter() - t0
    status = pulp.LpStatus[m.status]
    if status != "Optimal":
        raise RuntimeError(f"Solver status: {status}")
    flows = pd.DataFrame(
        [(i, j, g, x[i, j, g].value() or 0.0) for i, j in lanes for g in net.grades],
        columns=["site", "port", "grade", "tonnes"],
    )
    return _summarise(net, flows, "MIP (HiGHS)", status, solve_seconds=secs)


def lp_bound(net: Network) -> float:
    """Objective of the LP relaxation: a lower bound on any feasible plan's cost."""
    m, _, _ = build_model(net, relax=True)
    m.solve(pulp.HiGHS(msg=False))
    return float(pulp.value(m.objective))


def greedy(net: Network) -> AllocationResult:
    """A planner's rule of thumb, in two passes.

    1. Fill each port's booked vessels from its cheapest lanes.
    2. Fill the remaining sales from the cheapest lanes overall, while ports have room.
    """
    stock = net.sites[net.grades].copy()
    need = dict(net.orders)
    room = net.ports["capacity"].astype(float).copy()
    rows = []

    def ship(i, j, g, q):
        rows.append((i, j, g, q))
        stock.loc[i, g] -= q
        need[g] -= q
        room[j] -= q

    for j in net.ports.index:
        target = float(net.ports.loc[j, "min_load"])
        for i in sorted(net.sites.index, key=lambda s: net.trip_cost(s, j)):
            for g in net.grades:
                q = min(stock.loc[i, g], need[g], target)
                if q > 0:
                    ship(i, j, g, q)
                    target -= q
            if target <= 0:
                break

    lanes = sorted((net.trip_cost(i, j), i, j) for i in net.sites.index for j in net.ports.index)
    for _, i, j in lanes:
        for g in net.grades:
            q = min(stock.loc[i, g], need[g], room[j])
            if q > 0:
                ship(i, j, g, q)

    unmet = sum(need.values())
    status = "Feasible" if unmet < 1e-6 else f"Unmet {unmet:,.0f} t"
    flows = pd.DataFrame(rows, columns=["site", "port", "grade", "tonnes"])
    flows = flows.groupby(["site", "port", "grade"], as_index=False)["tonnes"].sum()
    return _summarise(net, flows, "Greedy rule of thumb", status)


def check_feasible(net: Network, res: AllocationResult, tol: float = 1e-3) -> list[str]:
    """Return a list of constraint violations (empty list = feasible)."""
    errs = []
    f = res.flows
    if (f["tonnes"] < -tol).any():
        errs.append("negative flow")
    for (i, g), q in f.groupby(["site", "grade"])["tonnes"].sum().items():
        if q > net.sites.loc[i, g] + tol:
            errs.append(f"stock exceeded at {i} ({g})")
    for g in net.grades:
        if abs(f.loc[f["grade"] == g, "tonnes"].sum() - net.orders[g]) > tol:
            errs.append(f"{g} orders not met")
    for j in net.ports.index:
        t = f.loc[f["port"] == j, "tonnes"].sum()
        if t > net.ports.loc[j, "capacity"] + tol:
            errs.append(f"capacity exceeded at {j}")
        if t < net.ports.loc[j, "min_load"] - tol:
            errs.append(f"vessels under-filled at {j}")
    return errs


def capacity_value(net: Network, extra_t: float = 10_000) -> pd.DataFrame:
    """What is an extra `extra_t` tonnes of weekly receival capacity worth at each port?"""
    base = solve_mip(net).cost
    rows = []
    for j in net.ports.index:
        ports = net.ports.copy()
        ports.loc[j, "capacity"] += extra_t
        cost = solve_mip(replace(net, ports=ports)).cost
        rows.append((j, base - cost, (base - cost) / extra_t))
    return pd.DataFrame(rows, columns=["port", "weekly_saving", "saving_per_tonne"]).set_index("port")
