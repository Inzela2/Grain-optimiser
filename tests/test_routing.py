import pytest

from grainopt.data import build_farms
from grainopt.routing import nearest_neighbour, solve_cvrp

PAYLOAD = 40.0


@pytest.fixture(scope="module")
def farms():
    return build_farms()


@pytest.fixture(scope="module")
def cvrp(farms):
    return solve_cvrp(farms, payload=PAYLOAD)


@pytest.mark.parametrize("method", ["cvrp", "nn"])
def test_every_farm_visited_once_and_no_truck_overloaded(farms, cvrp, method):
    res = cvrp if method == "cvrp" else nearest_neighbour(farms, PAYLOAD)
    visited = [f for r in res.routes for f in r]
    assert sorted(visited) == sorted(farms.index)
    for r in res.routes:
        assert farms.loc[r, "load_t"].sum() <= PAYLOAD + 1e-9


def test_cvrp_beats_nearest_neighbour(farms, cvrp):
    assert cvrp.km < nearest_neighbour(farms, PAYLOAD).km


def test_tiny_instance_matches_brute_force():
    """On 5 farms the MIP must match the best of every possible ordering and split."""
    from itertools import permutations

    from grainopt.routing import distance_matrix, route_km

    farms = build_farms(n=5, seed=3)
    d = distance_matrix(farms)
    best = float("inf")
    names = list(farms.index)
    for perm in permutations(names):
        # split the ordering into consecutive trips wherever the next load would overflow
        for mask in range(1 << (len(perm) - 1)):
            routes, cur = [], [perm[0]]
            for k, f in enumerate(perm[1:]):
                if mask >> k & 1:
                    routes.append(cur)
                    cur = [f]
                else:
                    cur.append(f)
            routes.append(cur)
            if all(farms.loc[r, "load_t"].sum() <= PAYLOAD for r in routes):
                best = min(best, route_km(d, routes))
    assert solve_cvrp(farms, payload=PAYLOAD).km == pytest.approx(best, rel=1e-6)
