from dataclasses import replace

import pytest

from grainopt.allocation import check_feasible, greedy, lp_bound, solve_mip
from grainopt.data import build_network


@pytest.fixture(scope="module")
def net():
    return build_network()


@pytest.fixture(scope="module")
def opt(net):
    return solve_mip(net)


def test_mip_plan_meets_every_constraint(net, opt):
    assert check_feasible(net, opt) == []


def test_greedy_plan_is_feasible(net):
    assert check_feasible(net, greedy(net)) == []


def test_mip_beats_greedy(net, opt):
    assert opt.cost < greedy(net).cost


def test_lp_bound_is_below_mip_and_tight(net, opt):
    bound = lp_bound(net)
    assert bound <= opt.cost + 1e-6
    assert (opt.cost - bound) / bound < 0.01


def test_trucks_carry_every_tonne(net, opt):
    lane = opt.flows.groupby(["site", "port"])["tonnes"].sum()
    assert opt.trucks * net.payload >= lane.sum()


def test_infeasible_when_orders_exceed_port_capacity(net):
    ports = net.ports.copy()
    ports["capacity"] = ports["min_load"]  # far below total sales
    with pytest.raises(RuntimeError):
        solve_mip(replace(net, ports=ports))


def test_check_feasible_catches_violations(net, opt):
    bad = replace(opt, flows=opt.flows.assign(tonnes=opt.flows["tonnes"] * 1.5))
    assert check_feasible(net, bad)
