"""Run every model and write results/ (CSV tables, charts and summary.md).

    python -m grainopt
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .allocation import capacity_value, check_feasible, greedy, lp_bound, solve_mip  # noqa: E402
from .data import ROUTING_DEPOT, build_farms, build_network  # noqa: E402
from .routing import nearest_neighbour, solve_cvrp  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
DATA = Path(__file__).resolve().parent.parent / "data"
BLUE, GREY, ORANGE = "#2a6fdb", "#8a8f98", "#e07b39"


def plot_allocation(net, res, path):
    fig, ax = plt.subplots(figsize=(7, 7))
    lane = res.flows.groupby(["site", "port"], as_index=False)["tonnes"].sum()
    for r in lane.itertuples():
        s, p = net.sites.loc[r.site], net.ports.loc[r.port]
        ax.plot([s.lon, p.lon], [s.lat, p.lat], color=BLUE, alpha=0.55, lw=0.6 + r.tonnes / 2500, zorder=1)
    ax.scatter(net.sites.lon, net.sites.lat, s=40, color=GREY, zorder=2, label="Inland silo")
    ax.scatter(net.ports.lon, net.ports.lat, s=140, marker="s", color=ORANGE, zorder=3, label="Export port")
    for name, r in net.sites.iterrows():
        ax.annotate(name, (r.lon, r.lat), xytext=(4, 3), textcoords="offset points", fontsize=8)
    for name, r in net.ports.iterrows():
        ax.annotate(name, (r.lon, r.lat), xytext=(5, -10), textcoords="offset points", fontsize=9, weight="bold")
    ax.set_title("Optimised silo-to-port plan (line width = tonnes)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1.2)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_routes(farms, base, opt, path):
    _, dlat, dlon = ROUTING_DEPOT
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
    for ax, res in zip(axes, [base, opt]):
        cmap = plt.get_cmap("tab10")
        for k, r in enumerate(res.routes):
            lats = [dlat, *farms.loc[r, "lat"], dlat]
            lons = [dlon, *farms.loc[r, "lon"], dlon]
            ax.plot(lons, lats, "-o", color=cmap(k % 10), ms=4, lw=1.4)
        ax.scatter([dlon], [dlat], marker="s", s=120, color="black", zorder=3)
        ax.annotate("Silo", (dlon, dlat), xytext=(6, 6), textcoords="offset points", fontsize=9, weight="bold")
        ax.set_title(f"{res.method}: {res.km:,.0f} km, {len(res.routes)} trips")
        ax.set_aspect(1.15)
        ax.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    # ---- Part 1: silo-to-port allocation ----
    net = build_network()
    net.sites.to_csv(DATA / "sites.csv")
    net.ports.to_csv(DATA / "ports.csv")
    pd.Series(net.orders, name="tonnes").rename_axis("grade").to_csv(DATA / "orders.csv")
    net.dist.to_csv(DATA / "road_km.csv")

    base = greedy(net)
    opt = solve_mip(net)
    bound = lp_bound(net)
    assert not check_feasible(net, base), check_feasible(net, base)
    assert not check_feasible(net, opt), check_feasible(net, opt)
    opt.flows.round(1).to_csv(OUT / "optimised_plan.csv", index=False)
    base.flows.round(1).to_csv(OUT / "greedy_plan.csv", index=False)

    alloc = pd.DataFrame(
        [
            {
                "Plan": r.method,
                "Total cost ($)": round(r.cost),
                "Cost per tonne ($)": round(r.cost_per_tonne, 2),
                "Truck trips": r.trucks,
                "Truck km": round(r.truck_km),
                "Lanes used": r.lanes,
            }
            for r in (base, opt)
        ]
    )
    alloc.to_csv(OUT / "allocation_comparison.csv", index=False)
    cap = capacity_value(net).round(2)
    cap.to_csv(OUT / "capacity_value.csv")
    port_mix = pd.concat(
        {
            "Greedy (t)": base.flows.groupby("port")["tonnes"].sum(),
            "Optimised (t)": opt.flows.groupby("port")["tonnes"].sum(),
            "Capacity (t)": net.ports["capacity"],
            "Booked vessels (t)": net.ports["min_load"],
        },
        axis=1,
    ).round()
    plot_allocation(net, opt, OUT / "allocation_map.png")

    # ---- Part 2: farm pickup routing ----
    farms = build_farms()
    farms.to_csv(DATA / "farms.csv")
    nn = nearest_neighbour(farms)
    cvrp = solve_cvrp(farms)
    routes = pd.DataFrame(
        [
            {"Plan": r.method, "Truck km": round(r.km, 1), "Trips": len(r.routes),
             "Routes": " | ".join(" > ".join(x) for x in r.routes)}
            for r in (nn, cvrp)
        ]
    )
    routes.to_csv(OUT / "routing_comparison.csv", index=False)
    plot_routes(farms, nn, cvrp, OUT / "routing_map.png")

    saving = base.cost - opt.cost
    km_saving = nn.km - cvrp.km
    best_port = cap["saving_per_tonne"].idxmax()
    lines = [
        "# Results",
        "",
        "Generated by `python -m grainopt`. All inputs are synthetic (see README).",
        "",
        "## Part 1: silo-to-port allocation",
        "",
        alloc.to_markdown(index=False, intfmt=","),
        "",
        f"- The MIP plan costs **${saving:,.0f} less ({100 * saving / base.cost:.1f}%)** than the greedy rule of thumb "
        f"for the same {sum(net.orders.values()):,.0f} t of export sales, and drives "
        f"{base.truck_km - opt.truck_km:,.0f} fewer truck km.",
        f"- LP relaxation lower bound: ${bound:,.0f}. The MIP plan is within "
        f"{100 * (opt.cost - bound) / bound:.2f}% of it, so no plan can be much cheaper. "
        f"Solved in {opt.solve_seconds:.1f} s.",
        "",
        "Tonnes received by port:",
        "",
        port_mix.to_markdown(floatfmt=",.0f"),
        "",
        "### What is extra port capacity worth?",
        "",
        "Re-solving with 10,000 t more weekly receival capacity at one port at a time:",
        "",
        cap.rename(columns={"weekly_saving": "Weekly saving ($)", "saving_per_tonne": "Saving per extra tonne ($)"})
        .to_markdown(floatfmt=",.2f"),
        "",
        f"- Capacity at **{best_port}** is the bottleneck worth paying for "
        f"(${cap.loc[best_port, 'saving_per_tonne']:.2f} saved per extra tonne). Extra capacity at "
        f"{' and '.join(cap.index[cap['saving_per_tonne'] < 1])} saves less than $1 per tonne, "
        "so it is not worth paying for this week.",
        "",
        "## Part 2: farm pickup routing",
        "",
        routes[["Plan", "Truck km", "Trips"]].to_markdown(index=False),
        "",
        f"- The CVRP plan collects the same {farms['load_t'].sum():.0f} t from {len(farms)} farms with "
        f"**{km_saving:,.0f} fewer km ({100 * km_saving / nn.km:.1f}%)**. Solved to proven optimality "
        f"in {cvrp.solve_seconds:.1f} s.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
