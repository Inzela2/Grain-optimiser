# Grain logistics optimiser

![tests](https://github.com/Inzela2/grain-logistics-optimiser/actions/workflows/tests.yml/badge.svg)

After harvest, grain sits in inland silos while export sales are made by grade and vessels are booked at port. This project answers two everyday supply chain questions with mathematical optimisation in Python, and measures each answer against the rule of thumb a planner would otherwise use:

1. **Silo-to-port allocation (mixed-integer program):** which silo should send which grade to which port, and how many truck trips does that take, at least cost?
2. **Farm pickup routing (capacitated vehicle routing problem):** which order should trucks collect loads from farms around a silo, so total kilometres are as low as possible?

Both are solved with [PuLP](https://coin-or.github.io/pulp/) and the open-source [HiGHS](https://highs.dev/) solver.

![Optimised silo-to-port plan](results/allocation_map.png)

## Results

| Question | Rule of thumb | Optimised | Saving |
|---|---|---|---|
| Silo-to-port allocation, one week, 189,600 t | $12.87M | **$12.29M** | **$581K (4.5%)**, 186K fewer truck km |
| Farm pickup routing, 14 farms, 208 t | 1,266 km | **1,021 km** | **245 km (19.3%)** |

- **The allocation plan is provably near-optimal.** The LP relaxation gives a lower bound of $12.28M, so the MIP plan is within 0.07% of the cheapest plan that could exist. It solves in under 1 second.
- **The greedy rule fills the nearest ports first** and then has to send the leftover Victorian grain a long way. The MIP balances the whole network at once: it fills Portland to capacity and sends less to Geelong.
- **Extra port capacity is only worth paying for at the bottleneck.** Re-solving with 10,000 t more weekly capacity at one port at a time shows extra capacity at Port Kembla saves $31.78 per tonne and at Newcastle $22.71, but at Geelong and Portland less than $1. That's the kind of answer a business can act on (for example, where to add receival shifts).
- **The routing plan is proven optimal** (4 s), and a test checks it against brute force on a small instance.

Full tables: [`results/summary.md`](results/summary.md). Routes: [`results/routing_map.png`](results/routing_map.png).

![Routing comparison](results/routing_map.png)

## Model 1: silo-to-port allocation (MIP)

**Sets:** sites *i* (14 silos in NSW and Victoria), ports *j* (Newcastle, Port Kembla, Geelong, Portland), grades *g* (wheat, barley).

**Decision variables**

| Variable | Meaning | Type |
|---|---|---|
| x<sub>ijg</sub> | tonnes of grade *g* from site *i* to port *j* | continuous ≥ 0 |
| n<sub>ij</sub> | truck trips on lane *i → j* | integer ≥ 0 |
| y<sub>ij</sub> | 1 if lane *i → j* is used this week | binary |

**Objective:** minimise Σ<sub>ij</sub> trip_cost<sub>ij</sub> · n<sub>ij</sub> + lane_cost · Σ<sub>ij</sub> y<sub>ij</sub>

where trip_cost = 2 × road km × $/km + loading cost (the truck returns empty).

**Constraints**

| Name | Constraint | Meaning |
|---|---|---|
| Stock | Σ<sub>j</sub> x<sub>ijg</sub> ≤ stock<sub>ig</sub> | can't ship more than is in the silo |
| Orders | Σ<sub>ij</sub> x<sub>ijg</sub> = order<sub>g</sub> | every export sale is filled, through any port |
| Port capacity | Σ<sub>ig</sub> x<sub>ijg</sub> ≤ capacity<sub>j</sub> | weekly receival limit |
| Booked vessels | Σ<sub>ig</sub> x<sub>ijg</sub> ≥ min_load<sub>j</sub> | vessels already booked must be filled |
| Trucks | Σ<sub>g</sub> x<sub>ijg</sub> ≤ 40 · n<sub>ij</sub> | whole B-double trips, 40 t each |
| Linking | Σ<sub>g</sub> x<sub>ijg</sub> ≤ M<sub>ij</sub> · y<sub>ij</sub> | flow only on lanes that are opened (big-M set to the tightest valid bound) |

**Baseline:** a two-pass greedy rule. First fill each port's booked vessels from its cheapest lanes, then fill the remaining sales from the cheapest lanes overall while ports have room.

## Model 2: farm pickup routing (CVRP)

Trucks leave the silo, collect each farm's load exactly once, never carry more than 40 t and return to the silo. Formulated as a MIP with binary arc variables x<sub>ab</sub> and Miller-Tucker-Zemlin load variables u<sub>b</sub>:

- every farm is entered once and left once
- trucks leaving the silo = trucks returning ≤ fleet size
- u<sub>b</sub> ≥ u<sub>a</sub> + load<sub>b</sub> − Q(1 − x<sub>ab</sub>), with load<sub>b</sub> ≤ u<sub>b</sub> ≤ Q, which enforces capacity and removes subtours

**Baseline:** nearest neighbour. Drive to the closest farm whose load still fits; go back to the silo when nothing fits.

## Design decisions

| Decision | Why |
|---|---|
| Compare every model with a rule of thumb | An optimisation model only earns its place if it beats what a planner would do anyway. |
| Report the LP relaxation bound | Shows how far from the best possible plan the answer could be, not just that it's "optimal" by the solver's word. |
| Integer truck trips, not just tonnes | Costs are paid per truck; a continuous model would understate them on low-volume lanes. |
| Orders by grade at any port, plus booked vessel minimums | Makes port capacity a real trade-off, so the model can price capacity. |
| Re-solve for capacity value instead of only reading LP duals | The MIP has integer trucks and lane fixed costs, so duals from the relaxation can mislead; re-solving gives a direct, explainable answer. |
| Brute-force test on a tiny routing instance | Proves the MTZ formulation is correct, not just that it runs. |
| HiGHS via PuLP | Open source, fast and easy to swap for Gurobi or CPLEX at larger scale. |

## Run it

```bash
pip install -e ".[dev]"
pytest                  # 11 tests: feasibility, bounds, infeasibility, brute-force check
python -m grainopt      # writes data/ and results/ (tables, charts, summary.md)
```

## Data and limitations

- Site and port **locations are real towns**; road distances are straight-line distance × 1.3.
- **Stocks, export orders, port capacities and costs are synthetic**, generated from a fixed seed to resemble one busy post-harvest week. They are not any company's data.
- Road only. A natural next step is adding **rail** as a second mode with train-size integer variables and rail path capacity.
- One week, one period. A multi-period version would add silo inventory balance and vessel arrival dates.
- MTZ is fine for tens of farms. For hundreds, use OR-Tools routing or a column-generation approach.

## Project structure

```
grainopt/
  data.py         network, distances, cost parameters, farm instance
  allocation.py   MIP, LP bound, greedy baseline, feasibility checker, capacity what-if
  routing.py      CVRP MIP (MTZ) and nearest-neighbour baseline
  __main__.py     runs everything, writes results/
tests/            pytest suite
results/          generated tables, charts and summary.md
```
