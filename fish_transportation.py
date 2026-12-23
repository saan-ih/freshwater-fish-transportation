#!/usr/bin/env python3
"""Freshwater fish transportation case study: LP, vehicle MILP and sensitivities.

Author: Ihsaan Want
Run: python fish_transportation.py
Outputs are written to ./results by default.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

__author__ = "Ihsaan Want"

TITLE = ("Transportation of Fresh Water Fishes: A Case Study Using "
         "Multi-Objective Transportation Problem")

LAKH = 100_000.0
TOL = 1e-6

# Original case data; quantities are in lakh fish.
SUPPLIERS = ["Sigar", "Thiruvarur", "Velankanni"]
MARKETS = ["Kumbakonam", "Tanjore", "Sirkali"]
SUPPLY_LAKH = np.array([7.0, 5.0, 4.0])
DEMAND_LAKH = np.array([3.0, 4.0, 6.0])

# Provisional road-distance planning estimates (km), not verified live routes.
DISTANCE_KM = np.array([
    [51.0, 71.0, 72.0],
    [40.0, 60.0, 61.0],
    [75.0, 92.0, 74.0],
])

CASE_RATE_INR_PER_FISH_KM = 0.015
FISH_WEIGHT_KG = 1.0

# Illustrative operating assumptions; replace with actual quotations/specifications.
VAN_CAPACITY_KG = 1000.0
VAN_RATE_INR_PER_KM = 30.0
RETURN_DISTANCE_FACTOR = 1.0  # 1 = one-way charge; 2 = return journey charge

# Sensitivity assumptions, not industry standards or observed outcomes.
SPEEDS_KMPH = (50.0, 60.0, 70.0)
TEMPERATURES_C = (0.0, 5.0, 10.0, 15.0)
REFERENCE_SHELF_LIFE_DAYS = 10.0
SELLING_PRICE_INR_PER_KG = 200.0
WASTAGE_RATES = (0.005, 0.01, 0.02)

CASE_OVERVIEW = (
    "The case examines transportation of highly perishable freshwater fish "
    "caught in Nagapattinam and Thiruvarur districts of Tamil Nadu. It studies "
    "the relationship between distance, speed, travel time and spoilage, and "
    "frames distribution as a multi-objective transportation problem. The "
    "stated objectives are to minimise total distance, transportation time "
    "and spoilage. The case describes using LINGO to obtain an optimal "
    "compromise solution."
)

ACADEMIC_ANSWERS = pd.DataFrame([
    {
        "Question": "1. What are the key considerations when formulating a transportation problem for fish distribution in Tamil Nadu?",
        "Answer": (
            "Identify supplier-wise availability and destination-wise demand; "
            "establish reliable origin-destination distances; account for "
            "perishability and elapsed time from catch to delivery; consider "
            "vehicle speed, capacity, road conditions, handling, icing or "
            "refrigeration, temperature exposure and hygiene; include transport "
            "cost and service constraints; and define measurable objectives. "
            "A dummy destination can balance excess supply mathematically, but "
            "it is not a real market. A multi-objective model must specify how "
            "distance, time and freshness/spoilage are measured and how trade-offs "
            "are prioritised."
        ),
    },
    {
        "Question": "2. How does the transportation method affect marketing of agricultural products such as fish?",
        "Answer": (
            "Transportation affects delivered freshness, saleable quantity, "
            "product quality, market reach, delivery reliability and distribution "
            "cost. Faster and temperature-controlled movement can preserve quality "
            "and support access to distant markets. Delays, poor handling or "
            "inadequate cold-chain conditions can cause physical losses or price "
            "discounts. Transport efficiency therefore influences customer "
            "satisfaction, selling price, margins, competitiveness and the "
            "ability to supply markets consistently."
        ),
    },
])


REFERENCES = pd.DataFrame([
    {
        "Topic": "Transportation problem formulation",
        "Citation": "Hitchcock, F. L. (1941). The Distribution of a Product from Several Sources to Numerous Localities. Journal of Mathematics and Physics, 20, 224-230.",
        "Identifier_or_Note": "Foundational LP transportation formulation.",
    },
    {
        "Topic": "Bacterial growth square-root model",
        "Citation": "Ratkowsky, D. A., Olley, J., McMeekin, T. A., & Ball, A. (1982). Relationship between temperature and growth rate of bacterial cultures. Journal of Bacteriology, 149(1), 1-5.",
        "Identifier_or_Note": "Underlying basis for the square-root RRS relation.",
    },
    {
        "Topic": "Relative rate of spoilage (RRS) & chilled shelf life",
        "Citation": "Huss, H. H. (1995). Quality and quality changes in fresh fish. FAO Fisheries Technical Paper No. 348. Rome: FAO.",
        "Identifier_or_Note": "ISBN 92-5-103507-5. Source for RRS(T) = (0.1T + 1)^2 and chilled fish spoilage stages.",
    },
    {
        "Topic": "Dual revised simplex / HiGHS solver",
        "Citation": "Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. Mathematical Programming Computation, 10(1), 119-142.",
        "Identifier_or_Note": "DOI: 10.1007/s12532-017-0130-5",
    },
    {
        "Topic": "SciPy optimization interface",
        "Citation": "Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods, 17(3), 261-272.",
        "Identifier_or_Note": "DOI: 10.1038/s41592-019-0686-2",
    },
    {
        "Topic": "Tamil Nadu case-study problem data",
        "Citation": "Transportation of Fresh Water Fishes: A Case Study Using Multi-Objective Transportation Problem (provided case document).",
        "Identifier_or_Note": "Supply, demand, fish weight and INR 0.015/fish-km rate only; cite original publication separately.",
    },
])


@dataclass(frozen=True)
class CaseConfig:
    suppliers: tuple[str, ...] = field(default_factory=lambda: tuple(SUPPLIERS))
    markets: tuple[str, ...] = field(default_factory=lambda: tuple(MARKETS))
    supply_lakh: np.ndarray = field(default_factory=lambda: SUPPLY_LAKH.copy())
    demand_lakh: np.ndarray = field(default_factory=lambda: DEMAND_LAKH.copy())
    distance_km: np.ndarray = field(default_factory=lambda: DISTANCE_KM.copy())
    case_rate_inr_per_fish_km: float = CASE_RATE_INR_PER_FISH_KM
    fish_weight_kg: float = FISH_WEIGHT_KG
    van_capacity_kg: float = VAN_CAPACITY_KG
    van_rate_inr_per_km: float = VAN_RATE_INR_PER_KM
    return_distance_factor: float = RETURN_DISTANCE_FACTOR
    speeds_kmph: tuple[float, ...] = SPEEDS_KMPH
    temperatures_c: tuple[float, ...] = TEMPERATURES_C
    reference_shelf_life_days: float = REFERENCE_SHELF_LIFE_DAYS
    selling_price_inr_per_kg: float = SELLING_PRICE_INR_PER_KG
    wastage_rates: tuple[float, ...] = WASTAGE_RATES


def validate_config(cfg: CaseConfig) -> None:
    if not cfg.suppliers or not cfg.markets:
        raise ValueError("Suppliers and markets must be non-empty.")
    if cfg.distance_km.shape != (len(cfg.suppliers), len(cfg.markets)):
        raise ValueError("Distance matrix dimensions do not match suppliers/markets.")
    if len(cfg.supply_lakh) != len(cfg.suppliers) or len(cfg.demand_lakh) != len(cfg.markets):
        raise ValueError("Supply/demand arrays do not match their labels.")
    for name, arr in (("supply", cfg.supply_lakh), ("demand", cfg.demand_lakh), ("distance", cfg.distance_km)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values.")
        if np.any(arr < 0):
            raise ValueError(f"{name} must be non-negative.")
    if float(cfg.supply_lakh.sum()) + 1e-9 < float(cfg.demand_lakh.sum()):
        raise ValueError("Demand exceeds supply; a dummy supplier is required.")
    if cfg.case_rate_inr_per_fish_km < 0:
        raise ValueError("Case transport rate must be non-negative.")
    if cfg.fish_weight_kg <= 0:
        raise ValueError("Fish weight must be positive.")
    if cfg.van_capacity_kg <= 0 or cfg.van_rate_inr_per_km < 0:
        raise ValueError("Invalid vehicle capacity or rate.")
    if cfg.return_distance_factor < 1.0:
        raise ValueError("Return distance factor must be >= 1.0.")
    if not cfg.speeds_kmph or any(s <= 0 for s in cfg.speeds_kmph):
        raise ValueError("All speeds must be positive.")
    if cfg.reference_shelf_life_days <= 0:
        raise ValueError("Reference shelf life must be positive.")
    if cfg.selling_price_inr_per_kg < 0:
        raise ValueError("Selling price must be non-negative.")
    if any(not (0.0 <= r <= 1.0) for r in cfg.wastage_rates):
        raise ValueError("Wastage rates must be between 0 and 1.")


def balanced_inputs(cfg: CaseConfig):
    surplus = float(cfg.supply_lakh.sum() - cfg.demand_lakh.sum())
    if surplus > 1e-9:
        demand = np.append(cfg.demand_lakh, surplus)
        distances = np.column_stack([cfg.distance_km, np.zeros(len(cfg.suppliers))])
        destinations = list(cfg.markets) + ["Dummy destination (surplus)"]
    else:
        demand = cfg.demand_lakh.copy()
        distances = cfg.distance_km.copy()
        destinations = list(cfg.markets)
    return cfg.supply_lakh.copy(), demand, distances, destinations


def _check_transport_balance(x: np.ndarray, supply: np.ndarray, demand: np.ndarray, label: str) -> None:
    if np.any(x < -TOL):
        raise RuntimeError(f"{label} violated non-negativity.")
    if not np.allclose(x.sum(axis=1), supply, atol=TOL, rtol=1e-6):
        raise RuntimeError(f"{label} violated supply constraints.")
    if not np.allclose(x.sum(axis=0), demand, atol=TOL, rtol=1e-6):
        raise RuntimeError(f"{label} violated demand constraints.")


def _gross_sales_value(cfg: CaseConfig) -> float:
    return float(cfg.demand_lakh.sum() * LAKH * cfg.fish_weight_kg * cfg.selling_price_inr_per_kg)


def solve_distance_lp(cfg: CaseConfig = CaseConfig()):
    """Minimise lakh-fish-kilometres using a balanced transportation LP."""
    supply, demand, distance, destinations = balanced_inputs(cfg)
    m, n = distance.shape
    a_eq = []
    b_eq = []
    for i in range(m):
        row = np.zeros(m * n)
        row[i * n:(i + 1) * n] = 1.0
        a_eq.append(row)
        b_eq.append(supply[i])
    for j in range(n):
        row = np.zeros(m * n)
        row[j::n] = 1.0
        a_eq.append(row)
        b_eq.append(demand[j])

    result = linprog(
        distance.ravel(),
        A_eq=np.asarray(a_eq),
        b_eq=np.asarray(b_eq),
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Distance LP failed: {result.message}")

    x = result.x.reshape(m, n)
    _check_transport_balance(x, supply, demand, "Distance LP")

    # Shift MODI potentials so u[0] = 0; reduced costs prove optimality (>= 0).
    marginals = result.eqlin.marginals
    u = marginals[:m]
    v = marginals[m:]
    shift = u[0]
    u_modi = u - shift
    v_modi = v + shift
    reduced_costs = distance - (u_modi[:, None] + v_modi[None, :])
    reduced_df = pd.DataFrame(reduced_costs, index=cfg.suppliers, columns=destinations)
    reduced_df.index.name = "Supplier"

    frame = pd.DataFrame(x, index=cfg.suppliers, columns=destinations)
    frame.index.name = "Supplier"

    weighted_lakh_fish_km = float((x * distance).sum())
    delivered_lakh = float(cfg.demand_lakh.sum())
    delivered_kg = delivered_lakh * LAKH * cfg.fish_weight_kg
    cost_inr = weighted_lakh_fish_km * LAKH * cfg.case_rate_inr_per_fish_km
    gross_sales = _gross_sales_value(cfg)

    metrics = {
        "total_supply_lakh_fish": float(supply.sum()),
        "market_demand_lakh_fish": delivered_lakh,
        "surplus_lakh_fish": max(float(supply.sum() - delivered_lakh), 0.0),
        "weighted_distance_lakh_fish_km": weighted_lakh_fish_km,
        "average_distance_km": (weighted_lakh_fish_km / delivered_lakh) if delivered_lakh > 0 else 0.0,
        "original_case_transport_cost_inr": cost_inr,
        "original_case_transport_cost_lakh_inr": cost_inr / LAKH,
        "original_case_cost_per_kg_inr": (cost_inr / delivered_kg) if delivered_kg > 0 else 0.0,
        "original_case_break_even_wastage_pct": (cost_inr / gross_sales * 100.0) if gross_sales > 0 else 0.0,
    }
    return x, frame, reduced_df, metrics


def solve_vehicle_milp(cfg: CaseConfig = CaseConfig()):
    """Minimise illustrative van cost with integer trips and route capacity."""
    supply, demand, distance, destinations = balanced_inputs(cfg)
    m, n = distance.shape
    n_markets = len(cfg.markets)
    nroutes = m * n
    nreal = m * n_markets
    nvars = nroutes + nreal  # x route quantities in kg, then integer trip counts

    objective = np.zeros(nvars)
    objective[nroutes:] = (
        cfg.distance_km.ravel() * cfg.van_rate_inr_per_km * cfg.return_distance_factor
    )

    supply_kg = supply * LAKH * cfg.fish_weight_kg
    demand_kg = demand * LAKH * cfg.fish_weight_kg

    rows, lows, highs = [], [], []
    for i in range(m):
        row = np.zeros(nvars)
        row[i * n:(i + 1) * n] = 1.0
        rows.append(row); lows.append(supply_kg[i]); highs.append(supply_kg[i])
    for j in range(n):
        row = np.zeros(nvars)
        row[j:nroutes:n] = 1.0
        rows.append(row); lows.append(demand_kg[j]); highs.append(demand_kg[j])
    for i in range(m):
        for j in range(n_markets):
            row = np.zeros(nvars)
            row[i * n + j] = 1.0
            row[nroutes + i * n_markets + j] = -cfg.van_capacity_kg
            rows.append(row); lows.append(-np.inf); highs.append(0.0)

    constraints = LinearConstraint(np.asarray(rows), np.asarray(lows), np.asarray(highs))
    integrality = np.zeros(nvars, dtype=int)
    integrality[nroutes:] = 1
    result = milp(
        objective,
        integrality=integrality,
        bounds=Bounds(np.zeros(nvars), np.full(nvars, np.inf)),
        constraints=constraints,
        options={"time_limit": 120},
    )
    if not result.success:
        raise RuntimeError(f"Vehicle MILP failed: {result.message}")

    x = result.x[:nroutes].reshape(m, n)
    raw_trips = result.x[nroutes:]
    if not np.allclose(raw_trips, np.rint(raw_trips), atol=1e-5):
        raise RuntimeError("Vehicle MILP returned non-integer trip counts.")
    trips = np.rint(raw_trips).astype(int).reshape(m, n_markets)
    _check_transport_balance(x, supply_kg, demand_kg, "Vehicle MILP")
    if np.any(x[:, :n_markets] > trips * cfg.van_capacity_kg + TOL):
        raise RuntimeError("Vehicle MILP violated route capacity constraints.")

    allocation = pd.DataFrame(x, index=cfg.suppliers, columns=destinations)
    allocation.index.name = "Supplier"

    trip_rows = []
    for i, source in enumerate(cfg.suppliers):
        for j, market in enumerate(cfg.markets):
            if x[i, j] > TOL or trips[i, j] > 0:
                one_way = float(cfg.distance_km[i, j])
                billed_km = trips[i, j] * one_way * cfg.return_distance_factor
                trip_rows.append({
                    "Supplier": source,
                    "Destination": market,
                    "Fish_kg": float(x[i, j]),
                    "One_way_distance_km": one_way,
                    "Van_trips": int(trips[i, j]),
                    "Vehicle_capacity_kg": cfg.van_capacity_kg,
                    "Van_rate_INR_per_km": cfg.van_rate_inr_per_km,
                    "Return_distance_factor": cfg.return_distance_factor,
                    "Loaded_vehicle_km": float(trips[i, j] * one_way),
                    "Billed_vehicle_km": float(billed_km),
                    "Estimated_trip_cost_INR": float(billed_km * cfg.van_rate_inr_per_km),
                })
    trip_frame = pd.DataFrame(trip_rows)
    market_kg = float(cfg.demand_lakh.sum() * LAKH * cfg.fish_weight_kg)
    loaded_km = float((trips * cfg.distance_km).sum())
    billed_km = loaded_km * cfg.return_distance_factor
    gross_sales = _gross_sales_value(cfg)

    metrics = {
        "vehicle_model_total_trips": int(trips.sum()),
        "vehicle_model_loaded_km": loaded_km,
        "vehicle_model_billed_km": billed_km,
        "vehicle_model_total_cost_inr": float(result.fun),
        "vehicle_model_market_quantity_kg": market_kg,
        "vehicle_model_cost_per_kg_inr": (float(result.fun) / market_kg) if market_kg > 0 else 0.0,
        "vehicle_model_break_even_wastage_pct": (float(result.fun) / gross_sales * 100.0) if gross_sales > 0 else 0.0,
    }
    return allocation, trip_frame, metrics


def relative_spoilage_rate(temperature_c: float) -> float:
    """Relative rate multiplier RRS(T)=(0.1T+1)^2; not a spoilage percentage."""
    return float((0.1 * temperature_c + 1.0) ** 2)


def freshness_sensitivity(allocation: np.ndarray, cfg: CaseConfig = CaseConfig()) -> pd.DataFrame:
    """Compute weighted freshness-life consumption proxy and journey times."""
    n_s, n_m = len(cfg.suppliers), len(cfg.markets)
    real_alloc = allocation[:, :n_m]
    delivered = float(cfg.demand_lakh.sum())
    shelf_hours = cfg.reference_shelf_life_days * 24.0
    base_speed = min(cfg.speeds_kmph)

    rows = []
    for speed in cfg.speeds_kmph:
        journey_hours = cfg.distance_km / speed
        active = real_alloc > TOL
        weighted_hours = float((real_alloc * journey_hours).sum())
        avg_hours = (weighted_hours / delivered) if delivered > 0 else 0.0
        longest_hours = float(journey_hours[active].max()) if np.any(active) else 0.0
        time_reduction_pct = (1.0 - base_speed / speed) * 100.0

        for temp in cfg.temperatures_c:
            rrs = relative_spoilage_rate(temp)
            proxy_pct = (weighted_hours * rrs / (delivered * shelf_hours) * 100.0) if delivered > 0 else 0.0
            rows.append({
                "Speed_kmph": float(speed),
                "Temperature_C": float(temp),
                "Weighted_avg_journey_hours": avg_hours,
                "Longest_journey_hours": longest_hours,
                "Time_reduction_vs_base_pct": time_reduction_pct,
                "Relative_rate_multiplier": rrs,
                "Freshness_life_consumed_proxy_pct": proxy_pct,
                "Interpretation": "Proxy only; not measured physical spoilage.",
            })
    return pd.DataFrame(rows)


def wastage_sensitivity(cfg: CaseConfig = CaseConfig()) -> pd.DataFrame:
    market_kg = float(cfg.demand_lakh.sum() * LAKH * cfg.fish_weight_kg)
    rows = []
    for rate in cfg.wastage_rates:
        lost_kg = market_kg * rate
        rows.append({
            "Assumed_wastage_pct": rate * 100.0,
            "Market_quantity_kg": market_kg,
            "Hypothetical_wasted_quantity_kg": lost_kg,
            "Remaining_saleable_kg": market_kg - lost_kg,
            "Assumed_selling_price_INR_per_kg": cfg.selling_price_inr_per_kg,
            "Hypothetical_revenue_at_risk_INR": lost_kg * cfg.selling_price_inr_per_kg,
            "Note": "Illustrative sensitivity, not an observed wastage rate.",
        })
    return pd.DataFrame(rows)


def case_input_table(cfg: CaseConfig = CaseConfig()) -> pd.DataFrame:
    rows = []
    for name, qty in zip(cfg.suppliers, cfg.supply_lakh):
        rows.append({"Type": "Supplier", "Name": name, "Quantity_lakh_fish": float(qty), "Notes": ""})
    for name, qty in zip(cfg.markets, cfg.demand_lakh):
        rows.append({"Type": "Destination", "Name": name, "Quantity_lakh_fish": float(qty), "Notes": ""})
    rows.extend([
        {"Type": "Case input", "Name": "Fish weight", "Quantity_lakh_fish": np.nan, "Notes": f"{cfg.fish_weight_kg:g} kg per fish"},
        {"Type": "Case input", "Name": "Transport rate", "Quantity_lakh_fish": np.nan, "Notes": f"INR {cfg.case_rate_inr_per_fish_km} per fish per km"},
        {"Type": "Model assumption", "Name": "Van capacity", "Quantity_lakh_fish": np.nan, "Notes": f"{cfg.van_capacity_kg:.0f} kg; illustrative"},
        {"Type": "Model assumption", "Name": "Van rate", "Quantity_lakh_fish": np.nan, "Notes": f"INR {cfg.van_rate_inr_per_km}/km; illustrative"},
        {"Type": "Model assumption", "Name": "Return distance factor", "Quantity_lakh_fish": np.nan, "Notes": f"{cfg.return_distance_factor:g} (1=one-way, 2=round trip)"},
    ])
    return pd.DataFrame(rows)


def export_results(
    outdir: Path,
    cfg: CaseConfig,
    lp_frame: pd.DataFrame,
    reduced_df: pd.DataFrame,
    lp_metrics: dict,
    milp_frame: pd.DataFrame,
    trip_frame: pd.DataFrame,
    milp_metrics: dict,
    freshness: pd.DataFrame,
    wastage: pd.DataFrame,
    excel: bool = True,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "model_summary.json").write_text(
        json.dumps({"author": __author__, **lp_metrics, **milp_metrics}, indent=2),
        encoding="utf-8",
    )
    lp_frame.to_csv(outdir / "distance_lp_allocation.csv")
    reduced_df.to_csv(outdir / "lp_reduced_costs.csv")
    milp_frame.to_csv(outdir / "vehicle_milp_allocation.csv")
    trip_frame.to_csv(outdir / "vehicle_trip_plan.csv", index=False)
    freshness.to_csv(outdir / "freshness_sensitivity.csv", index=False)
    wastage.to_csv(outdir / "wastage_sensitivity.csv", index=False)

    if excel:
        path = outdir / "fish_transportation_analysis.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            case_input_table(cfg).to_excel(writer, sheet_name="Case Inputs", index=False)
            pd.DataFrame(cfg.distance_km, index=cfg.suppliers, columns=cfg.markets).to_excel(
                writer, sheet_name="Distance Matrix"
            )
            lp_frame.to_excel(writer, sheet_name="Distance LP Allocation")
            reduced_df.to_excel(writer, sheet_name="LP Reduced Costs")
            pd.DataFrame([lp_metrics]).T.rename_axis("Metric").rename(
                columns={0: "Value"}
            ).to_excel(writer, sheet_name="Distance LP Results")
            milp_frame.to_excel(writer, sheet_name="Vehicle MILP Allocation")
            trip_frame.to_excel(writer, sheet_name="Vehicle Trip Plan", index=False)
            pd.DataFrame([milp_metrics]).T.rename_axis("Metric").rename(
                columns={0: "Value"}
            ).to_excel(writer, sheet_name="Vehicle MILP Results")
            freshness.to_excel(writer, sheet_name="Freshness Sensitivity", index=False)
            wastage.to_excel(writer, sheet_name="Wastage Sensitivity", index=False)
            ACADEMIC_ANSWERS.to_excel(writer, sheet_name="Academic Answers", index=False)
            REFERENCES.to_excel(writer, sheet_name="References", index=False)
            pd.DataFrame({
                "Case_overview": [CASE_OVERVIEW] + [""] * 5,
                "Data_notes": [
                    "Each fish weighs 1 kg.",
                    "Supply: Sigar 7 lakh; Thiruvarur 5 lakh; Velankanni 4 lakh.",
                    "Demand: Kumbakonam 3 lakh; Tanjore 4 lakh; Sirkali 6 lakh.",
                    "Supply exceeds demand by 3 lakh fish; dummy destination balances LP.",
                    "Original cost: INR 0.015 per fish per km.",
                    "The case describes LINGO and a multi-objective compromise solution.",
                ],
            }).to_excel(writer, sheet_name="Case Description", index=False)

        # Format workbook lazily so --skip-excel does not require openpyxl.
        from openpyxl import load_workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter

        wb = load_workbook(path)
        wb.properties.creator = __author__
        wb.properties.title = TITLE
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="263746")
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, str) and len(cell.value) > 60:
                        cell.alignment = Alignment(wrap_text=True, vertical="top")
            for col in ws.columns:
                max_len = max(
                    (len(line) for c in col for line in str(c.value or "").splitlines() or [""]),
                    default=0,
                )
                ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(max_len + 2, 12), 55)
        wb.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-excel", action="store_true")
    args = parser.parse_args()

    cfg = CaseConfig()
    validate_config(cfg)
    x, lp_frame, reduced_df, lp_metrics = solve_distance_lp(cfg)
    milp_frame, trip_frame, milp_metrics = solve_vehicle_milp(cfg)
    freshness = freshness_sensitivity(x, cfg)
    wastage = wastage_sensitivity(cfg)

    export_results(
        args.output_dir,
        cfg,
        lp_frame,
        reduced_df,
        lp_metrics,
        milp_frame,
        trip_frame,
        milp_metrics,
        freshness,
        wastage,
        excel=not args.skip_excel,
    )

    print(f"\n{TITLE}\nAuthor: {__author__}\n" + "=" * len(TITLE))
    print("\nDistance-minimising LP allocation (lakh fish):")
    print(lp_frame.round(3).to_string())
    print("\nLP reduced costs (km per lakh fish; >= 0 confirms optimality):")
    print(reduced_df.round(3).to_string())
    print("\nDistance LP metrics:")
    for key, value in lp_metrics.items():
        print(f"  {key}: {value:,.4f}")
    print("\nIllustrative vehicle MILP metrics:")
    for key, value in milp_metrics.items():
        print(f"  {key}: {value:,.4f}")
    print(
        "\nImportant: route distances and vehicle assumptions are editable "
        "planning inputs. Freshness-life consumption is not a physical "
        "spoilage percentage."
    )
    print(f"\nFiles saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
