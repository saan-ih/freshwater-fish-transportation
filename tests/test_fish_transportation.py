from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fish_transportation as ft


def test_default_lp_optimal_and_modi_reduced_costs():
    cfg = ft.CaseConfig()
    ft.validate_config(cfg)
    x, frame, reduced_df, metrics = ft.solve_distance_lp(cfg)

    assert np.isclose(metrics["weighted_distance_lakh_fish_km"], 816.0)
    assert np.isclose(metrics["original_case_transport_cost_inr"], 1_224_000.0)
    assert np.isclose(metrics["average_distance_km"], 816.0 / 13.0)
    assert np.isclose(metrics["surplus_lakh_fish"], 3.0)
    assert "Dummy destination (surplus)" in frame.columns

    # Optimality: all reduced costs >= 0, and active routes have reduced cost ~ 0.
    rc = reduced_df.to_numpy()
    assert np.all(rc >= -1e-6)
    assert np.allclose(rc[x > 1e-6], 0.0, atol=1e-6)


def test_balanced_case_omits_dummy_destination():
    cfg = ft.CaseConfig(supply_lakh=np.array([4.0, 5.0, 4.0]))  # sum 13 == demand 13
    ft.validate_config(cfg)
    _, frame, _, metrics = ft.solve_distance_lp(cfg)

    assert "Dummy destination (surplus)" not in frame.columns
    assert np.isclose(metrics["surplus_lakh_fish"], 0.0)


def test_zero_demand_does_not_divide_by_zero():
    cfg = ft.CaseConfig(demand_lakh=np.array([0.0, 0.0, 0.0]))
    ft.validate_config(cfg)
    x, _, _, lp_metrics = ft.solve_distance_lp(cfg)
    _, _, milp_metrics = ft.solve_vehicle_milp(cfg)
    fresh = ft.freshness_sensitivity(x, cfg)

    assert lp_metrics["average_distance_km"] == 0.0
    assert lp_metrics["original_case_cost_per_kg_inr"] == 0.0
    assert milp_metrics["vehicle_model_cost_per_kg_inr"] == 0.0
    assert (fresh["Freshness_life_consumed_proxy_pct"] == 0.0).all()


def test_vehicle_milp_and_return_factor():
    cfg1 = ft.CaseConfig(return_distance_factor=1.0)
    _, trips1, m1 = ft.solve_vehicle_milp(cfg1)
    assert m1["vehicle_model_total_trips"] == 1300
    assert np.isclose(m1["vehicle_model_total_cost_inr"], 2_448_000.0)
    assert np.isclose(trips1["Estimated_trip_cost_INR"].sum(), m1["vehicle_model_total_cost_inr"])

    cfg2 = ft.CaseConfig(return_distance_factor=2.0)
    _, _, m2 = ft.solve_vehicle_milp(cfg2)
    assert np.isclose(m2["vehicle_model_billed_km"], 2.0 * m1["vehicle_model_loaded_km"])
    assert np.isclose(m2["vehicle_model_total_cost_inr"], 2.0 * m1["vehicle_model_total_cost_inr"])


def test_freshness_rrs_and_monotonicity():
    assert np.isclose(ft.relative_spoilage_rate(0.0), 1.0)
    assert np.isclose(ft.relative_spoilage_rate(10.0), 4.0)
    assert np.isclose(ft.relative_spoilage_rate(15.0), 6.25)

    cfg = ft.CaseConfig()
    x, _, _, _ = ft.solve_distance_lp(cfg)
    df = ft.freshness_sensitivity(x, cfg)

    # At 0 C, faster speed strictly reduces freshness-life proxy.
    at_0 = df[df["Temperature_C"] == 0.0].sort_values("Speed_kmph")
    assert at_0["Freshness_life_consumed_proxy_pct"].is_monotonic_decreasing
    # At 50 km/h, higher temperature strictly increases freshness-life proxy.
    at_50 = df[df["Speed_kmph"] == 50.0].sort_values("Temperature_C")
    assert at_50["Freshness_life_consumed_proxy_pct"].is_monotonic_increasing


def test_wastage_and_break_even_arithmetic():
    cfg = ft.CaseConfig()
    _, _, _, lp_metrics = ft.solve_distance_lp(cfg)
    df = ft.wastage_sensitivity(cfg)
    row_1pct = df[np.isclose(df["Assumed_wastage_pct"], 1.0)].iloc[0]
    assert np.isclose(row_1pct["Hypothetical_wasted_quantity_kg"], 13_000.0)
    assert np.isclose(row_1pct["Hypothetical_revenue_at_risk_INR"], 2_600_000.0)
    assert np.isclose(lp_metrics["original_case_break_even_wastage_pct"], 1_224_000.0 / 260_000_000.0 * 100.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"distance_km": np.array([[1.0, 2.0]])},
        {"distance_km": np.array([[-1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])},
        {"supply_lakh": np.array([np.nan, 5.0, 4.0])},
        {"supply_lakh": np.array([1.0, 1.0, 1.0])},  # deficit vs demand 13
        {"van_capacity_kg": 0.0},
        {"return_distance_factor": 0.5},
        {"speeds_kmph": (50.0, 0.0)},
        {"wastage_rates": (0.01, 1.5)},
    ],
)
def test_validate_config_rejects_invalid_inputs(overrides):
    cfg = ft.CaseConfig(**overrides)
    with pytest.raises(ValueError):
        ft.validate_config(cfg)


def test_export_results_writes_all_outputs(tmp_path: Path):
    cfg = ft.CaseConfig()
    x, lp_frame, reduced_df, lp_metrics = ft.solve_distance_lp(cfg)
    milp_frame, trip_frame, milp_metrics = ft.solve_vehicle_milp(cfg)
    fresh = ft.freshness_sensitivity(x, cfg)
    wastage = ft.wastage_sensitivity(cfg)

    ft.export_results(
        tmp_path, cfg, lp_frame, reduced_df, lp_metrics,
        milp_frame, trip_frame, milp_metrics, fresh, wastage, excel=True,
    )

    expected = {
        "model_summary.json",
        "distance_lp_allocation.csv",
        "lp_reduced_costs.csv",
        "vehicle_milp_allocation.csv",
        "vehicle_trip_plan.csv",
        "freshness_sensitivity.csv",
        "wastage_sensitivity.csv",
        "fish_transportation_analysis.xlsx",
    }
    assert expected.issubset({p.name for p in tmp_path.iterdir()})
    summary = json.loads((tmp_path / "model_summary.json").read_text(encoding="utf-8"))
    assert summary["author"] == "Ihsaan Want"
    assert "average_distance_km" in summary
    assert "vehicle_model_billed_km" in summary

    from openpyxl import load_workbook
    wb = load_workbook(tmp_path / "fish_transportation_analysis.xlsx")
    assert wb.properties.creator == "Ihsaan Want"
    assert "References" in wb.sheetnames
