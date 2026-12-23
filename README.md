# Freshwater Fish Transportation — Tamil Nadu Case Study

**Author:** Ihsaan Want

A reproducible Python implementation of a freshwater-fish transportation case study. The repository contains a distance-minimising transportation linear programme (LP) with MODI reduced costs, an integer vehicle-trip planning mixed-integer linear programme (MILP), and sensitivity analyses for travel time, temperature-related freshness exposure, and hypothetical wastage.

## Case-study context

The case concerns highly perishable freshwater fish caught in the Nagapattinam and Thiruvarur districts of Tamil Nadu. It considers the relationship between distance, vehicle speed, travel time and spoilage, and frames distribution as a multi-objective transportation problem. The stated objectives are to minimise total distance, transportation time and spoilage. The case describes the use of LINGO to obtain an optimal compromise solution.

Each fish weighs 1 kg.

### Original case data

| Supplier | Supply (lakh fish) |
|---|---:|
| Sigar | 7 |
| Thiruvarur | 5 |
| Velankanni | 4 |
| **Total** | **16** |

| Destination | Demand (lakh fish) |
|---|---:|
| Kumbakonam | 3 |
| Tanjore | 4 |
| Sirkali | 6 |
| **Total** | **13** |

The original transportation rate is **₹0.015 per fish per kilometre**.

Total supply exceeds total demand by 3 lakh fish. The LP therefore adds a **dummy destination** with demand of 3 lakh fish and zero transportation distance/cost to balance the model. This is a mathematical device for representing surplus supply, not a real market.

## Models and analysis

### 1. Distance-minimising transportation LP

The objective is to minimise total fish-kilometres:

\[
\min \sum_i\sum_j x_{ij}d_{ij}
\]

where \(x_{ij}\) is the quantity shipped from supplier \(i\) to destination \(j\), and \(d_{ij}\) is the route distance.

The model imposes supply and demand equality constraints and non-negative shipment quantities, solved using SciPy's HiGHS-backed `linprog` solver. It also extracts **MODI dual potentials and reduced costs** (shifted so \(u_0 = 0\)) to verify optimality (`>= 0` on all routes, `0` on active routes), and reports average distance per delivered fish, cost per kg, and break-even wastage percentage.

The original case cost is calculated as:

\[
\text{Cost} = \text{lakh-fish-km} \times 100{,}000 \times ₹0.015
\]

### 2. Integer vehicle-trip planning MILP

A separate MILP selects route quantities and integer van trips, subject to vehicle payload capacity. Its illustrative assumptions are:

- Van payload: 1,000 kg.
- Vehicle rate: ₹30 per kilometre.
- Return-distance factor: 1.0 by default (one-way charge; set to 2.0 for round trip).

These are editable modelling assumptions, not facts supplied by the original case or verified transporter quotations. This MILP minimises estimated vehicle operating cost, so its allocation may differ from the distance-minimising LP. The two models solve different objectives.

### 3. Travel-time and freshness-life sensitivity

The script evaluates speeds of 50, 60 and 70 km/h and temperatures of 0°C, 5°C, 10°C and 15°C. It reports weighted average journey hours, longest journey hours, time reduction versus the base speed, and the relative spoilage-rate relationship:

\[
RRS(T) = (0.1T + 1)^2
\]

This relationship produces a **relative rate multiplier referenced to 0°C**, not a percentage of fish spoiled. The script combines this multiplier with route travel time to calculate a weighted freshness-life-consumption proxy, using an editable 10-day reference shelf-life assumption.

This proxy is for scenario comparison only. It is not a validated prediction of physical spoilage. Fish quality also depends on species, initial freshness, temperature history, icing/refrigeration, handling, packaging, hygiene and total elapsed time.

### 4. Hypothetical wastage and revenue-at-risk sensitivity

The script estimates wasted quantity, remaining saleable quantity, and revenue at risk under assumed wastage rates of 0.5%, 1% and 2%, using an illustrative selling price of ₹200/kg. It also reports break-even wastage percentages against gross sales for both the LP and MILP cost totals. These figures are scenario assumptions, not observed wastage rates, industry standards or forecasts.

### 5. Academic case questions

The generated workbook includes written responses to:

1. Key considerations when formulating a transportation problem for fish distribution in Tamil Nadu.
2. How transportation methods affect the marketing of agricultural products such as fish.

## Route-distance matrix

The current distance matrix is a provisional planning input:

| Supplier | Kumbakonam | Tanjore | Sirkali |
|---|---:|---:|---:|
| Sigar | 51 km | 71 km | 72 km |
| Thiruvarur | 40 km | 60 km | 61 km |
| Velankanni | 75 km | 92 km | 74 km |

These values are **not claimed to be verified live Google Maps distances**. Replace them with verified route distances before operational use or publication as empirical findings.

## Installation

Python 3.10 or later is recommended.

```bash
git clone https://github.com/<your-username>/freshwater-fish-transportation.git
cd freshwater-fish-transportation

python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the analysis

```bash
python fish_transportation.py
```

Choose an output directory:

```bash
python fish_transportation.py --output-dir analysis_outputs
```

Skip Excel workbook generation:

```bash
python fish_transportation.py --skip-excel
```

## Run tests

```bash
pip install pytest
pytest -v
```

## Generated outputs

The script creates a `results/` directory containing:

| File | Purpose |
|---|---|
| `fish_transportation_analysis.xlsx` | Multi-sheet workbook containing inputs, allocations, reduced costs, model results, sensitivity analyses and academic answers |
| `distance_lp_allocation.csv` | Distance-minimising LP allocation |
| `lp_reduced_costs.csv` | MODI reduced costs (km per lakh fish) confirming LP optimality |
| `vehicle_milp_allocation.csv` | Vehicle-cost MILP allocation |
| `vehicle_trip_plan.csv` | Route-level vehicle trips, loaded/billed km and estimated trip costs |
| `freshness_sensitivity.csv` | Speed, journey-time and temperature freshness-life sensitivity |
| `wastage_sensitivity.csv` | Hypothetical wastage, remaining saleable quantity and revenue-at-risk scenarios |
| `model_summary.json` | Key metrics in JSON format |

## Assumptions and limitations

1. Original case inputs are distinguished from additional modelling assumptions.
2. Route distances are provisional and should be verified.
3. The original case's ₹0.015 per-fish-kilometre rate is used only in the distance LP.
4. Van capacity, van rate, return-distance factor, selling price and reference shelf life are illustrative and editable via `CaseConfig` in `fish_transportation.py`.
5. The available case description does not provide an empirical speed-to-spoilage percentage table.
6. The relative spoilage-rate formula is a multiplier, not a physical spoilage percentage.
7. The freshness-life calculation is a comparative proxy, not a measured or validated spoilage prediction.
8. Wastage and revenue-at-risk outputs are hypothetical scenarios.
9. The LP and MILP optimise different objectives and should not be presented as directly equivalent solutions.

## Repository structure

```text
freshwater-fish-transportation/
├── .github/workflows/ci.yml
├── tests/
│   └── test_fish_transportation.py
├── fish_transportation.py
├── LICENSE
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies

- Python
- NumPy
- pandas
- SciPy optimisation (`linprog` and `milp`)
- HiGHS
- openpyxl
- pytest

## References

1. Hitchcock, F. L. (1941). The Distribution of a Product from Several Sources to Numerous Localities. *Journal of Mathematics and Physics*, 20, 224–230.
2. Ratkowsky, D. A., Olley, J., McMeekin, T. A., & Ball, A. (1982). Relationship between temperature and growth rate of bacterial cultures. *Journal of Bacteriology*, 149(1), 1–5.
3. Huss, H. H. (1995). *Quality and quality changes in fresh fish*. FAO Fisheries Technical Paper No. 348. Rome: Food and Agriculture Organization of the United Nations. ISBN 92-5-103507-5.
4. Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10(1), 119–142. DOI: [10.1007/s12532-017-0130-5](https://doi.org/10.1007/s12532-017-0130-5).
5. Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
6. Case-study data source: *Transportation of Fresh Water Fishes: A Case Study Using Multi-Objective Transportation Problem* (Nagapattinam and Thiruvarur districts, Tamil Nadu). Cite the original academic publication separately using its full bibliographic details.

## How to cite this implementation

```bibtex
@software{want2026freshwater_fish_transportation,
  author = {Want, Ihsaan},
  title  = {Freshwater Fish Transportation --- Tamil Nadu Case Study},
  year   = {2026},
  note   = {Reproducible Python LP, MODI reduced-cost, and vehicle-trip MILP implementation}
}
```

## Attribution

This repository is an independent Python implementation by **Ihsaan Want** of the case-study formulation described above. Cite the original academic publication separately in any paper or report using its full bibliographic details. This repository is not the original research article.

## License

MIT License. See [LICENSE](LICENSE).

## Disclaimer

For academic demonstration and scenario analysis only. This project is not a live logistics quotation, food-safety assessment or validated fish-spoilage prediction system.
