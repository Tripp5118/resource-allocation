"""
Experiment config registry. The `EXPERIMENTS` dict is the single source of truth for
per-problem settings: ground-truth model paths, design space, BO parameters, resource
budgets, postprocess/score functions, and event schedules.

No runnable entry point of its own; `run_campaign.py` imports it.

Model paths below are relative to the repository root, so run from there (replicate.sh
changes directory for you).

Available experiments (all 100 iterations, 2 points per iteration, 25 seeds):
    MP-D_MAIN       Melting Point / Density, no events
    MP-D_BUDGET     same + budget cut at iteration 36
    MP-D_DUAL       same + time (iteration 11) and budget (iteration 16) events
    Magnets-MAIN    Permanent magnets, no events
    Magnets-BUDGET  same + budget cut at iteration 43
    Magnets-DUAL    same + time (iteration 31) and budget (iteration 43) events
    SYN-EASY_MAIN   Synthetic two-objective function on the MP-D composition grid, easy level
    SYN-HARD_MAIN   same, hard level (extra bumps and a needle)
    SYN-HARD_BUDGET same as SYN-HARD_MAIN + the MP-D_BUDGET budget cut
"""

import numpy as np

from resource_allocation.agent_manager import ResourceEvent
from resource_allocation.design_space import DesignSpace
from resource_allocation.synthetic import SimplexBumps


# ============================================================================
# POSTPROCESS / SCORE FUNCTIONS
# ============================================================================

def postprocess_mpd(preds_raw: np.ndarray) -> np.ndarray:
    mp = preds_raw[:, 0]
    d  = -1 * np.abs(preds_raw[:, 1])
    return np.column_stack([mp, d])


def score_mpd(Y: np.ndarray) -> np.ndarray:
    return Y[:, 0] / np.abs(Y[:, 1] + 1e-12)


def postprocess_magnets(preds_raw: np.ndarray) -> np.ndarray:
    # Model columns are Ms, log10(Hc), log10(HV)
    return np.column_stack([preds_raw[:, 0], -preds_raw[:, 1], preds_raw[:, 2]])


def score_magnets(Y: np.ndarray) -> np.ndarray:
    return Y[:, 0] * Y[:, 2] / (np.abs(Y[:, 1]) + 1e-12)


# ============================================================================
# EXPERIMENT REGISTRY
# ============================================================================

INIT_N           = 5
ITERS            = 40
TOTAL_BATCH_SIZE = 2
COST_PER_POINT   = 100.0

_MPD_BASE = dict(
    # Paths
    model_path    = "ground_truth_models/TiVNbMoHfTaW-MeltingVsDensity/models/RFR_best_model.pkl",
    x_scaler_path = "ground_truth_models/TiVNbMoHfTaW-MeltingVsDensity/models/x_scaler.pkl",
    y_scaler_path = "ground_truth_models/TiVNbMoHfTaW-MeltingVsDensity/models/y_scaler.pkl",
    # Design space
    components = [
        ("Ti", 0.0,   0.35),
        ("V",  0.0,   0.50),
        ("Nb", 0.225, 0.675),
        ("Mo", 0.0,   0.125),
        ("Hf", 0.0,   0.125),
        ("Ta", 0.0,   0.45),
        ("W",  0.0,   0.125),
    ],
    groups       = None,
    step         = 0.05,
    # BO params
    init_n           = INIT_N,
    iters            = ITERS,
    mc_samples       = 256,
    pool_subsample   = 5000,
    total_batch_size = TOTAL_BATCH_SIZE,
    # Resources
    total_budget       = INIT_N * COST_PER_POINT + ITERS * TOTAL_BATCH_SIZE * COST_PER_POINT,
    total_time         = ITERS + 1,
    cost_per_point     = COST_PER_POINT,
    time_per_iteration = 1.0,
    # Agent
    # Objectives
    objective_names   = ["Melting Point (K)", "Density (g/cm3)"],
    objective_display = ["Melting Point (K)", "Density (g/cm3)"],
    score_name        = "Melting Point / Density (K cm3 g-1)",
    problem_description = (
        "Refractory High Entropy Alloy (RHEA) optimization for high melting point and low density.\n\n"
        "Objectives:\n- Minimize Density\n- Maximize Melting Point\n\n"
        "Goal: Discover a large pareto front of optimal alloys as quickly as possible.\n\n"
        "Input space: 7D compositions, [Ti, V, Nb, Mo, Hf, Ta, W]\n\n"
        "You should balance exploration and optimization given the qEHVI and JES (joint entropy "
        "search, which scores how much a point would reduce uncertainty about the Pareto front) "
        "acquisition values for each option to best reach the goal within budget and time constraints."
    ),
    # Problem text for Agentic-RA --agent-mode split: no acquisition names (the arm in use is filled in from code)
    # and no goal line (the system prompt states how the campaign is scored)
    problem_text = (
        "Refractory High Entropy Alloy (RHEA) compositions.\n\n"
        "Objectives:\n- Minimize Density\n- Maximize Melting Point\n\n"
        "Input space: 7D compositions, [Ti, V, Nb, Mo, Hf, Ta, W]"
    ),
    # Visualization
    create_vis = True,
    create_gif = True,
    # Run params
    num_seeds            = 25,
    setup_seed           = 42,
    output_base_dir      = "./results",
    ref_point_margin     = 0.1,
    # Functions
    postprocess_fn = postprocess_mpd,
    score_fn       = score_mpd,
    # Events (override per variant)
    events_fn = None,
)

_MAGNETS_BASE = dict(
    # Paths
    model_path    = "ground_truth_models/FeCoNiVMoCrCuMnCWTaNbAlTiSi-Magnets/models/RFR_best_model.pkl",
    x_scaler_path = "ground_truth_models/FeCoNiVMoCrCuMnCWTaNbAlTiSi-Magnets/models/x_scaler.pkl",
    y_scaler_path = "ground_truth_models/FeCoNiVMoCrCuMnCWTaNbAlTiSi-Magnets/models/y_scaler.pkl",
    # Design space
    components = [
        ("Fe", 0.0, 1.0),   ("Co", 0.0, 1.0),   ("Ni", 0.0, 1.0),
        ("V",  0.0, 0.05),  ("Mo", 0.0, 0.05),  ("Cr", 0.0, 0.0),
        ("Cu", 0.0, 0.0),   ("Mn", 0.0, 0.0),   ("C",  0.0, 0.05),
        ("W",  0.0, 0.0),   ("Ta", 0.0, 0.0),   ("Nb", 0.0, 0.05),
        ("Al", 0.0, 0.0),   ("Ti", 0.0, 0.05),  ("Si", 0.0, 0.05),
    ],
    groups = [
        ("majors",  ["Fe", "Co", "Ni"],                 0.90, 1.00),
        ("dopants", ["V", "Mo", "C", "Nb", "Ti", "Si"], 0.00, 0.10),
    ],
    step         = 0.02,
    # BO params
    init_n           = INIT_N,
    iters            = ITERS,
    mc_samples       = 128,
    pool_subsample   = 5000,
    total_batch_size = TOTAL_BATCH_SIZE,
    # Resources
    total_budget       = INIT_N * COST_PER_POINT + ITERS * TOTAL_BATCH_SIZE * COST_PER_POINT,
    total_time         = ITERS + 1,
    cost_per_point     = COST_PER_POINT,
    time_per_iteration = 1.0,
    # Agent
    # Objectives
    objective_names   = ["Ms", "NegLogHc", "LogHv"],
    objective_display = ["Ms (T)", "-LogHc", "LogHv"],
    score_name        = "Ms x LogHv / LogHc",
    problem_description = (
        "Multi-objective optimization campaign for permanent magnet alloys.\n"
        "Discover a broad Pareto front maximizing all objectives simultaneously.\n\n"
        "Objectives:\n"
        "- Maximize Ms (saturation magnetization)\n"
        "- Maximize NegLogHc (minimize coercivity, i.e. maximize -LogHc)\n"
        "- Maximize LogHv (hardness)\n\n"
        "Your task: balance exploiting known good regions (via qEHVI) with scouting "
        "unexplored design-space regions (via JES, joint entropy search, which scores how much "
        "a point would reduce uncertainty about the Pareto front) to find productive territory "
        "qEHVI has not yet been directed toward."
    ),
    problem_text = (
        "Permanent magnet alloy compositions.\n\n"
        "Objectives:\n"
        "- Maximize Ms (saturation magnetization)\n"
        "- Maximize NegLogHc (minimize coercivity, i.e. maximize -LogHc)\n"
        "- Maximize LogHv (hardness)"
    ),
    # Visualization
    create_vis = False,
    create_gif = False,
    # Run params
    num_seeds            = 25,
    setup_seed           = 42,
    output_base_dir      = "./results",
    ref_point_margin     = 0.1,
    # Functions
    postprocess_fn = postprocess_magnets,
    score_fn       = score_magnets,
    # Events (override per variant)
    events_fn = None,
)

_MPD_GRID = DesignSpace(components=_MPD_BASE["components"], step=0.05, seed=42).space

_PEAKS_COMPONENTS = [(f"component {i}", 0.0, 1.0) for i in range(1, 6)]
_PEAKS_GRID = DesignSpace(components=_PEAKS_COMPONENTS, step=0.05, seed=42).space

_SYN_BASE = {
    **_MPD_BASE,
    "x_scaler_path": None,
    "y_scaler_path": None,
    "postprocess_fn": lambda p: p,
    "score_fn": lambda Y: Y.sum(axis=1),
    "objective_names": ["Objective A", "Objective B"],
    "objective_display": ["Objective A", "Objective B"],
    "score_name": "A + B",
    "problem_description": (
        "Maximize two competing objectives over 7-component compositions.\n\n"
        "Objectives:\n- Maximize Objective A\n- Maximize Objective B\n\n"
        "Goal: Discover a large pareto front of optimal compositions as quickly as possible.\n\n"
        "You should balance exploration and optimization given the qEHVI and JES (joint entropy "
        "search, which scores how much a point would reduce uncertainty about the Pareto front) "
        "acquisition values for each option to best reach the goal within budget and time constraints."
    ),
    "problem_text": (
        "Two competing objectives over 7-component compositions.\n\n"
        "Objectives:\n- Maximize Objective A\n- Maximize Objective B"
    ),
}


def _budget_events(cfg):
    remaining = 10 * cfg["total_batch_size"] * cfg["cost_per_point"]
    return [ResourceEvent(
        iteration=15,
        event_type="budget_change",
        description=f"Budget cut at iteration 15: only 10 iterations remain (${remaining:.0f})",
        modifier=lambda b, v=remaining: v,
    )]

def _dual_events(cfg):
    budget_remaining = 8 * cfg["total_batch_size"] * cfg["cost_per_point"]
    return [
        ResourceEvent(
            iteration=11,
            event_type="time_change",
            description="Time cut at iteration 11: only 17 iterations remain",
            modifier=lambda t, v=17.0: v,
        ),
        ResourceEvent(
            iteration=16,
            event_type="budget_change",
            description=f"Budget cut at iteration 16: only 8 iterations remain (${budget_remaining:.0f})",
            modifier=lambda b, v=budget_remaining: v,
        ),
    ]


EXPERIMENTS = {
    "MP-D_MAIN":       {**_MPD_BASE,     "name": "MP-D_MAIN",       "events_fn": None},
    "MP-D_BUDGET":     {**_MPD_BASE,     "name": "MP-D_BUDGET",     "events_fn": _budget_events},
    "MP-D_DUAL":       {**_MPD_BASE,     "name": "MP-D_DUAL",       "events_fn": _dual_events},
    "Magnets-MAIN":    {**_MAGNETS_BASE, "name": "Magnets-MAIN",    "events_fn": None},
    "Magnets-BUDGET":  {**_MAGNETS_BASE, "name": "Magnets-BUDGET",  "events_fn": _budget_events},
    "Magnets-DUAL":    {**_MAGNETS_BASE, "name": "Magnets-DUAL",    "events_fn": _dual_events},
    "SYN-EASY_MAIN":   {**_SYN_BASE,     "name": "SYN-EASY_MAIN",   "model_path": SimplexBumps("easy", _MPD_GRID), "events_fn": None},
    "SYN-HARD_MAIN":   {**_SYN_BASE,     "name": "SYN-HARD_MAIN",   "model_path": SimplexBumps("hard", _MPD_GRID), "events_fn": None},
    "SYN-HARD_BUDGET": {**_SYN_BASE,     "name": "SYN-HARD_BUDGET", "model_path": SimplexBumps("hard", _MPD_GRID), "events_fn": _budget_events},
    # Five neutral components over the whole simplex: a different design space from MP-D's bounded slice.
    "SYN-PEAKS_MAIN":  {**_SYN_BASE,     "name": "SYN-PEAKS_MAIN",  "components": _PEAKS_COMPONENTS,
                        "model_path": SimplexBumps("peaks", _PEAKS_GRID), "events_fn": None,
                        "problem_description": _SYN_BASE["problem_description"].replace("7-component", "5-component")},
}

for _name, _cfg in EXPERIMENTS.items():
    assert _cfg["total_budget"] >= _cfg["init_n"] * _cfg["cost_per_point"] + _cfg["iters"] * _cfg["total_batch_size"] * _cfg["cost_per_point"], _name
    assert _cfg["total_time"] >= _cfg["iters"] + 1, _name
