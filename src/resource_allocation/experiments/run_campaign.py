#!/usr/bin/env python3
"""
Runs one experiment: every seed in the hardcoded list, every strategy (or the ones named with --strategies).

The strategies are fixed (see STRATEGY_CONFIGS below). Two use an LLM (Rule-Swap, Agent) and
the rest are non-LLM policies. Results go to <output-dir>/<experiment>/seed_<N>/<strategy>/.

A seed x strategy is skipped if its metadata JSON has "status": "completed", so an interrupted
campaign can be restarted without losing work. CUDA errors are retried up to MAX_RETRIES times
before the strategy is recorded as failed.

To run the whole campaign across all experiments, use replicate.sh rather than calling this
module directly.

Usage:
    python -m resource_allocation.experiments.run_campaign \\
        --experiment Magnets-MAIN --output-dir results_magnets_v3
    python -m resource_allocation.experiments.run_campaign \\
        --experiment Magnets-DUAL --seeds 11228 13596 --strategies qEHVI Random --output-dir results_magnets_v3
    python -m resource_allocation.experiments.run_campaign \\
        --experiment MP-D_MAIN --output-dir results_mpd_v3 --dry-run
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

load_dotenv()

from resource_allocation.llm_client import from_env as llm_from_env

from resource_allocation.design_space import DesignSpace
from resource_allocation.batched_runs import (
    run_bo_experiment,
    compute_normalization_params,
    generate_shared_initialization,
    cleanup_memory,
)
from resource_allocation.agent_manager import BOAgent, ResourceEvent
from resource_allocation.acq_ucb import EXPLORE_ARMS
from resource_allocation.agent_policy import AgentDecisionMaker
from resource_allocation.qehvi_first_policy import QEHVIFirstDecisionMaker
from resource_allocation.fixed_policy import (
    DepletionQEHVIPolicy,
    FixedExploitPolicy,
    FixedMixedPolicy,
    ForcedAtPolicy,
    GPHedgePolicy,
    JESOnlyPolicy,
    Random75Policy,
    ReplayPolicy,
    ExploitFirstPolicy,
    RandomPolicy,
    RuleBasedPolicy,
)
from resource_allocation.oracle_metrics import OracleMetrics
from resource_allocation.truth_interface import TruthModelEvaluator
from resource_allocation.stock import initial_stocks

DTYPE       = torch.double
MAX_RETRIES = 3

STRATEGY_CONFIGS = [
    {"type": "qEHVI",              "name": "qEHVI"},
    {"type": "jes_only",           "name": "JES-only"},
    {"type": "jes_only",           "name": "IVR-only"},
    {"type": "random",             "name": "Random-50pct-IVR"},
    {"type": "random_75",          "name": "Random-75pct-IVR"},
    {"type": "random_25",          "name": "Random-25pct-IVR"},
    {"type": "fixed_mixed",        "name": "Fixed-Mixed"},
    {"type": "rule_based",         "name": "Rule-Based"},
    {"type": "random",             "name": "Random"},
    {"type": "random_75",          "name": "Random-75pct-JES"},
    {"type": "random_25",          "name": "Random-25pct-JES"},
    {"type": "gp_hedge",           "name": "GP-Hedge"},
    {"type": "qehvi_first",        "name": "Rule-Swap"},
    {"type": "agent",              "name": "Agentic-RA"},
    {"type": "agent_plan",         "name": "Agentic-RA-Plan"},
    {"type": "qehvi_depletion",    "name": "qEHVI-depletion"},  # needs --stock-level
    # Controls for Rule-Based: the same low exploration share at random times, and Rule-Based's own
    # schedule taken from the next seed's run (same count and rough timing, not this run's state).
    {"type": "random_25",          "name": "Random-12pct-IVR", "p": 0.12},
    {"type": "replay",             "name": "Rule-Based-replay", "source": "Rule-Based"},
    {"type": "exploit_first",      "name": "Exploit-First"},  # Fixed-Mixed in reverse: does the order matter?
]
LLM_TYPES = {"qehvi_first", "agent", "agent_plan"}

# Canonical seeds per experiment — same values as the original runs, hardcoded here
# so there is no implicit dependency on results_original/ or any prior results directory.
SEEDS = {
    "Magnets-MAIN":   [282, 1089, 4029, 6485, 7447, 10274, 14745, 14987, 15659, 16295,
                       17003, 30712, 38731, 39199, 40379, 40512, 41444, 47385, 52926, 55595,
                       66301, 66535, 83276, 90511, 93171],
    "Magnets-BUDGET": [341, 6484, 12552, 16706, 22071, 22329, 22980, 23560, 24851, 33709,
                       33924, 41739, 49429, 53758, 54662, 58215, 62407, 65210, 70141, 71862,
                       83179, 86834, 94128, 98219, 99972],
    "Magnets-DUAL":   [11228, 13596, 14882, 19259, 20304, 23904, 30244, 35135, 38277, 38559,
                       40018, 43298, 43796, 45255, 55001, 58217, 58529, 66315, 70674, 71520,
                       74598, 79434, 92591, 93573, 95736],
    "MP-D_MAIN":      [2024, 3741, 6788, 7138, 10918, 19495, 22328, 29842, 31179, 31634,
                       35317, 44221, 47582, 51962, 55083, 57729, 63124, 63801, 74270, 83073,
                       87404, 89217, 92298, 93411, 98635],
    "MP-D_BUDGET":    [3935, 4951, 5124, 7706, 7760, 16281, 16867, 18716, 25109, 29644,
                       31035, 38267, 42605, 46766, 63916, 63993, 64702, 70278, 73119, 74704,
                       76627, 78243, 81034, 83316, 87031],
    "MP-D_DUAL":      [3918, 6754, 12119, 12650, 21497, 25748, 30733, 35415, 36628, 43818,
                       44243, 49262, 56772, 60129, 65239, 74080, 79073, 79834, 79898, 81820,
                       86638, 87347, 89730, 94847, 97032],
    "SYN-EASY_MAIN":  list(range(101, 126)),
    "SYN-HARD_MAIN":  list(range(201, 226)),
    "SYN-HARD_BUDGET": list(range(301, 326)) + [391, 392, 393],  # 39x: prompt-development seeds
    "SYN-PEAKS_MAIN":  list(range(401, 426)),
}


# ============================================================================
# Experiment configs
# ============================================================================

from resource_allocation.experiments import config

# output_base_dir is overridden at runtime via --output-dir
EXPERIMENTS = {
    name: {**cfg, "create_vis": False, "create_gif": False}
    for name, cfg in config.EXPERIMENTS.items()
}


# ============================================================================
# Helpers
# ============================================================================

def is_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "cuda" in msg
        or "illegal memory" in msg
        or "device-side assert" in msg
        or "cudaerror" in msg
    )


def is_strategy_complete(seed_dir: str, sname: str) -> bool:
    """Return True if this seed×strategy's metadata JSON records a completed run."""
    meta_path = os.path.join(seed_dir, sname, f"{sname}_metadata.json")
    if not os.path.exists(meta_path):
        return False
    with open(meta_path) as f:
        return json.load(f).get("status") == "completed"


# ============================================================================
# Strategy factory
# ============================================================================

def build_strategy(strategy_config: dict, cfg: dict, agent_log_dir: str, seed: int):
    stype = strategy_config["type"]

    if stype == "qehvi_first":
        dm = QEHVIFirstDecisionMaker(
            llm=llm_from_env(log_path=os.path.join(agent_log_dir, "llm_provider.jsonl")),
            problem_description=cfg["problem_description"],
            objective_names=cfg["objective_names"],
            log_dir=agent_log_dir,
        )
    elif stype in ("agent", "agent_plan"):
        dm = AgentDecisionMaker(
            client=llm_from_env(log_path=os.path.join(agent_log_dir, "llm_provider.jsonl")),
            log_dir=agent_log_dir,
            problem_description=cfg["problem_text"] if cfg.get("agent_mode") == "split" else cfg["problem_description"],
            objective_names=cfg["objective_names"],
            prompt_file="agent_plan_system.md" if stype == "agent_plan" else cfg.get("agent_prompt") or (
                "agent_split.md" if cfg.get("agent_mode") == "split" else "agent_system.md"),
            plan_mode=(stype == "agent_plan"),
            mode=cfg.get("agent_mode", "menu"),
            explore_acq=cfg.get("explore_acq", "jes"),
            seed=seed,
        )
    elif stype == "fixed_mixed":
        dm = FixedMixedPolicy()
    elif stype == "exploit_first":
        dm = ExploitFirstPolicy()
    elif stype == "rule_based":
        dm = RuleBasedPolicy()
    elif stype == "random":
        dm = RandomPolicy(seed=seed)
    elif stype == "random_75":
        dm = Random75Policy(seed=seed)
    elif stype == "random_25":
        dm = Random75Policy(seed=seed, p_explore=strategy_config.get("p", 0.25))
    elif stype == "seq":
        dm = ReplayPolicy(strategy_config["seq"], source="fixed sequence")
    elif stype == "replay":
        # Donor: the next canonical seed of this experiment; its saved run of `source` must already exist.
        seeds = SEEDS[cfg["name"]]
        donor = seeds[(seeds.index(seed) + 1) % len(seeds)]
        src = strategy_config["source"]
        path = os.path.join(os.getenv("REPLAY_ROOT", "results/v4"), cfg["name"], f"seed_{donor}", src, f"{src}_convergence.csv")
        conv = pd.read_csv(path)
        dm = ReplayPolicy(conv.loc[conv.iteration >= 1, "selected_n_exp"].dropna().astype(int).tolist(),
                          source=f"{src} seed {donor}")
    elif stype == "gp_hedge":
        dm = GPHedgePolicy(seed=seed)
    elif stype == "jes_only":
        dm = JESOnlyPolicy()
    elif stype == "qEHVI":
        dm = FixedExploitPolicy()
    elif stype == "qehvi_depletion":
        dm = DepletionQEHVIPolicy()
    else:
        raise ValueError(f"Unknown strategy type: {stype}")
    if "force" in strategy_config:
        dm = ForcedAtPolicy(dm, *strategy_config["force"])

    agent = BOAgent(
        decision_maker=dm,
        log_dir=agent_log_dir,
        problem_description=cfg["problem_description"],
        objective_names=cfg["objective_names"],
    )
    return agent, dm, stype


# ============================================================================
# Main runner
# ============================================================================

def run_experiment(cfg: dict, output_base: str, strategies: list, dry_run: bool = False, seed_filter=None):
    exp_name   = cfg["name"]
    output_dir = os.path.join(output_base, exp_name)

    if not dry_run and any(s["type"] in LLM_TYPES for s in strategies) and os.getenv("OPENAI_API_KEY") is None:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    if exp_name not in SEEDS:
        raise ValueError(f"No hardcoded seeds for experiment '{exp_name}'. "
                         f"Available: {list(SEEDS.keys())}")

    seeds = list(SEEDS[exp_name])
    if seed_filter:
        seed_set = set(seed_filter)
        seeds = [s for s in seeds if s in seed_set]
        missing = seed_set - set(SEEDS[exp_name])
        if missing:
            print(f"Warning: requested seeds not in canonical list for {exp_name}: {missing}")
        if not seeds:
            raise ValueError(f"None of the requested seeds {seed_filter} found in {exp_name}")

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {exp_name}")
    print(f"Device:     {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"Seeds ({len(seeds)}): {seeds}")
    print(f"Strategies: {[s['name'] for s in strategies]}")
    print(f"Iterations: {cfg['iters']}")
    print(f"Output:     {output_dir}")
    print(f"{'='*70}")

    if dry_run:
        print("\nDRY RUN — not executing.")
        return

    # ---- Shared setup -------------------------------------------------------
    np.random.seed(cfg["setup_seed"])
    torch.manual_seed(cfg["setup_seed"])

    design_space = DesignSpace(
        components=cfg["components"],
        step=cfg["step"],
        seed=cfg["setup_seed"],
        groups=cfg.get("groups"),
    )
    bounds_t = torch.tensor(design_space.get_bounds(), dtype=DTYPE)
    print(f"\nDesign space: {len(design_space.space)} compositions")

    stocks = None
    if cfg.get("stock_level") is not None:
        base = config.EXPERIMENTS.get(exp_name, config._SYN_BASE)  # the problem's own iteration count, not an --iters override
        n_total = base["init_n"] + base["iters"] * base["total_batch_size"]
        stocks = initial_stocks(design_space.space, design_space.labels, cfg["stock_level"], n_total)
        print(f"Stocks (level {cfg['stock_level']}, {n_total} samples of 10 g): " + ", ".join(f"{e} {v:.1f} g" for e, v in stocks.items()))

    normalization_params = compute_normalization_params(
        design_space=design_space,
        model_path=cfg["model_path"],
        x_scaler_path=cfg["x_scaler_path"],
        y_scaler_path=cfg["y_scaler_path"],
        postprocess_fn=cfg["postprocess_fn"],
        n_samples=100,
        objective_names=cfg["objective_names"],
    )

    print("[RefPoint] Evaluating full design space for reference point...")
    ev = TruthModelEvaluator(
        model_path=cfg["model_path"],
        x_scaler_path=cfg["x_scaler_path"],
        y_scaler_path=cfg["y_scaler_path"],
        postprocess_outputs=cfg["postprocess_fn"],
        normalize_outputs=False,
    )
    Y_full = ev.evaluate(design_space.space).y
    fixed_ref = np.min(Y_full, axis=0) - cfg["ref_point_margin"]
    print(f"[RefPoint] {fixed_ref}")

    # ---- Oracle test set (full space if small, otherwise a Sobol sample) ----
    X_test = design_space.space if len(design_space.space) <= 20000 else design_space.sample(5000, method="sobol", seed=cfg["setup_seed"])
    if X_test is design_space.space:
        Y_test_raw = Y_full
    else:
        Y_test_raw = ev.evaluate(X_test).y
    ev.cleanup()
    del ev
    Y_test_norm = (Y_test_raw - normalization_params["mean"]) / normalization_params["std"]
    oracle = OracleMetrics(X_test, Y_test_raw, Y_test_norm, fixed_ref, X_pool=design_space.space, Y_pool=Y_full)

    # ---- Per-seed loop ------------------------------------------------------
    failed_log = []

    for seed_idx, seed in enumerate(seeds):
        print(f"\n{'#'*70}")
        print(f"SEED {seed_idx+1}/{len(seeds)}: {seed}")
        print(f"{'#'*70}")

        seed_dir = os.path.join(output_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)

        X0, Y0_raw, Y0_norm = generate_shared_initialization(
            design_space=design_space,
            model_path=cfg["model_path"],
            x_scaler_path=cfg["x_scaler_path"],
            y_scaler_path=cfg["y_scaler_path"],
            postprocess_fn=cfg["postprocess_fn"],
            normalization_params=normalization_params,
            n_init=cfg["init_n"],
            seed=seed,
        )
        events = cfg["events_fn"](cfg) if cfg["events_fn"] is not None else None

        for strategy_config in strategies:
            sname = strategy_config["name"]

            if is_strategy_complete(seed_dir, sname):
                print(f"\n  [skip] {sname} — metadata already marked completed")
                sys.stdout.flush()
                continue

            print(f"\n  [run]  {sname}...")
            sys.stdout.flush()

            agent_log_dir = os.path.join(seed_dir, sname, "agent_logs")
            os.makedirs(agent_log_dir, exist_ok=True)

            success    = False
            last_error = None

            for attempt in range(MAX_RETRIES + 1):
                agent, dm = None, None
                try:
                    agent, dm, stype = build_strategy(strategy_config, cfg, agent_log_dir, seed)

                    run_bo_experiment(
                        experiment_name=sname,
                        strategy=agent,
                        output_dir=seed_dir,
                        model_path=cfg["model_path"],
                        x_scaler_path=cfg["x_scaler_path"],
                        y_scaler_path=cfg["y_scaler_path"],
                        postprocess_fn=cfg["postprocess_fn"],
                        score_fn=cfg["score_fn"],
                        design_space=design_space,
                        bounds=bounds_t,
                        X0_init=X0,
                        Y0_init_raw=Y0_raw,
                        Y0_init_normalized=Y0_norm,
                        normalization_params=normalization_params,
                        n_iterations=cfg["iters"],
                        mc_samples=cfg["mc_samples"],
                        total_batch_size=cfg["total_batch_size"],
                        pool_subsample=cfg["pool_subsample"],
                        total_budget=cfg["total_budget"],
                        total_time=cfg["total_time"],
                        cost_per_point=cfg["cost_per_point"],
                        time_per_iteration=cfg["time_per_iteration"],
                        objective_names=cfg["objective_names"],
                        objective_display_names=cfg["objective_display"],
                        score_name=cfg["score_name"],
                        seed=seed,
                        create_visualization=False,
                        create_gif=False,
                        events=events,
                        pass_uncertainty_to_agent=False,
                        fixed_reference_point=fixed_ref,
                        oracle_metrics=oracle,
                        explore_acq=cfg.get("explore_acq", "jes"),
                        ucb_beta=cfg.get("ucb_beta", 2.0),
                        resume=cfg.get("resume", False),
                        stocks=stocks,
                        stock_level=cfg.get("stock_level"),
                    )

                    success = True
                    break

                except RuntimeError as e:
                    last_error = e
                    agent, dm = None, None  # release refs; finally block checks None
                    cleanup_memory()

                    if is_cuda_error(e) and attempt < MAX_RETRIES:
                        wait = 5 * (attempt + 1)
                        print(
                            f"  [CUDA error] attempt {attempt+1}/{MAX_RETRIES+1} "
                            f"— retrying in {wait}s\n  Error: {e}"
                        )
                        sys.stdout.flush()
                        time.sleep(wait)
                    else:
                        break

                except Exception as e:
                    last_error = e
                    agent, dm = None, None  # release refs; finally block checks None
                    cleanup_memory()
                    break

                finally:
                    if agent is not None:
                        del agent
                    if dm is not None:
                        del dm

            if success:
                cleanup_memory()
                print(f"  Done: {sname}")
            else:
                cleanup_memory()
                err_type = type(last_error).__name__ if last_error else "unknown"
                msg = (
                    f"seed={seed} exp={exp_name} strategy={sname} "
                    f"attempts={min(attempt+1, MAX_RETRIES+1)} "
                    f"error={err_type}: {last_error}"
                )
                print(f"  !! FAILED: {msg}")
                failed_log.append(msg)

        print(f"\nCompleted seed {seed_idx+1}/{len(seeds)}: {seed}")

    # ---- Write failure log --------------------------------------------------
    if failed_log:
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, "failed_strategies.log")
        with open(log_path, "a") as fh:
            fh.write("\n".join(failed_log) + "\n")
        print(f"\n!! {len(failed_log)} failure(s) logged to {log_path}")
        for m in failed_log:
            print(f"   {m}")
        raise SystemExit(1)
    else:
        print("\nNo failures.")

    print(f"\n{'='*70}")
    print(f"EXPERIMENT COMPLETE: {exp_name}")
    print(f"Output: {output_dir}")
    print(f"{'='*70}\n")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Which experiment to run: " + ", ".join(EXPERIMENTS) + ", or BENCH-<draw> (held-out benchmark)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        metavar="DIR",
        help="Base directory for results (e.g. results_magnets_v3). "
             "Results land in DIR/<experiment>/seed_<N>/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print seed/strategy plan without running",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        metavar="SEED",
        help="Run only these specific seeds (must be in the hardcoded list for this experiment)",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        metavar="NAME",
        # also accepts "<name>_t<iteration>_opt<option>": that strategy with the option forced at one iteration
        help="Run only these strategies (default: all)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        metavar="N",
        help="Override the number of BO iterations (default: the experiment's iters)",
    )
    parser.add_argument(
        "--explore-acq",
        choices=list(EXPLORE_ARMS),
        default="jes",
        help="Exploration arm: jes (default), maxvar, varred (integrated variance reduction), farpoint (maximin) or ucb (scalarized UCB)",
    )
    parser.add_argument("--ucb-beta", type=float, default=2.0, help="sigma multiplier for the ucb arm")
    parser.add_argument("--agent-prompt", metavar="FILE", help="system prompt file for Agentic-RA (name inside prompts/ or a path), default agent_system.md")
    parser.add_argument("--agent-mode", choices=["menu", "split"], default="menu",
                        help="Agentic-RA prompt and commit format: menu (numbered option rows, free note; the format of all "
                             "runs before 2026-12-09) or split (rows by number of exploration points in random order, predicted "
                             "HV gain and pool NLPD change per row, commit n_explore, stored prediction instead of the note)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted seed x strategy from its partial evaluations.csv instead of starting over",
    )
    parser.add_argument("--stock-level", type=float, default=None, metavar="X",
                        help="finite element stocks: stock_e = X * (init_n + iters * q) * pool-mean grams of e per 10 g sample (default: no stocks)")
    cli = parser.parse_args()

    output_base = os.path.abspath(cli.output_dir)

    if cli.experiment.startswith("BENCH-"):  # held-out benchmark draw, see resource_allocation/bench.py
        from resource_allocation.bench import bench_config
        from resource_allocation.experiments.config import _SYN_BASE
        cfg = bench_config(int(cli.experiment.split("-", 1)[1]), _SYN_BASE)
        SEEDS[cfg["name"]] = [cfg["init_seed"]]
        if cli.stock_level is None:
            cli.stock_level = cfg["bench_stock"]
    else:
        cfg = dict(EXPERIMENTS[cli.experiment])
    if cli.iters is not None:
        cfg["iters"] = cli.iters
    cfg["explore_acq"] = cli.explore_acq
    cfg["ucb_beta"] = cli.ucb_beta
    cfg["agent_prompt"] = cli.agent_prompt
    cfg["agent_mode"] = cli.agent_mode
    cfg["resume"] = cli.resume
    cfg["stock_level"] = cli.stock_level
    strategies = [s for s in STRATEGY_CONFIGS if cli.strategies is None or s["name"] in cli.strategies]
    if cli.strategies is None and cli.stock_level is None:
        strategies = [s for s in strategies if s["type"] != "qehvi_depletion"]
    by_name = {s["name"]: s for s in STRATEGY_CONFIGS}
    for name in cli.strategies or []:
        if re.fullmatch(r"Seq-[0-2]+", name):  # decision-tree branch: these IVR counts, then all qEHVI
            strategies.append({"type": "seq", "name": name, "seq": [int(c) for c in name[4:]]}); continue
        m = re.fullmatch(r"(.+)_t(\d+)_opt(\d+)", name)
        if m and m.group(1) in by_name:
            strategies.append({**by_name[m.group(1)], "name": name, "force": (int(m.group(2)), int(m.group(3)))})
        elif name not in by_name:
            raise SystemExit(f"unknown strategy {name}")
    run_experiment(cfg, output_base=output_base, strategies=strategies,
                   dry_run=cli.dry_run, seed_filter=cli.seeds)
