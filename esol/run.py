"""Run a plan: every listed (model, params) on every split type and seed, in parallel.

Plan JSON:
  {"experiment": "baseline",
   "split_types": ["random", "scaffold"],
   "seeds": [0, 1, 2],
   "runs": [{"model": "gcn", "params": {"hidden": 128}}, ...]}

Usage:  python -m esol.run configs/baseline.json --jobs 6
Finished runs are skipped, so an interrupted plan can simply be restarted.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from esol.splits import SEEDS, SPLIT_TYPES
from esol.train import RUNS_DIR, train


def load_plan(path: str | Path) -> dict:
    path = Path(path)
    plan = json.loads(path.read_text())
    plan.setdefault("split_types", list(SPLIT_TYPES))
    plan.setdefault("seeds", list(SEEDS))
    if not plan.get("experiment") or not plan.get("runs"):
        raise ValueError("A plan needs 'experiment' and a non-empty 'runs' list.")
    # One experiment = one plan file = one runs/ folder = one results/ folder, all with the same name.
    if path.stem != plan["experiment"]:
        raise ValueError(f"Plan file must be named configs/{plan['experiment']}.json.")
    return plan


def freeze_plan(plan: dict) -> None:
    """Keep a copy of the plan with its runs; refuse to mix a changed plan into an existing experiment."""
    folder = RUNS_DIR / plan["experiment"]
    saved = folder / "plan.json"
    if saved.exists() and json.loads(saved.read_text()) != plan:
        raise ValueError(f"Experiment {plan['experiment']!r} already exists with a different plan. "
                         "Use a new experiment name instead of changing an old one.")
    folder.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(plan, indent=2) + "\n")


def plan_jobs(plan: dict) -> list[tuple]:
    return [(run["model"], run.get("params", {}), split_type, seed, plan["experiment"])
            for run in plan["runs"] for split_type in plan["split_types"] for seed in plan["seeds"]]


def _worker(job: tuple) -> dict:
    torch.set_num_threads(1)
    return train(*job, verbose=False)


def run_plan(plan: dict, jobs: int = 1) -> list[dict]:
    freeze_plan(plan)
    work = plan_jobs(plan)
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_worker, job): job for job in work}
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"[{done}/{len(work)}] {result['model']} {result['config_id']} {result['split_id']}: "
                  f"validation RMSE {result['validation']['rmse']:.4f}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run_plan(load_plan(args.plan), args.jobs)


if __name__ == "__main__":
    main()
