#!/usr/bin/env python3
"""Exactly one independently seeded episode per test seed; no online teacher."""
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"


def evaluate(out, arm_id, checkpoint, scenario, result):
    # Resolve imports from the suite, not from a subsequently edited workspace.
    sys.path[:0] = [str(out / "source/NASimEmu-agents"), str(out / "source/src"), str(out / "source/tools")]
    import numpy as np
    import torch
    import main
    from config import config
    from nasim_problem import NASimRRL as Problem
    from nasimemu.env import NASimEmuEnv
    from llm_teacher.goal_success import success_events
    from llm_teacher.goal_ontology import GOAL_NAMES
    from td_suite import MODELS, digest, write_json

    cfg = json.loads((out / "manifest.json").read_text())
    arm = next(a for a in cfg["arms"] if a["id"] == arm_id)
    netclass, obs, extra = MODELS[arm["model"]]
    sc = out / "source/scenarios" / (scenario + ".v2.yaml")
    saved_argv = sys.argv
    sys.argv = ["main.py", str(sc), "--eval", "--eval_split", "test", "--test_scenario", str(sc),
                "-net_class", netclass, "-observation_format", obs, "-device", "cpu", "-cpus", "1", "-batch", "1",
                "-episode_step_limit", str(cfg["episode_limit"]), "-use_a_t"]
    if arm["model"] != "pendhrl":
        sys.argv += ["-mp_iterations", "2", "-augment_with_action"]
    if cfg.get('observation_context_version'):
        sys.argv += ['--observation_context']
    try:
        args = main.get_args(Problem.make_config())
    finally:
        sys.argv = saved_argv
    config.init(args)
    Problem.make_config().update_config(config, args)
    config.aux_goal_head = False
    semantics = arm["model"] == "pendhrl" and arm["mode"] != "baseline"
    config.dhrl_goal_success = semantics
    config.dhrl_worker_goal_reward = 0.0
    config.dhrl_replay_true_switch = False
    config.dhrl_replay_recorded_stop = False
    torch.set_num_threads(1)
    net = Problem.make_net()
    net.load(str(checkpoint))
    net.eval()
    net.set_force_continue(False)
    result.parent.mkdir(parents=True, exist_ok=True)
    temp = result.with_suffix(result.suffix + ".tmp")
    with temp.open("w") as output, torch.no_grad():
        for episode_seed in range(cfg["eval_seed_start"], cfg["eval_seed_start"] + cfg["eval_episodes"]):
            main.init_seed(episode_seed)
            env = NASimEmuEnv(scenario_name=str(sc), step_limit=cfg["episode_limit"], seed=episode_seed,
                              observation_format=obs, augment_with_action=arm["model"] != "pendhrl",
                              random_init=False, training_mode=False,
                              observation_context=bool(cfg.get('observation_context_version')))
            try:
                s = env.reset(); net.reset_state()
                goal_counts = np.zeros(len(GOAL_NAMES), dtype=int)
                goal_successes = np.zeros(len(GOAL_NAMES), dtype=int)
                total = 0.0
                for steps in range(1, cfg["episode_limit"] + 1):
                    actions, value, pi, raw = net([s])
                    g = None
                    if arm["model"] == "pendhrl":
                        g = int(raw[2][0]); goal_counts[g] += 1
                    previous = net.gs_prev_counts.clone() if semantics else None
                    s, reward, done, info = env.step(actions[0]); total += float(reward)
                    if semantics:
                        current = net._progress_counts_of([info["s_true"]])
                        goal_successes[g] += int(success_events(previous, current)[0, g])
                    if done:
                        break
                if not done:
                    raise RuntimeError("Evaluation episode did not finish within the declared limit")
                if not np.isclose(total, info["r_tot"], rtol=1e-6, atol=1e-4):
                    raise RuntimeError("Environment return accounting mismatch")
                row = {"episode_seed": episode_seed, "done": True, "episode_return": total,
                       "episode_length": steps, "captured_hosts": int(info["captured"]),
                       "reward_per_step": total / steps,
                       "goal_occupancy": {g: int(n) for g, n in zip(GOAL_NAMES, goal_counts)} if arm["model"] == "pendhrl" else None,
                       "goal_successes": {g: int(n) for g, n in zip(GOAL_NAMES, goal_successes)} if semantics else None}
                output.write(json.dumps(row, allow_nan=False) + "\n"); output.flush()
            finally:
                env.close()
        os.fsync(output.fileno())
    meta = {"arm": arm, "scenario": scenario, "checkpoint_sha256": digest(checkpoint),
            "episode_seeds": [cfg["eval_seed_start"], cfg["eval_seed_start"] + cfg["eval_episodes"] - 1],
            "episodes": cfg["eval_episodes"], "teacher_at_inference": False, "training_mode": False}
    write_json(result.with_suffix(".meta.json"), meta)
    temp.replace(result)


if __name__ == "__main__":
    out, arm, checkpoint, scenario, result = sys.argv[1:]
    evaluate(Path(out).resolve(), arm, Path(checkpoint).resolve(), scenario, Path(result).resolve())
