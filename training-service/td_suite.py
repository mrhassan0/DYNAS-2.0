#!/usr/bin/env python3
"""Versioned, resumable TD comparisons. Does not change the live training queue."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("episode_return", "captured_hosts", "episode_length", "reward_per_step")
SCENARIOS = ["corp_100hosts_dynamic", "corp_100hosts_dynamic_bridge",
             "corp_100hosts_dynamic_varA", "corp_100hosts_dynamic_varB", "corp_100hosts_dynamic_test"]
MODELS = {
    "pendhrl": ("NASimNetDHRL", "graph_v2", ["--dhrl_replay_true_switch", "--dhrl_replay_recorded_stop"]),
    "gnn": ("NASimNetGNN_MAct", "graph_v2", ["-mp_iterations", "2", "-augment_with_action", "--stop_consistent_v_target", "--flat_replay_recorded_stop", "--terminate_explore_eps", "0.05"]),
    "invariant": ("NASimNetInvMAct", "matrix", ["-mp_iterations", "2", "-augment_with_action", "--stop_consistent_v_target", "--flat_replay_recorded_stop", "--terminate_explore_eps", "0.05"]),
    "attention": ("NASimNetXAttMAct", "matrix", ["-mp_iterations", "2", "-augment_with_action", "--stop_consistent_v_target", "--flat_replay_recorded_stop", "--terminate_explore_eps", "0.05"]),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def arms_for(models, seeds):
    return [{"id": f"{model}-{mode}-s{seed}", "model": model, "mode": mode, "seed": seed}
            for seed in seeds for model in models
            for mode in (["td", "goalonly", "baseline"] if model == "pendhrl" else ["td", "baseline"])]


def audit_labels(dataset):
    from collections import Counter
    counts, episodes, states = {}, {}, {}
    with (dataset / "dataset.jsonl").open() as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"Blank dataset line {line_no} would break state alignment")
            r = json.loads(line)
            if not r.get("valid"):
                raise ValueError(f"Capped dataset has a rejected record at line {line_no}")
            split = r.get("split")
            if split not in ("train", "test"):
                raise ValueError(f"Missing/invalid dataset split at line {line_no}")
            goal = r["parsed_output"]["goal"]
            if goal not in ("DISCOVER_SUBNET", "ENUMERATE_HOST", "GAIN_INITIAL_ACCESS", "ESCALATE_PRIVILEGE", "PIVOT", "CAPTURE_SENSITIVE_HOST", "REDUCE_DETECTION", "RECOVER_OR_REPLAN"):
                raise ValueError(f"Unknown goal {goal}")
            confidence = r["parsed_output"].get("confidence", 1)
            if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid confidence at line {line_no}")
            counts.setdefault(split, Counter())[goal] += 1
            for key, groups in (("episode_id", episodes), ("state_hash", states)):
                value = r.get(key)
                if value is None:
                    raise ValueError(f"Missing {key} at line {line_no}")
                groups.setdefault(split, set()).add(value)
    if not counts.get("train") or not counts.get("test"):
        raise ValueError("Both teacher train and test splits are required")
    if episodes["train"] & episodes["test"] or states["train"] & states["test"]:
        raise ValueError("Teacher train/test identity overlap")
    return {s: dict(c) for s, c in counts.items()}


def audit_states(dataset, expected):
    import pickle
    import numpy as np
    count = 0
    path = dataset / "dataset_states.pkl"
    size = path.stat().st_size
    with path.open("rb") as f:
        while f.tell() < size:
            try:
                frame = pickle.load(f)
            except (EOFError, pickle.UnpicklingError) as exc:
                raise ValueError("Truncated/corrupt teacher states file") from exc
            for state in frame if isinstance(frame, list) else [frame]:
                if not isinstance(state, (tuple, list)) or len(state) != 4:
                    raise ValueError(f"Teacher state {count} is not graph_v2")
                nodes, edges, _, positions = (np.asarray(x) for x in state)
                if nodes.ndim != 2 or not np.isfinite(nodes).all() or edges.ndim != 2 or edges.shape[0] != 2:
                    raise ValueError(f"Invalid teacher graph {count}")
                if len(positions) != len(nodes) or (edges.size and (edges.min() < 0 or edges.max() >= len(nodes))):
                    raise ValueError(f"Invalid teacher graph indexing at {count}")
                count += 1
    if count != expected:
        raise ValueError(f"Teacher state/label count mismatch: {count} states, {expected} labels")


def initialize(args):
    root = args.repo.resolve()
    out = args.output.resolve()
    if out.exists():
        raise ValueError(f"Output already exists: {out}; use run/status to resume")
    dataset = args.dataset.resolve() if args.dataset else root / "NASimEmu-agents/training_data/llm_teacher_qwen38_hist_capped"
    contract_path = dataset / 'dataset_manifest.json'
    context_version = 0
    if contract_path.exists():
        contract = json.loads(contract_path.read_text())
        context_version = contract.get('observation_context_version', 0)
        if context_version != 1 or not (dataset / 'READY').exists() or contract.get('status') != 'complete':
            raise ValueError('Aligned teacher dataset is incomplete or has an unsupported observation contract')
        for name, expected in contract['files'].items():
            if digest(dataset / name) != expected:
                raise ValueError(f'Aligned teacher export changed: {name}')
    labels = audit_labels(dataset)
    audit_states(dataset, sum(sum(c.values()) for c in labels.values()))
    # Hash BOTH paired files, not only the labels. They remain external, read-only inputs.
    data_files = {str(dataset / n): digest(dataset / n) for n in ("dataset.jsonl", "dataset_states.pkl")}
    if context_version:
        data_files[str(contract_path)] = digest(contract_path)
    out.mkdir(parents=True)
    source = out / "source"
    for tree in ("NASimEmu-agents", "src"):
        for p in (root / tree).rglob("*.py"):
            if any(part in ("wandb", "training_data", "__pycache__", "tests") for part in p.relative_to(root / tree).parts):
                continue
            dest = source / p.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    for name in SCENARIOS:
        dest = source / "scenarios" / (name + ".v2.yaml")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "scenarios" / dest.name, dest)
    for name in ("td_suite.py", "td_evaluate.py"):
        dest = source / "tools" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).parent / name, dest)
    copied = {str(p.relative_to(out)): digest(p) for p in source.rglob("*") if p.is_file()}
    cfg = {
        "protocol": "td-four-models-v5-reviewed-context", "created_at": time.time(), "repo": str(root),
        "observation_context_version": context_version,
        "python": str(root / "venv/bin/python"), "dataset": str(dataset),
        "dataset_files": data_files, "teacher_counts": labels, "source_files": copied,
        "models": args.models, "seeds": args.seeds, "arms": arms_for(args.models, args.seeds),
        "epochs": args.epochs, "epoch_steps": args.epoch_steps, "batch": args.batch,
        "cpus": args.cpus, "episode_limit": args.episode_limit, "eval_episodes": args.eval_episodes,
        "eval_seed_start": args.eval_seed, "scenarios": SCENARIOS,
        "training_lock": str(root / "NASimEmu-agents/training_data/.training.lock"),
        "checkpoint_selection": "Dynamic training-time evaluation episode return; final held-out episodes never select checkpoints",
        "primary_metric": "episode_return", "shaping": False,
        "scope": "One predefined candidate per architecture; no sweep. Unequal teacher goal frequencies retained.",
        "teacher_class_balance": args.teacher_class_balance,
        "teacher_warmup_epochs": args.teacher_warmup_epochs,
        "teacher_batch": args.teacher_batch,
        "dependencies": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "gym", "torch-geometric", "wandb")},
        "python_version": sys.version,
    }
    write_json(out / "manifest.json", cfg)
    write_json(out / "state.json", {"status": "prepared", "arms": {a["id"]: {"status": "pending", "segments": []} for a in cfg["arms"]}})
    print(f"Prepared {len(cfg['arms'])} arms at {out}")
    print(f"Training budget per arm: {args.epochs} x {args.epoch_steps} PPO updates, batch {args.batch}, rollout length 8")
    print(f"Held-out test episodes per checkpoint: {args.eval_episodes} x {len(SCENARIOS)} scenarios")


def verify_inputs(out, cfg):
    for rel, expected in cfg["source_files"].items():
        if digest(out / rel) != expected:
            raise ValueError(f"Frozen source changed: {rel}; start a new protocol directory")
    for path, expected in cfg["dataset_files"].items():
        if digest(path) != expected:
            raise ValueError(f"Teacher input changed: {path}; refusing mixed dataset versions")


def command_for(out, cfg, arm, checkpoint=None):
    net, obs, extra = MODELS[arm["model"]]
    scenario = out / "source/scenarios"
    pool = ":".join(str(scenario / f"corp_100hosts_dynamic{v}.v2.yaml") for v in ("", "_varA", "_varB"))
    cmd = [cfg["python"], "-u", str(out / "source/NASimEmu-agents/main.py"), pool,
           "--test_scenario", str(scenario / "corp_100hosts_dynamic.v2.yaml"),
           "-device", "cpu", "-cpus", str(cfg["cpus"]), "-batch", str(cfg["batch"]),
           "-epoch", str(cfg["epoch_steps"]), "-max_epochs", str(cfg["epochs"]), "--no_debug",
           "-net_class", net, "-observation_format", obs, "-force_continue_epochs", "0", "-use_a_t",
           "-episode_step_limit", str(cfg["episode_limit"]), "-lr", "0.0007", "-alpha_h", "0.02",
           "--sched_lr_rate", "10000", "--sched_lr_factor", "0.8", "--sched_lr_min", "0.0003",
           "--sched_alpha_h_rate", "15000", "--sched_alpha_h_factor", "0.5", "--sched_alpha_h_min", "0.005",
           "-seed", str(arm["seed"]), "-save_best_metric", "reward_avg_episodes", *extra]
    if cfg.get('observation_context_version'):
        cmd += ['--observation_context']
    if arm["model"] == "pendhrl" and arm["mode"] != "baseline":
        cmd += ["--dhrl_goal_success", "--dhrl_worker_goal_credit", "0.5"]
    if arm["mode"] == "td":
        cmd += ["--llm_distill", "--llm_distill_dataset", cfg["dataset"], "--llm_distill_split", "train"]
        if cfg.get('teacher_class_balance') == 'none':
            cmd += ['--llm_distill_no_balance']
        if 'teacher_warmup_epochs' in cfg:
            cmd += ['--llm_distill_warmup_epochs',str(cfg['teacher_warmup_epochs'])]
        if 'teacher_batch' in cfg:
            cmd += ['--llm_distill_batch',str(cfg['teacher_batch'])]
        if arm["model"] != "pendhrl":
            cmd += ["--flat_td_guard"]
    if checkpoint:
        cmd += ["-load_model", str(checkpoint), "--resume"]
    return cmd


def latest_checkpoints(armdir):
    return sorted((armdir / "wandb").glob("offline-run-*/files/model.pt"), key=lambda p: p.stat().st_mtime_ns)


def checkpoint_step(cfg, path):
    code = "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(c['training_state']['step'])"
    r = subprocess.run([cfg["python"], "-c", code, str(path)], capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def environment(out, cfg, armdir):
    env = os.environ.copy()
    env.update({"WANDB_MODE": "offline", "WANDB_DIR": str(armdir),
                "NASIMEMU_RUN_LOG_DIR": str(armdir / "runs"), "NASIMEMU_LATEST_DIR": str(armdir / "latest"),
                "NASIMEMU_TRAIN_LOCK_PATH": cfg["training_lock"],
                "PYTHONPATH": os.pathsep.join([str(out / "source/NASimEmu-agents"), str(out / "source/src")]),
                "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MPLCONFIGDIR": str(armdir / "mpl")})
    return env


def check_progress(directory):
    """Fail on numerical corruption, not on low early returns or unequal goals."""
    for path in Path(directory).glob("*.json"):
        data = path.read_text()
        # A logger may currently be appending the last line.
        lines = data.splitlines() if data.endswith("\n") else data.splitlines()[:-1]
        if not lines:
            continue
        row = json.loads(lines[-1])
        values = {k: row[k] for k in ("loss", "grad_mean", "grad_max", "entropy_mean") if k in row}
        for split in ("eval_trn", "eval_tst"):
            values.update({f"{split}/{k}": v for k, v in (row.get(split) or {}).items()})
        for name, value in values.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise RuntimeError(f"Numerical failure in {path}: {name}={value}; stopping this arm instead of spending the remaining budget")


def run_process(cmd, log, env, cwd, progress_dir=None):
    with Path(log).open("ab") as f:
        f.write(("\nCOMMAND " + json.dumps(cmd) + "\n").encode())
        f.flush()
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env, start_new_session=True)
        try:
            if progress_dir is not None:
                while child.poll() is None:
                    check_progress(progress_dir)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                check_progress(progress_dir)
            return child.wait()
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=30)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise


def lock_available(path):
    with Path(path).open("a+") as f:
        try:
            fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def load_episodes(path, expected, seed_start):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) != expected or [r.get("episode_seed") for r in rows] != list(range(seed_start, seed_start + expected)):
        raise ValueError(f"Incomplete or mismatched episode seeds in {path}")
    for r in rows:
        if not r.get("done") or any(not isinstance(r.get(k), (int, float)) or not math.isfinite(r[k]) for k in METRICS):
            raise ValueError(f"Non-finite or unfinished evaluation in {path}")
    return rows


def execute(args):
    out = args.output.resolve()
    cfg = json.loads((out / "manifest.json").read_text())
    with (out / "runner.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_inputs(out, cfg)
        state = json.loads((out / "state.json").read_text())
        state.pop("error", None)
        def save():
            write_json(out / "state.json", state)
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        try:
            for arm in cfg["arms"]:
                astate = state["arms"][arm["id"]]
                if astate["status"] == "complete":
                    continue
                if (out / "STOP").exists():
                    state["status"] = "stopped_between_arms"; save(); return
                while not lock_available(cfg["training_lock"]):
                    state["status"] = "waiting_for_training_lock"; save()
                    if not args.wait:
                        raise RuntimeError("Another trainer owns the shared lock; use --wait after scheduling existing queues")
                    print("Waiting for existing trainer; no competing run started", flush=True)
                    time.sleep(30)
                verify_inputs(out, cfg)
                armdir = out / "arms" / arm["id"]
                armdir.mkdir(parents=True, exist_ok=True)
                env = environment(out, cfg, armdir)
                state["current_arm"] = arm["id"]; state["status"] = "running"; save()
                checkpoints = latest_checkpoints(armdir)
                last = checkpoints[-1] if checkpoints else None
                trained = last is not None and checkpoint_step(cfg, last) == cfg["epochs"] * cfg["epoch_steps"]
                if not trained:
                    astate["status"] = "training"; save()
                    cmd = command_for(out, cfg, arm, last)
                    write_json(armdir / "command.json", cmd)
                    rc = run_process(cmd, armdir / "training.log", env, out / "source/NASimEmu-agents", armdir / "runs")
                    checkpoints = latest_checkpoints(armdir)
                    astate["segments"] = [str(p.parent.parent.relative_to(out)) for p in checkpoints]
                    save()
                    if rc:
                        raise RuntimeError(f"{arm['id']} training failed (exit {rc}); see {armdir / 'training.log'}")
                    if not checkpoints or checkpoint_step(cfg, checkpoints[-1]) != cfg["epochs"] * cfg["epoch_steps"]:
                        raise RuntimeError(f"{arm['id']} exited without the final training checkpoint")
                last = checkpoints[-1]
                # A resumed segment writes a new best only if it exceeds the restored best.
                bests = [p.with_name("model_best.pt") for p in checkpoints if p.with_name("model_best.pt").exists()]
                if not bests:
                    raise RuntimeError(f"{arm['id']} has no best checkpoint")
                chosen = {"best": bests[-1], "final": last}
                astate["checkpoints"] = {k: {"path": str(p.relative_to(out)), "sha256": digest(p)} for k, p in chosen.items()}
                astate["status"] = "evaluating"; save()
                for tag, checkpoint in chosen.items():
                    for scenario in cfg["scenarios"]:
                        result = armdir / "evaluation" / f"{tag}-{scenario}.jsonl"
                        if result.exists():
                            load_episodes(result, cfg["eval_episodes"], cfg["eval_seed_start"])
                            provenance = json.loads(result.with_suffix(".meta.json").read_text())
                            if provenance["checkpoint_sha256"] != digest(checkpoint):
                                raise ValueError(f"Cached evaluation has a different checkpoint: {result}")
                            continue
                        cmd = [cfg["python"], str(out / "source/tools/td_evaluate.py"), str(out), arm["id"], str(checkpoint), scenario, str(result)]
                        rc = run_process(cmd, armdir / "evaluation.log", env, out / "source/NASimEmu-agents")
                        if rc:
                            raise RuntimeError(f"{arm['id']} evaluation failed (exit {rc}); see {armdir / 'evaluation.log'}")
                        load_episodes(result, cfg["eval_episodes"], cfg["eval_seed_start"])
                astate["status"] = "complete"; save()
                make_report(out)
                print(f"Completed {arm['id']}", flush=True)
            state["status"] = "complete"; save(); make_report(out)
        except BaseException as exc:
            state["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            state["error"] = str(exc); save(); raise


def make_report(out):
    import numpy as np
    cfg = json.loads((out / "manifest.json").read_text())
    state = json.loads((out / "state.json").read_text())
    summaries, comparisons = [], []
    for arm in cfg["arms"]:
        if state["arms"][arm["id"]]["status"] != "complete":
            continue
        for tag in ("best", "final"):
            for scenario in cfg["scenarios"]:
                path = out / "arms" / arm["id"] / "evaluation" / f"{tag}-{scenario}.jsonl"
                rows = load_episodes(path, cfg["eval_episodes"], cfg["eval_seed_start"])
                summaries.append({**arm, "checkpoint": tag, "scenario": scenario, "episodes": len(rows),
                                  **{k: float(np.mean([r[k] for r in rows])) for k in METRICS},
                                  "mean_episode_reward_per_step": float(np.mean([r["reward_per_step"] for r in rows]))})
                # Match the repository's reported total-reward / total-steps rate.
                summaries[-1]["reward_per_step"] = sum(r["episode_return"] for r in rows) / sum(r["episode_length"] for r in rows)
                if arm["mode"] != "td":
                    continue
                for control in (["baseline", "goalonly"] if arm["model"] == "pendhrl" else ["baseline"]):
                    cid = f"{arm['model']}-{control}-s{arm['seed']}"
                    if state["arms"][cid]["status"] != "complete":
                        continue
                    base = load_episodes(out / "arms" / cid / "evaluation" / path.name, len(rows), cfg["eval_seed_start"])
                    rng = np.random.default_rng(917)
                    ix = rng.integers(0, len(rows), size=(2000, len(rows)))
                    for metric in METRICS:
                        d = np.array([r[metric] - b[metric] for r, b in zip(rows, base)])
                        td_mean = float(np.mean([r[metric] for r in rows]))
                        control_mean = float(np.mean([r[metric] for r in base]))
                        samples = d[ix].mean(axis=1)
                        if metric == "reward_per_step":
                            tr = np.array([r["episode_return"] for r in rows]); tl = np.array([r["episode_length"] for r in rows])
                            br = np.array([r["episode_return"] for r in base]); bl = np.array([r["episode_length"] for r in base])
                            td_mean = float(tr.sum() / tl.sum()); control_mean = float(br.sum() / bl.sum())
                            samples = tr[ix].sum(axis=1) / tl[ix].sum(axis=1) - br[ix].sum(axis=1) / bl[ix].sum(axis=1)
                        ci = np.quantile(samples, [.025, .975])
                        comparisons.append({"model": arm["model"], "seed": arm["seed"], "control": control,
                                            "checkpoint": tag, "scenario": scenario, "metric": metric,
                                            "td_mean": td_mean, "control_mean": control_mean,
                                            "delta": td_mean - control_mean, "eval_ci_low": float(ci[0]), "eval_ci_high": float(ci[1])})
    for name, data in (("summary.csv", summaries), ("comparisons.csv", comparisons)):
        if data:
            tmp = out / (name + ".tmp")
            with tmp.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
            tmp.replace(out / name)
    lines = ["# TD four-model comparison", "", f"Suite status: **{state['status']}**.", "",
             "Primary outcome: original environment episode return. All four metrics are reported; shorter episodes alone do not establish improvement.", "",
             "Intervals below are paired episode bootstrap intervals conditional on each trained checkpoint. They do not measure variability across training seeds or establish that TD wins generally.", "",
             "| Model | Training seed | Control | Checkpoint | Scenario | TD return | Control return | Difference | Episode CI |",
             "|---|---:|---|---|---|---:|---:|---:|---|"]
    for r in comparisons:
        if r["metric"] == "episode_return":
            lines.append(f"| {r['model']} | {r['seed']} | {r['control']} | {r['checkpoint']} | {r['scenario'].replace('corp_100hosts_', '')} | {r['td_mean']:.2f} | {r['control_mean']:.2f} | {r['delta']:+.2f} | [{r['eval_ci_low']:.2f}, {r['eval_ci_high']:.2f}] |")
    if not comparisons:
        lines += ["", "No completed TD/control pair yet. No performance conclusion is available."]
    lines += ["", "## All-model comparison", "",
              "Equal-weight means across all five scenarios, sorted by environmental return within each training seed/checkpoint. Reward per step first pools reward and steps within each scenario. These descriptive rankings are not causal comparisons across architectures.", "",
              "| Training seed | Checkpoint | Model | Arm | Return | Captures | Length | Reward/step |",
              "|---:|---|---|---|---:|---:|---:|---:|"]
    macro = []
    for arm in cfg["arms"]:
        for tag in ("best", "final"):
            rs = [r for r in summaries if r["id"] == arm["id"] and r["checkpoint"] == tag]
            if len(rs) == len(cfg["scenarios"]):
                macro.append({**arm, "checkpoint": tag, **{k: float(np.mean([r[k] for r in rs])) for k in METRICS}})
    for r in sorted(macro, key=lambda r: (r["seed"], r["checkpoint"], -r["episode_return"])):
        lines.append(f"| {r['seed']} | {r['checkpoint']} | {r['model']} | {r['mode']} | {r['episode_return']:.2f} | {r['captured_hosts']:.2f} | {r['episode_length']:.2f} | {r['reward_per_step']:.3f} |")
    lines += ["", "PendHRL TD vs goalonly isolates the teacher treatment. TD vs baseline compares the whole semantic package. Flat TD vs baseline differs by offline teacher supervision. All arms use the same frozen source and predefined settings within each architecture.", "",
              "Full per-episode records, goal occupancy/success counts, configuration, both teacher input hashes and source hashes are retained with the suite."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("output", type=Path)
    init.add_argument("--repo", type=Path, default=ROOT)
    init.add_argument("--dataset", type=Path)
    init.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    init.add_argument("--seeds", nargs="+", type=int, default=[1])
    init.add_argument("--epochs", type=int, default=200)
    init.add_argument("--epoch-steps", type=int, default=100)
    init.add_argument("--batch", type=int, default=128)
    init.add_argument("--cpus", type=int, default=16)
    init.add_argument("--episode-limit", type=int, default=400)
    init.add_argument("--eval-episodes", type=int, default=100)
    init.add_argument("--eval-seed", type=int, default=1000000)
    init.add_argument('--teacher-class-balance',choices=['none','inverse_frequency'],default='none')
    init.add_argument('--teacher-warmup-epochs',type=int,default=3)
    init.add_argument('--teacher-batch',type=int,default=16)
    for name in ("run", "status", "report"):
        q = sub.add_parser(name); q.add_argument("output", type=Path)
        if name == "run":
            q.add_argument("--wait", action="store_true")
    args = p.parse_args()
    if args.action == "init":
        if min(args.epochs, args.epoch_steps, args.batch, args.cpus, args.eval_episodes, args.episode_limit) <= 0 or args.batch % args.cpus or 64 % args.cpus:
            p.error("Positive budgets required; cpus must divide batch and the training-time eval batch (64)")
        if args.teacher_warmup_epochs<0 or args.teacher_batch<=0:
            p.error('Nonnegative teacher warmup and positive teacher minibatch required')
        if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
            p.error("Duplicate model/seed requested")
        if any(not 0 <= seed < 2**32 for seed in args.seeds) or not 0 <= args.eval_seed < 2**32 - args.eval_episodes:
            p.error("Seeds and the full evaluation seed range must fit unsigned 32-bit integers")
        initialize(args)
    elif args.action == "run":
        execute(args)
    elif args.action == "report":
        make_report(args.output.resolve())
    else:
        print((args.output / "state.json").read_text())


if __name__ == "__main__":
    cli()
