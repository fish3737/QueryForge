"""Launch the vendored GRPO trainer; defaults are a short pilot, not a full run."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .common import INDEX, PROCESSED, ROOT, sha256, write_json


def build_command(args):
    values = [
        "algorithm.adv_estimator=grpo",
        f"data.train_files={args.data.resolve()}/train.parquet",
        f"data.val_files={args.data.resolve()}/val.parquet",
        f"data.train_batch_size={args.batch_size}",
        "data.val_batch_size=32",
        f"data.max_prompt_length={args.max_prompt_tokens}",
        "data.max_response_length=512",
        f"actor_rollout_ref.model.path={args.model}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.strategy=fsdp",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={args.batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size={args.gpus}",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.fsdp_config.grad_offload=True",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.rollout.temperature=0.6",
        "actor_rollout_ref.rollout.top_p=0.95",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size={args.gpus}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.tp}",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.3",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={args.rollouts}",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size={args.gpus}",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "algorithm.kl_ctrl.kl_coef=0.001",
        "trainer.logger=[console]",
        "+trainer.val_before_train=False",
        "trainer.default_hdfs_dir=null",
        f"trainer.n_gpus_per_node={args.gpus}",
        "trainer.nnodes=1",
        f"trainer.save_freq={args.save_every or args.steps}",
        "trainer.test_freq=-1",
        "trainer.project_name=rec_r1_core",
        f"trainer.experiment_name={args.run_dir.name}",
        f"trainer.default_local_dir={args.run_dir.resolve()}/checkpoints",
        f"trainer.total_training_steps={args.steps}",
        # Plenty of epochs so the explicit pilot step budget is the stopping condition.
        f"trainer.total_epochs={args.steps}",
    ]
    if args.resume_record:
        values += [f"+actor_rollout_ref.model.reference_path={args.reference_model}",
                   f"+actor_rollout_ref.model.resume_record={args.resume_record.resolve()}",
                   f"+trainer.resume_record={args.resume_record.resolve()}"]
    if args.resume_record or args.save_every:
        values += ["+trainer.save_training_state=True",
                   f"+trainer.keep_checkpoints={args.keep_checkpoints}"]
    return [sys.executable, "-m", "verl.trainer.main_ppo", *values]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data", type=Path, default=PROCESSED)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--rollouts", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--resume-record", type=Path, help="Restore this checkpoint; --steps is the cumulative target")
    parser.add_argument("--save-every", type=int, help="Save weights and training state at this step interval")
    parser.add_argument("--keep-checkpoints", type=int, default=1, help="Complete checkpoints retained inside the new run")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/grpo-pilot")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.gpus, args.tp, args.rollouts, args.batch_size, args.max_prompt_tokens) < 1:
        parser.error("GPU/batch/token parameters must be positive")
    if args.rollouts < 2 or args.steps < 2:
        parser.error("GRPO needs at least 2 rollouts; --steps must be at least 2")
    if args.gpus % args.tp or args.batch_size % args.gpus:
        parser.error("--tp must divide --gpus; --batch-size must be divisible by --gpus")
    if args.keep_checkpoints < 1 or (args.save_every is not None and args.save_every < 1):
        parser.error("Checkpoint interval and retention must be positive")
    resume = None
    if args.resume_record:
        from .checkpointing import read_resume_record
        resume = read_resume_record(args.resume_record, verify_files=not args.dry_run)
        if args.steps <= resume["completed_global_steps"]:
            parser.error("--steps must exceed the completed checkpoint step")
        if len(resume["optimizer_scheduler_worker_rng_files"]) != args.gpus:
            parser.error("Resume requires the original GPU/rank count")
        if args.batch_size * resume["completed_global_steps"] != resume["training_query_records"]:
            parser.error("Resume requires the original query batch size")
        if resume["training_query_records"] * args.rollouts != resume["rollout_sequences"]:
            parser.error("Resume requires the original rollout count")
        if args.data.resolve() != Path(resume["training_data"]).resolve():
            parser.error("Resume requires the original training data directory")
        args.model = resume["model_checkpoint"]
        args.reference_model = resume["base_reference_model"]
    command = build_command(args)
    if args.dry_run:
        print("DRY RUN ONLY: no model download, index opening, or GPU allocation")
        print(shlex.join(command))
        return
    for name in ("train.parquet", "val.parquet", "manifest.json"):
        if not (args.data / name).is_file():
            parser.error(f"Missing {args.data / name}; prepare --parquet first")
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Run directory is not empty; select a new --run-dir")
    manifest = json.loads((args.data / "manifest.json").read_text())
    if resume and resume.get("data_manifest_sha256") and sha256(args.data / "manifest.json") != resume["data_manifest_sha256"]:
        parser.error("Dataset manifest changed since checkpoint")
    maxima = manifest.get("observed_max_prompt_tokens")
    if not maxima or max(maxima.values()) > args.max_prompt_tokens:
        parser.error("Missing prompt token checks or prompts exceed this run's token limit")
    import pandas as pd
    if len(pd.read_parquet(args.data / "train.parquet")) < args.batch_size:
        parser.error("Training split must contain at least one complete batch")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
        parser.error(f"This run requires {args.gpus} visible CUDA GPUs")
    from .retrieval import BM25
    BM25(args.index)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.run_dir / "launch.json",
               {"command": command, "index": str(args.index.resolve()),
                "data_manifest_sha256": sha256(args.data / "manifest.json"),
                "hardware": [torch.cuda.get_device_name(i) for i in range(args.gpus)],
                "resume_record": str(args.resume_record.resolve()) if args.resume_record else None,
                "resumed_from_global_step": resume["completed_global_steps"] if resume else 0,
                "source_sha256": {name: sha256(ROOT / name) for name in
                                  ("rec_r1/train.py", "rec_r1/checkpointing.py", "verl/workers/fsdp_workers.py",
                                   "verl/trainer/ppo/ray_trainer.py")},
                "note": "Full parameter finetuning; no LoRA integration in this snapshot"})
    env = os.environ.copy()
    env["REC_R1_INDEX"] = str(args.index.resolve())
    env.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_path = args.run_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    print("Training finished; evaluate the saved actor checkpoint with the same generate command.")
