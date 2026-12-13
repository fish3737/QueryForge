"""Checkpoint helpers for the two-rank FSDP GRPO runs in this project."""
import json
import os
from pathlib import Path
import random
import shutil
import struct


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def verify_model_checkpoint(directory):
    directory = Path(directory)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    found, files = set(), []
    for name in sorted(set(index["weight_map"].values())):
        if Path(name).name != name:
            raise ValueError("Checkpoint shard names must be local filenames")
        path = directory / name
        with path.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            if size > 64 * 1024**2:
                raise ValueError("Unexpected safetensors header size")
            header = json.loads(handle.read(size))
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        if not tensors or found.intersection(tensors):
            raise ValueError("Empty or duplicate checkpoint tensors")
        if any(index["weight_map"].get(k) != name for k in tensors):
            raise ValueError("Checkpoint shard/index mismatch")
        if max(v["data_offsets"][1] for v in tensors.values()) + size + 8 != path.stat().st_size:
            raise ValueError("Incomplete checkpoint shard: " + str(path))
        found.update(tensors)
        files.append({"name": name, "bytes": path.stat().st_size})
    if found != set(index["weight_map"]):
        raise ValueError("Missing checkpoint tensors")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        json.loads((directory / name).read_text())
    return files


def read_resume_record(path, verify_files=True):
    record = json.loads(Path(path).read_text())
    step = record["completed_global_steps"]
    files = record["optimizer_scheduler_worker_rng_files"]
    if not isinstance(step, int) or step < 1:
        raise ValueError("Resume step must be a positive integer")
    if sorted(f["rank"] for f in files) != list(range(len(files))):
        raise ValueError("Resume record has missing or duplicate ranks")
    if not files or any(f["scheduler_last_epoch"] != step for f in files):
        raise ValueError("Checkpoint ranks disagree about the completed step")
    if not record.get("base_reference_model") or not record.get("training_data"):
        raise ValueError("Resume record must identify the reference model and data")
    launch = Path(path).parent / "launch.json"
    if not record.get("data_manifest_sha256") and launch.is_file():
        record["data_manifest_sha256"] = json.loads(launch.read_text())["data_manifest_sha256"]
    if verify_files:
        if verify_model_checkpoint(record["model_checkpoint"]) != record["model_shards"]:
            raise ValueError("Model shard sizes differ from the checkpoint record")
        for entry in files:
            if Path(entry["path"]).stat().st_size != entry["bytes"]:
                raise ValueError("Incomplete optimizer shard: " + entry["path"])
    return record


class CheckpointBatchSampler:
    """No prefetch: the cursor advances when a batch is handed to the trainer."""

    def __init__(self, size, batch_size, seed=42, state=None):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        if size < batch_size or batch_size < 1:
            raise ValueError("Training data must contain a complete batch")
        self.epoch, self.position = 0, 0
        self.order = self._new_order()
        if state is not None:
            if (state["size"], state["batch_size"]) != (size, batch_size):
                raise ValueError("Dataset or batch size changed since checkpoint")
            if sorted(state["order"]) != list(range(size)):
                raise ValueError("Checkpoint sampler order is not a permutation")
            if not 0 <= state["position"] <= len(self):
                raise ValueError("Invalid checkpoint data cursor")
            self.seed, self.epoch = state["seed"], state["epoch"]
            self.position, self.order = state["position"], list(state["order"])

    def _new_order(self):
        order = list(range(self.size))
        random.Random(self.seed + self.epoch).shuffle(order)
        return order

    def __len__(self):
        return self.size // self.batch_size

    def __iter__(self):
        if self.position == len(self):
            self.epoch += 1
            self.position = 0
            self.order = self._new_order()
        while self.position < len(self):
            start = self.position * self.batch_size
            self.position += 1
            yield self.order[start:start + self.batch_size]

    def state_dict(self):
        return {"size": self.size, "batch_size": self.batch_size,
                "seed": self.seed, "epoch": self.epoch,
                "position": self.position, "order": list(self.order)}


def validate_optimizer_layout(optimizer, saved):
    groups = saved["param_groups"]
    if len(groups) != len(optimizer.param_groups):
        raise ValueError("Optimizer parameter group count changed")
    for current, previous in zip(optimizer.param_groups, groups):
        if len(current["params"]) != len(previous["params"]):
            raise ValueError("FSDP parameter count changed")
        for param, key in zip(current["params"], previous["params"]):
            state = saved["state"].get(key)
            if state is None or "step" not in state:
                raise ValueError("Missing Adam optimizer state")
            for name in ("exp_avg", "exp_avg_sq"):
                if name not in state or state[name].shape != param.shape or state[name].dtype != param.dtype:
                    raise ValueError("Incompatible FSDP optimizer shard: " + name)


def restore_worker_optimizer(worker, record_path):
    import torch

    record = read_resume_record(record_path, verify_files=False)
    entries = record["optimizer_scheduler_worker_rng_files"]
    if len(entries) != worker.world_size:
        raise ValueError("Optimizer shards require the original world size")
    entry = next(f for f in entries if f["rank"] == worker.rank)
    if Path(entry["path"]).stat().st_size != entry["bytes"]:
        raise ValueError("Optimizer shard size changed")
    # These files are produced by this project's own checkpoint code. They contain
    # NumPy/Python RNG state and therefore require the full trusted-file loader.
    state = torch.load(entry["path"], map_location="cpu", mmap=True, weights_only=False)
    step = record["completed_global_steps"]
    if (state["rank"], state["world_size"], state["scheduler_last_epoch"]) != (worker.rank, worker.world_size, step):
        raise ValueError("Optimizer rank/world-size/step mismatch")
    validate_optimizer_layout(worker.actor_optimizer, state["optimizer"])
    layout = [[name, list(p.shape), str(p.dtype)] for name, p in worker.actor_module_fsdp.named_parameters()]
    if "parameter_layout" in state and state["parameter_layout"] != layout:
        raise ValueError("FSDP parameter names or layout changed")
    worker.actor_optimizer.load_state_dict(state["optimizer"])
    worker.actor_lr_scheduler.load_state_dict(state["lr_scheduler"])
    if worker._is_offload_optimizer:
        from verl.utils.fsdp_utils import offload_fsdp_optimizer
        offload_fsdp_optimizer(worker.actor_optimizer)
        torch.cuda.synchronize()
    if worker.actor_lr_scheduler.last_epoch != step:
        raise ValueError("Scheduler step was not restored")
    for group, lr in zip(worker.actor_optimizer.param_groups, worker.actor_lr_scheduler.get_last_lr()):
        if group["lr"] != lr:
            raise ValueError("Optimizer and scheduler learning rates disagree")
    rng = {key: value for key, value in state.items() if key.endswith("_rng")}
    report = {"rank": worker.rank, "world_size": worker.world_size,
              "completed_global_steps": step, "optimizer_state_entries": len(worker.actor_optimizer.state),
              "optimizer_state_file": entry["path"], "actor_model": worker.config.model.path,
              "reference_model": record["base_reference_model"],
              "rollout_generation_rng_restored": "rollout_manager_rng" in rng}
    print("RESTORED_ACTOR_TRAINING_STATE " + json.dumps(report), flush=True)
    return rng, report


def restore_worker_rng(worker, state):
    import numpy as np
    import torch
    torch.set_rng_state(state["torch_cpu_rng"])
    if len(state["torch_cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("Visible CUDA device count differs from checkpoint")
    torch.cuda.set_rng_state_all(state["torch_cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    manager_rng = state.get("rollout_manager_rng")
    if manager_rng:
        manager = worker.rollout_sharding_manager
        manager.gen_random_states = manager_rng["generation"]
        manager.torch_random_states = manager_rng["training"]


def save_worker_state(worker, checkpoint):
    import numpy as np
    import torch
    from verl.utils.fsdp_utils import offload_fsdp_optimizer
    if worker._is_offload_optimizer:
        offload_fsdp_optimizer(worker.actor_optimizer)
    torch.cuda.synchronize()
    directory = Path(checkpoint) / "training_state"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / ("rank_%d.pt" % worker.rank)
    state = {"rank": worker.rank, "world_size": worker.world_size,
             "scheduler_last_epoch": int(worker.actor_lr_scheduler.last_epoch),
             "optimizer": worker.actor_optimizer.state_dict(),
             "lr_scheduler": worker.actor_lr_scheduler.state_dict(),
             "torch_cpu_rng": torch.get_rng_state(), "torch_cuda_rng": torch.cuda.get_rng_state_all(),
             "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
             "parameter_layout": [[name, list(p.shape), str(p.dtype)]
                                  for name, p in worker.actor_module_fsdp.named_parameters()]}
    manager = getattr(worker, "rollout_sharding_manager", None)
    if manager is not None and hasattr(manager, "gen_random_states"):
        state["rollout_manager_rng"] = {"generation": manager.gen_random_states,
                                        "training": manager.torch_random_states}
    temporary = destination.with_suffix(".pt.partial")
    with temporary.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(destination)
    return {"rank": worker.rank, "path": str(destination), "bytes": destination.stat().st_size,
            "scheduler_last_epoch": state["scheduler_last_epoch"]}


def finish_training_checkpoint(trainer, checkpoint, state_files):
    import datetime
    import numpy as np
    import torch
    from .common import sha256
    checkpoint = Path(checkpoint)
    step = trainer.global_steps
    if sorted(f["rank"] for f in state_files) != list(range(trainer.actor_rollout_wg.world_size)):
        raise ValueError("Checkpoint is missing optimizer ranks")
    if any(f["scheduler_last_epoch"] != step for f in state_files):
        raise ValueError("Checkpoint weights/optimizer steps do not agree")
    files = verify_model_checkpoint(checkpoint)
    trainer_state = checkpoint / "training_state" / "trainer.pt"
    torch.save({"torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate()}, trainer_state)
    data = Path(trainer.config.data.train_files).parent
    model = trainer.config.actor_rollout_ref.model
    previous = getattr(trainer, "resume_record", None) or {}
    record = {"job_id": os.environ.get("SLURM_JOB_ID"),
              "saved_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              "completed_global_steps": step,
              "training_query_records": step * trainer.config.data.train_batch_size,
              "rollout_sequences": step * trainer.config.data.train_batch_size * trainer.config.actor_rollout_ref.rollout.n,
              "original_step_budget": trainer.total_training_steps,
              "remaining_step_budget": trainer.total_training_steps - step,
              "model_checkpoint": str(checkpoint), "model_shards": files,
              "optimizer_scheduler_worker_rng_files": state_files,
              "base_reference_model": model.get("reference_path") or model.path,
              "training_data": str(data), "data_manifest_sha256": sha256(data / "manifest.json"),
              "sampler_state": trainer.checkpoint_batch_sampler.state_dict(),
              "trainer_rng_file": str(trainer_state),
              "parent_resume_record": trainer.config.trainer.get("resume_record"),
              "legacy_data_order_missing": previous.get("legacy_data_order_missing", bool(previous and "sampler_state" not in previous)),
              "full_exact_resume_verified": False,
              "resume_limitations": ["Bitwise-identical resumed GPU training has not been verified."]}
    if record["legacy_data_order_missing"]:
        record["resume_limitations"].append("The original step-72 run had no saved data order; cumulative query counts are exposures, not guaranteed unique queries.")
    atomic_json(checkpoint / "resume_record.json", record)
    root = Path(trainer.config.trainer.default_local_dir)
    atomic_json(root / "latest_checkpoint.json", {"completed_global_steps": step,
                "resume_record": str(checkpoint / "resume_record.json")})
    print("TRAINING_CHECKPOINT_COMPLETE " + json.dumps({"step": step, "path": str(checkpoint)}), flush=True)
    # Only prune complete checkpoints produced inside this new run, after the
    # replacement is verified. The original paused run is never removed.
    keep = int(trainer.config.trainer.get("keep_checkpoints", 1))
    complete = []
    for child in (root / "actor").glob("global_step_*"):
        if child.is_symlink() or not child.is_dir() or not (child / "resume_record.json").is_file():
            continue
        try:
            number = int(child.name.removeprefix("global_step_"))
        except ValueError:
            continue
        complete.append((number, child))
    for _, old in sorted(complete, reverse=True)[keep:]:
        if old.resolve().parent != (root / "actor").resolve() or old.resolve() == checkpoint.resolve():
            raise ValueError("Refusing to prune a checkpoint outside this run")
        shutil.rmtree(old)


def restore_trainer_rng(record):
    if not record.get("trainer_rng_file"):
        return
    import numpy as np
    import torch
    state = torch.load(record["trainer_rng_file"], map_location="cpu", weights_only=False)
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
