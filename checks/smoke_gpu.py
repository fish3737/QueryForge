"""Short one-L40 environment check with a tiny random model; no downloads/training."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def create_tiny_model(model_path):
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, **{f"t{i}": i for i in range(3, 128)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.decoder = decoders.WordPiece(prefix="##")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                        pad_token="[PAD]", eos_token="[EOS]")
    assert tokenizer.convert_tokens_to_string(["t3", "t4"]) == "t3 t4"
    # vLLM 0.6.3 PagedAttention requires a supported head size (256 / 4 = 64).
    config = Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=512,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=128, bos_token_id=2, eos_token_id=2,
                         pad_token_id=1, tie_word_embeddings=True)
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)


def main():
    assert os.environ.get("SLURM_JOB_ID"), "Run this check through Slurm"
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1, "This check requests exactly one L40"
    device = torch.cuda.get_device_name(0)
    assert device == "NVIDIA L40", device
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "vllm", "transformers", "ray", "flash-attn", "pyserini", "tensordict", "sympy")}
    print("ENVIRONMENT", json.dumps({"versions": versions, "gpu": device,
                                      "cuda": torch.version.cuda,
                                      "slurm_job_id": os.environ["SLURM_JOB_ID"]}), flush=True)
    assert torch.cuda.is_bf16_supported()
    torch.manual_seed(42)
    matrix = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(matrix @ matrix.T).all()

    from flash_attn import flash_attn_func
    query, key, value = [torch.randn(2, 32, 4, 32, device="cuda", dtype=torch.bfloat16)
                         for _ in range(3)]
    actual = flash_attn_func(query, key, value, causal=True)
    scores = query.float().transpose(1, 2) @ key.float().transpose(1, 2).transpose(-1, -2)
    scores = scores / (query.shape[-1] ** 0.5)
    future = torch.ones(32, 32, device="cuda", dtype=torch.bool).triu(1)
    expected = (scores.masked_fill(future, float("-inf")).softmax(-1)
                @ value.float().transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, rtol=0.04, atol=0.025)
    print("CUDA_BF16_FLASH_ATTN_OK", flush=True)

    import ray
    ray.init(address="local", num_cpus=2, num_gpus=1, include_dashboard=False,
             object_store_memory=200 * 1024 * 1024, _temp_dir=os.environ["RAY_TMPDIR"])
    try:
        @ray.remote(num_gpus=1, num_cpus=1)
        def check_worker():
            import torch
            return torch.cuda.device_count(), torch.cuda.get_device_name(0)
        assert ray.get(check_worker.remote()) == (1, "NVIDIA L40")
        print("RAY_GPU_WORKER_OK", flush=True)
    finally:
        ray.shutdown()

    work = ROOT / "tmp" / ("gpu-smoke-" + os.environ["SLURM_JOB_ID"])
    work.mkdir(exist_ok=False)
    torch.distributed.init_process_group("nccl", init_method=(work / "nccl").as_uri(),
                                         rank=0, world_size=1)
    try:
        tensor = torch.ones(1, device="cuda")
        torch.distributed.all_reduce(tensor)
        assert tensor.item() == 1
    finally:
        torch.distributed.destroy_process_group()
    print("NCCL_SINGLE_RANK_OK", flush=True)

    # Import the actual training and rollout paths, including the vendored vLLM adapter.
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from verl.workers.rollout.vllm_rollout.vllm_rollout import vLLMRollout
    print("VERL_WORKER_IMPORTS_OK", flush=True)
    from verl.utils.torch_functional import entropy_from_logits
    logits = torch.randn(2, 4, 16, device="cuda", requires_grad=True)
    compiled_entropy = torch.compile(entropy_from_logits, dynamic=True)
    result = compiled_entropy(logits)
    torch.testing.assert_close(result, entropy_from_logits(logits))
    result.sum().backward()
    assert torch.isfinite(logits.grad).all()
    print("TORCH_COMPILE_ENTROPY_BACKWARD_OK", flush=True)

    model_path = work / "tiny-random-qwen"
    create_tiny_model(model_path)

    from vllm import LLM, SamplingParams
    try:
        llm = LLM(model=str(model_path), tokenizer=str(model_path), tensor_parallel_size=1,
                  dtype="bfloat16", max_model_len=128, gpu_memory_utilization=0.1,
                  max_num_seqs=4, enforce_eager=True, disable_log_stats=True, swap_space=0,
                  num_gpu_blocks_override=64)
        results = llm.generate([{"prompt_token_ids": [3, 4, 5]}],
                               SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
                               use_tqdm=False)
        assert len(results[0].outputs[0].token_ids) == 4
        assert isinstance(results[0].outputs[0].text, str)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    print("VLLM_TINY_QWEN_GENERATION_OK", flush=True)
    (ROOT / "logs" / "gpu-environment-verified.json").write_text(json.dumps(
        {"job_id": os.environ["SLURM_JOB_ID"], "gpu": device, "versions": versions,
         "checks": ["bf16", "flash_attention", "ray_gpu_worker", "nccl_single_rank",
                    "verl_imports", "compiled_entropy_backward", "vllm_tiny_qwen_generation"],
         "scope": "Environment smoke only; no full Qwen3B or dual-GPU training tested"}, indent=2))
    print("GPU_ENVIRONMENT_READY", flush=True)


if __name__ == "__main__":
    main()
