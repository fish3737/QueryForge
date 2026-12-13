"""Use one shared prompt and decoding budget for frozen/trained Qwen."""
import argparse
from pathlib import Path

from .common import PROCESSED, keyed_rows, sha256, write_json, write_jsonl
from .prompting import assistant_body, make_prefix, parse_response


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--queries", type=Path, default=PROCESSED / "test.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.max_new_tokens, args.max_prompt_tokens) < 1 or args.limit < 0:
        parser.error("Token/batch limits must be positive; --limit must be non-negative")
    meta_path = args.out.with_suffix(".meta.json")
    if not args.overwrite and (args.out.exists() or meta_path.exists()):
        parser.error("Output exists; choose a new --out or use --overwrite")
    rows = keyed_rows(args.queries)
    if args.limit:
        rows = rows[:args.limit]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU server or explicitly pass --device cpu")
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype,
                                                attn_implementation="sdpa").to(device)
    model.eval()
    prompts = [make_prefix(row) for row in rows]
    longest = max(len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts)
    if longest > args.max_prompt_tokens:
        raise ValueError(f"Longest prompt is {longest} tokens; increase --max-prompt-tokens")
    generated = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        batch_prompts = prompts[start:start + args.batch_size]
        inputs = tokenizer(batch_prompts, padding=True, truncation=False,
                           add_special_tokens=False, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, pad_token_id=tokenizer.pad_token_id)
        continuations = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:],
                                                skip_special_tokens=True)
        for row, prompt, continuation in zip(batch, batch_prompts, continuations):
            # The official prompt already opens <think>; restore this assistant prefill.
            response = assistant_body(prompt) + continuation
            query, error = parse_response(response)
            generated.append({"sample_id": row["sample_id"], "generated_text": response,
                              "rewritten_query": query, "parse_error": error})
        print(f"Generated {len(generated)}/{len(rows)}", flush=True)
    write_jsonl(args.out, generated)
    write_json(meta_path, {"model": args.model, "queries_sha256": sha256(args.queries),
                          "rows": len(rows), "batch_size": args.batch_size,
                          "max_new_tokens": args.max_new_tokens,
                          "max_prompt_tokens": args.max_prompt_tokens,
                          "decoding": "greedy", "seed": 42, "debug_limit": args.limit,
                          "prompt": "official sparse Amazon-C4 make_prefix, unchanged"})
    print("Predictions:", args.out.resolve())
