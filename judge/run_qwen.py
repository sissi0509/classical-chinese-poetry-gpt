"""Judge step 2: an open model (Qwen) scores the same blind poems with the same judge/PROMPT.md.

Runs on an Explorer GPU (scripts/judge_qwen.sbatch). Two engines, same prompts and output:
  vllm - the fast serving engine (default)
  hf   - plain Hugging Face transformers (fallback if vLLM can't run on the GPU)
Greedy decoding (temperature 0), so a rerun gives the same scores. One poem per request.

Usage (from the repo root, on a GPU node):
    python -m judge.run_qwen --model /scratch/$USER/models/Qwen2.5-7B-Instruct --out judge/scores_qwen7b
"""
import argparse
import json
import re
from pathlib import Path

CRITERIA = ("sense", "coherence", "imagery", "feeling")


def messages_for(rubric, poem_id, poem):
    return [{"role": "system", "content": rubric},
            {"role": "user", "content": f"Score this poem. Answer with one JSON line only.\n{poem_id} {poem}"}]


def parse_answer(text, poem_id):
    """-> the score dict, or None if the answer has no valid JSON with 4 scores from 1 to 10."""
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            a = json.loads(m.group())
        except json.JSONDecodeError:
            continue
        if all(isinstance(a.get(c), (int, float)) and 1 <= a[c] <= 10 for c in CRITERIA):
            a["id"] = poem_id
            a["recognised"] = bool(a.get("recognised", False))
            return a
    return None


def generate_vllm(model, prompts, max_tokens, temperature):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="half", max_model_len=2048, gpu_memory_utilization=0.9)
    outs = llm.chat(prompts, SamplingParams(temperature=temperature, max_tokens=max_tokens))
    return [o.outputs[0].text for o in outs]


def generate_hf(model, prompts, max_tokens, temperature, batch_size=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16, device_map="cuda").eval()
    texts = []
    for i in range(0, len(prompts), batch_size):
        chats = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts[i:i + batch_size]]
        enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
        kw = dict(do_sample=True, temperature=temperature) if temperature > 0 else dict(do_sample=False)
        with torch.no_grad():
            out = lm.generate(**enc, max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id, **kw)
        texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="folder for scores.jsonl + raw.jsonl")
    ap.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16, help="hf engine: poems per generate call (smaller = less GPU memory)")
    args = ap.parse_args()
    rubric = Path("judge/PROMPT.md").read_text(encoding="utf-8")
    poems = [line.split(" ", 1) for line in Path("judge/blind.txt").read_text(encoding="utf-8").splitlines()]
    if args.engine == "vllm":
        generate = generate_vllm
    else:
        def generate(model, prompts, max_tokens, temperature):
            return generate_hf(model, prompts, max_tokens, temperature, batch_size=args.batch_size)
    texts = generate(args.model, [messages_for(rubric, i, p) for i, p in poems], args.max_tokens, 0.0)
    answers = [parse_answer(t, i) for t, (i, _) in zip(texts, poems)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers if a), encoding="utf-8")
    (out / "raw.txt").write_text("".join(f"{i}\t{json.dumps(t, ensure_ascii=False)}\n" for (i, _), t in zip(poems, texts)), encoding="utf-8")
    print(f"{sum(a is not None for a in answers)}/{len(poems)} poems scored -> {out}/scores.jsonl  (engine {args.engine})")


if __name__ == "__main__":
    main()
