"""Run NV-Reason-CT on one abdominal CT and write the reasoning report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "nvidia/NV-Reason-CT"
ANATOMY_REGION = "abdomen"
REASONING_PROMPT = "Provide a full reasoning analysis of this abdominal CT."


MAX_NEW_TOKENS = 2048


def generate_response(
    model,
    processor,
    ct_path: str,
    prompt_text: str,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    return generate_response_with_count(
        model, processor, ct_path, prompt_text, max_new_tokens=max_new_tokens
    )[0]


def generate_response_with_count(
    model,
    processor,
    ct_path: str,
    prompt_text: str,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[str, int]:
    """Return the decoded response and how many tokens were generated."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = processor(
        text=prompt,
        images3d=[ct_path],
        anatomy_region=ANATOMY_REGION,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    new_tokens = generated_ids[:, inputs.input_ids.shape[1] :]
    text = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return text, int(new_tokens.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="sdpa",
    ).eval().to(args.device)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    report, n_new = generate_response_with_count(
        model, processor, str(args.ct), REASONING_PROMPT
    )
    payload = {
        "new_tokens": n_new,
        "hit_token_limit": n_new >= MAX_NEW_TOKENS,
        "status": "ok",
        "model": MODEL_ID,
        "anatomy_region": ANATOMY_REGION,
        "prompt": REASONING_PROMPT,
        "report": report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(payload))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
