"""Train, evaluate, or use a Nemotron help-desk routing adapter."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = "nvidia/Nemotron-Mini-4B-Instruct"
REVISION = "791833e92ebddb0bc2c1007f6d2b6764f886a2ae"
QUEUES = ["identity", "network", "hardware", "software"]
CODES = "ABCD"
QUEUE_PROMPT = ("Route the IT ticket to one queue. A = identity and access, "
          "B = network connectivity, C = physical hardware, D = application software. ")
ANSWER_FORMAT = "Answer with the letter alone."
SYSTEM = QUEUE_PROMPT + ANSWER_FORMAT


REVIEW = {
    "clarify": "Ask for the affected service, symptoms, and any error message.",
    "split_request": "Separate the independent issues and route each ticket.",
    "out_of_scope": "Review the request for referral outside IT.",
}
TRIAGE_SYSTEM = QUEUE_PROMPT + (
    "For requests that need human review use E = insufficient detail, "
    "F = multiple independent issues needing different queues, or G = outside IT. "
    "Multiple symptoms of one problem can still go to one queue. "
) + ANSWER_FORMAT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate", "predict", "train-triage", "evaluate-triage", "triage"])
    parser.add_argument("--ticket")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    triage = "triage" in args.action
    labels = QUEUES + list(REVIEW) if triage else QUEUES
    args.adapter = args.adapter or ROOT / ("triage_adapter" if triage else "adapter")
    if args.epochs < 1 or (args.action in {"predict", "triage"} and not (args.ticket or "").strip()):
        parser.error("Use positive epochs and supply --ticket for prediction.")

    torch.manual_seed(42)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    local = ROOT / ".work/base"
    source = local if (local / "pytorch_model.bin").is_file() else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=REVISION, dtype=torch.float32 if device == "cpu" else torch.bfloat16
    ).to(device)
    encoded = [tokenizer.encode(code, add_special_tokens=False) for code in (CODES + "EFG" if triage else CODES)]
    if any(len(ids) != 1 for ids in encoded):
        raise ValueError("Each queue code must encode as one token.")
    candidates = [ids[0] for ids in encoded]
    with (ROOT / "tickets.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))

    if triage:
        with (ROOT / "triage.tsv").open() as stream:
            rows.extend(csv.DictReader(stream, delimiter="\t"))

    def logits(ticket):
        messages = [{"role": "system", "content": TRIAGE_SYSTEM if triage else SYSTEM}, {"role": "user", "content": ticket}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        if inputs.input_ids.shape[1] > model.config.max_position_embeddings:
            raise ValueError("Ticket exceeds the model context window.")
        hidden = model.get_base_model() if isinstance(model, PeftModel) else model
        state = hidden.model(**inputs, use_cache=False).last_hidden_state[:, -1]
        return hidden.lm_head(state).float()

    @torch.inference_mode()
    def predict(ticket):
        return labels[logits(ticket)[0, candidates].argmax().item()]

    def evaluate():
        model.eval()
        results = [{"expected": r["queue"], "predicted": predict(r["ticket"]), "ticket": r["ticket"]}
                   for r in rows if r["split"] == "test"]
        correct = sum(r["expected"] == r["predicted"] for r in results)
        report = {"correct": correct, "count": len(results), "accuracy": correct / len(results), "tickets": results}

        if triage:
            routed = [r for r in results if r["predicted"] in QUEUES]
            needs_review = [r for r in results if r["expected"] in REVIEW]
            report["auto_routed"] = len(routed)
            report["correct_auto_routes"] = sum(r["predicted"] == r["expected"] for r in routed)
            report["review_needed"] = len(needs_review)
            report["review_caught"] = sum(r["predicted"] in REVIEW for r in needs_review)
        return report

    if args.action in {"train", "train-triage"}:
        baseline = evaluate()
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                                 target_modules=["q_proj", "v_proj"]))
        model.peft_config["default"].base_model_name_or_path = MODEL
        model.peft_config["default"].revision = REVISION
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0002)
        train = [r for r in rows if r["split"] == "train"]
        for epoch in range(args.epochs):
            model.train()
            rng.shuffle(train)
            for row in train:
                optimizer.zero_grad()
                target = candidates[labels.index(row["queue"])]
                loss = torch.nn.functional.cross_entropy(logits(row["ticket"]), torch.tensor([target], device=device))
                loss.backward()
                optimizer.step()
            print(f"Finished epoch {epoch + 1}", flush=True)
        model.save_pretrained(args.adapter)
        report = {"base": baseline, "adapter": evaluate()}
        (args.adapter / "metrics.json").write_text(json.dumps(report, indent=2))
        print({name: result["accuracy"] for name, result in report.items()})
    else:
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        if args.action == "triage":
            label = predict(args.ticket)
            if label in REVIEW:
                decision = {"action": "review", "reason": label, "next_step": REVIEW[label]}
            else:
                decision = {"action": "route", "queue": label}
            print(json.dumps(decision, indent=2))
        elif args.action == "predict":
            print(predict(args.ticket))
        else:
            print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
