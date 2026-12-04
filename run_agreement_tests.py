#!/usr/bin/env python3
"""Re-run query-blind common-ground memory experiments on the development pilot.

Requires a CUDA GPU and transformers, torch, accelerate, bitsandbytes. Use
--dry-run to validate the data and oracle states without loading a model.
Historical notebooks/results are not modified by this script.
"""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from agreement_state import (apply_events, current_referent, detect_explicit_proposals,
                             fit_state, render_state, status_prompt)

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


def load_dialogues(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate dialogue IDs")
    for row in rows:
        if len(row["dialogue"]) != 24 or len(row["update_blocks"]) != 4:
            raise ValueError(f"Unexpected structure for {row['id']}")
    return rows


def block_text(block):
    return "\n".join(f"{turn['turn']}. {turn['speaker']}: {turn['text']}" for turn in block)


def oracle_events(row, pairs, require_main=True):
    """Gold-state diagnostic only; these labels must never enter predicted prompts."""
    init = row["evidence_turns"]["initial_proposal"]
    late = row["evidence_turns"]["alternative_proposal"]
    statuses = {"accepted": "C", "rejected": "R", "unresolved": "P", "revised": "C"}
    by_turn = {p[4]: p for p in pairs}
    if require_main and (init not in by_turn or late not in by_turn):
        raise ValueError(f"Gold proposal not detected in {row['id']} (turns {sorted(by_turn)})")
    events = []
    for label, entity, speaker, responder, p, r, _, _ in pairs:
        status = statuses[row["condition"]] if p == init else ("C" if row["condition"] == "revised" else "P") if p == late else "C"
        events.append((label, entity, speaker, responder, status, p, r))
    return events


def prepare_dataset(rows):
    pairs = {}
    oracles = {}
    for row in rows:
        per_block = [detect_explicit_proposals(block_text(block), row["entities"])
                     for block in row["update_blocks"]]
        pairs[row["id"]] = per_block
        events = oracle_events(row, [p for block in per_block for p in block])
        state = apply_events([], events)
        gold = row["gold"]["current_shared_referent"]
        actual = current_referent(state, row["target_label"]) or "UNRESOLVED"
        if actual != gold:
            raise ValueError(f"Oracle state disagreement for {row['id']}: {actual} != {gold}")
        oracles[row["id"]] = state
    return pairs, oracles


def load_model():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is needed; use --dry-run for CPU validation")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, device_map={"": 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)).eval()
    return tokenizer, model


class Qwen:
    def __init__(self, tokenizer, model, batch_size):
        self.tokenizer, self.model, self.batch_size = tokenizer, model, batch_size
        self.calls = Counter()

    def count(self, s):
        return len(self.tokenizer.encode(s, add_special_tokens=False))

    def chat(self, prompt):
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                   tokenize=False, add_generation_prompt=True)

    def generate(self, prompts, max_new_tokens=160):
        import torch
        outputs = []
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start:start + self.batch_size]
            inputs = self.tokenizer([self.chat(p) for p in batch],
                add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = self.model.generate(**inputs, do_sample=False,
                    max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
            texts = self.tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                               skip_special_tokens=True)
            outputs.extend(s.strip() for s in texts)
        self.calls["generated_prompts"] += len(prompts)
        return outputs

    def classify(self, prompts):
        """Constrained three-way classification: select C/R/P by next-token logit.

        No seven-field free-form generation, turn guessing, or output parser.
        """
        import torch
        choices = ("C", "R", "P")
        ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in choices]
        if not all(len(seq) == 1 for seq in ids):
            raise RuntimeError("C/R/P are not single tokens for this tokenizer")
        answer_ids = [seq[0] for seq in ids]
        outputs = []
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start:start + self.batch_size]
            inputs = self.tokenizer([self.chat(p) for p in batch],
                add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = self.model(**inputs).logits[:, -1, answer_ids]
                indices = logits.argmax(dim=-1).tolist()
            outputs.extend(choices[i] for i in indices)
        self.calls["classified_pairs"] += len(prompts)
        return outputs


def trim_prose(text, budget, qwen):
    ids = qwen.tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget:
        return text
    return qwen.tokenizer.decode(ids[:budget], skip_special_tokens=True).strip()


def prose_prompt(old_memory, new_block, grounded, budget):
    if grounded:
        instructions = ("Keep the current mutually accepted referent for each label, who accepted it, "
            "the original proposal, pending alternatives, rejections and revisions. "
            "A proposal alone must not overwrite an earlier accepted convention. ")
    else:
        instructions = "Summarize important conversational information for future questions. "
    return (f"Update the previous summary using only it and the next dialogue block. {instructions}"
            f"Write concise prose under {budget} tokens. No future questions are available.\n"
            f"Previous summary:\n{old_memory or '(empty)'}\nNew block:\n{new_block}\nUpdated summary:")


def answer_prompt(memory, row, question):
    choices = "\n".join(f"- {entity}" for entity in row["entities"])
    return ("Answer the question from the MEMORY ONLY. A proposed or pending replacement "
        "does not establish a shared meaning; use only accepted conventions. "
        "Return the requested entity, UNRESOLVED, or status exactly, with no explanation.\n\n"
        f"DIALOGUE MEMORY:\n{memory}\n\nCANDIDATE ENTITIES:\n{choices}\n\n"
        f"QUESTION:\n{question['text']}")


def run(rows, pairs, oracles, budget, qwen, output):
    ids = [row["id"] for row in rows]
    neutral = {id_: "" for id_ in ids}
    grounded = {id_: "" for id_ in ids}
    predicted = {id_: [] for id_ in ids}
    diagnostics = Counter()
    with (output / f"memory_log_{budget}.jsonl").open("w") as log:
        for step in range(4):
            blocks = {r["id"]: block_text(r["update_blocks"][step]) for r in rows}
            for method, memories, aware in (("neutral", neutral, False), ("grounding_aware", grounded, True)):
                prompts = [prose_prompt(memories[i], blocks[i], aware, budget) for i in ids]
                texts = qwen.generate(prompts, max_new_tokens=min(384, budget + 32))
                for i, text in zip(ids, texts):
                    memories[i] = trim_prose(text, budget, qwen)
            jobs = [(r["id"], p) for r in rows for p in pairs[r["id"]][step]]
            prompts = [status_prompt(p[6], p[7], render_state(predicted[i])) for i, p in jobs]
            labels = qwen.classify(prompts)
            for (i, pair), status in zip(jobs, labels):
                event = (*pair[:4], status, pair[4], pair[5])
                predicted[i] = fit_state(apply_events(predicted[i], [event]), qwen.count, budget)
                diagnostics[f"classified_{status}"] += 1
                # Gold is used only for offline diagnostics, never in the
                # classification prompt or predicted state update.
                row = next(r for r in rows if r["id"] == i)
                oracle_event = oracle_events(row, [pair], require_main=False)[0]
                diagnostics["status_total"] += 1
                diagnostics["status_correct"] += int(status == oracle_event[4])
                diagnostics[f"gold_{oracle_event[4]}_pred_{status}"] += 1
            for r in rows:
                i = r["id"]
                log.write(json.dumps({"id":i,"update":step+1,
                    "neutral":neutral[i],"grounding_aware":grounded[i],
                    "predicted_state":render_state(predicted[i])})+"\n")
    # Oracle is an incremental gold-update diagnostic, not a final-history
    # rebuild that could recover evidence previously dropped by compression.
    oracle_incremental = {i: [] for i in ids}
    for step in range(4):
        for row in rows:
            i = row["id"]
            block_pairs = pairs[i][step]
            gold_events = oracle_events(row, block_pairs, require_main=False) if block_pairs else []
            oracle_incremental[i] = fit_state(
                apply_events(oracle_incremental[i], gold_events), qwen.count, budget)
    memories = {
        "neutral_recursive_prose": neutral,
        "grounding_aware_prose": grounded,
        "predicted_agreement_state": {i:render_state(predicted[i]) for i in ids},
        "oracle_agreement_state": {i:render_state(oracle_incremental[i]) for i in ids},
    }
    jobs = [(name, r, question, memories[name][r["id"]])
            for name in memories for r in rows for question in r["questions"]]
    prompts = [answer_prompt(memory, r, question) for _, r, question, memory in jobs]
    answers = qwen.generate(prompts, max_new_tokens=24)
    with (output / f"predictions_{budget}.jsonl").open("w") as f:
        for (name, row, question, memory), answer in zip(jobs, answers):
            f.write(json.dumps({"id":row["id"],"question_type":question["type"],
                "prediction":answer,"method":name,"memory_tokens":qwen.count(memory),"budget":budget})+"\n")
    report = {"budget":budget,"dialogues":len(rows),"checkpoint":MODEL_ID,
              "revision":MODEL_REVISION,"calls":dict(qwen.calls),"diagnostics":dict(diagnostics),
              "mean_memory_tokens":{name:round(statistics.mean(qwen.count(m) for m in mem.values()),2)
                                     for name,mem in memories.items()}}
    (output / f"metadata_{budget}.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("pilot_development.jsonl"))
    parser.add_argument("--output",type=Path,default=Path("pilot_rerun"))
    parser.add_argument("--budget",type=int,choices=(128,256,512),default=256)
    parser.add_argument("--families",type=int,default=80,help="Dev-only subset, never sample held-out data")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--dry-run",action="store_true",help="Validate proposal detection and oracle state without GPU")
    args=parser.parse_args()
    rows=load_dialogues(args.data)
    selected=set(r["family_id"] for r in rows)
    selected=set(sorted(selected)[:args.families])
    rows=[r for r in rows if r["family_id"] in selected]
    if not rows or any(r.get("split")!="development" for r in rows):
        raise ValueError("Use development-only scenarios; reserve held-out families for final evaluation")
    pairs,oracles=prepare_dataset(rows)
    print(json.dumps({"dialogues":len(rows),"candidate_pairs":sum(len(p) for blocks in pairs.values() for p in blocks),
                      "oracle_active_correct":len(oracles)},indent=2))
    if args.dry_run:
        return
    tok,model=load_model()
    qwen=Qwen(tok,model,args.batch_size)
    args.output.mkdir(parents=True,exist_ok=True)
    print(json.dumps(run(rows,pairs,oracles,args.budget,qwen,args.output),indent=2))

if __name__=="__main__":
    main()
