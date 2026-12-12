import argparse
import json
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, Trainer, TrainingArguments, set_seed
from run import OUT, canonical, extract, prompt, read, score, split, submission

MODEL = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
ADAPTER = OUT / "mamay-lora" / "adapter"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "val", "test"])
    p.add_argument("--base", default=MODEL)
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    name = "mamay-lora-synthetic" if args.synthetic else "mamay-lora"
    adapter = OUT / name / "adapter"
    set_seed(42)
    fit, val = split()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = Gemma3ForConditionalGeneration.from_pretrained(args.base, quantization_config=quant,
             device_map={"": 0}, torch_dtype=dtype, attn_implementation="eager")
    def encode(r):
        msg = [{"role":"user", "content":prompt(r, "direct", fit)}]
        return tokenizer.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
    if args.stage == "train":
        model.model.vision_tower = None  # All examples are text-only.
        model.model.multi_modal_projector = None
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant":False})
        model.get_input_embeddings().to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
            target_modules=r".*language_model.*self_attn\.(q_proj|v_proj)", task_type="CAUSAL_LM"))
        examples = []
        from synthetic import generate
        extra = generate(384) if args.synthetic else []
        for row in fit + extra:
            ids = encode(row)
            target = tokenizer.encode("Відповідь: " + canonical(row["answer"]) + "<end_of_turn>",
                                      add_special_tokens=False)
            examples.append(dict(input_ids=ids + target, attention_mask=[1]*(len(ids)+len(target)),
                                 labels=[-100]*len(ids) + target))
        model.config.use_cache = False
        trainer = Trainer(model=model, train_dataset=examples, args=TrainingArguments(
            output_dir=str(OUT/"training"), per_device_train_batch_size=1, gradient_accumulation_steps=8,
            num_train_epochs=1, learning_rate=.0001, warmup_ratio=.05, logging_steps=20, seed=42,
            bf16=dtype == torch.bfloat16, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant":False}, report_to="none", save_strategy="no"))
        trainer.train()
        model.peft_config["default"].base_model_name_or_path = MODEL
        model.save_pretrained(adapter)
        tokenizer.save_pretrained(adapter)
        return
    model = PeftModel.from_pretrained(model, adapter).eval()
    tokenizer.padding_side = "left"
    rows = val if args.stage == "val" else read("test.csv")
    folder = OUT / name / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    recs = {}
    log = folder / "generations.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            recs[rec["id"]] = rec
    pending = [r for r in rows if r["id"] not in recs]
    with torch.inference_mode(), log.open("a", encoding="utf-8") as f:
        for start in range(0,len(pending),4):
            batch = pending[start:start+4]
            tokens = tokenizer.pad({"input_ids":[encode(r) for r in batch]},return_tensors="pt").to("cuda")
            out = model.generate(**tokens, do_sample=False, max_new_tokens=64)
            texts = tokenizer.batch_decode(out[:,tokens.input_ids.shape[1]:], skip_special_tokens=True)
            for row, reply in zip(batch,texts):
                rec = dict(id=row["id"], reply=reply, prediction=extract(reply))
                f.write(json.dumps(rec, ensure_ascii=False)+"\n")
                recs[row["id"]] = rec
            f.flush()
    if args.stage == "val":
        score(rows, recs, folder)
    else:
        submission(rows, recs, folder)


if __name__ == "__main__":
    main()
