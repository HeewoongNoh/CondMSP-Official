"""Train the PP, joint-condition, or SOP adapter using the shared SFT trainer."""
import argparse
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from condmsp.settings import MODEL_NAME, TRAINING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TRAINING, required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, set_seed
    from peft import LoraConfig
    from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

    torch.set_num_threads(1)
    set_seed(args.seed)
    config = TRAINING[args.task]
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if config["effective_batch"] % world_size:
        raise ValueError("The GPU count must divide the task's effective batch size")
    output = Path(args.output)
    checkpoints = sorted(output.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("Use a new output directory or explicitly request --resume")
    if args.resume and not checkpoints:
        raise ValueError("No checkpoint found for --resume")

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                     bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=quantization, torch_dtype=dtype,
        device_map={"": int(os.environ.get("LOCAL_RANK", 0))}, low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.config.pad_token_id = tokenizer.pad_token_id
    if (model.get_input_embeddings().weight.size(0) != len(tokenizer)
            or model.get_output_embeddings().weight.size(0) != len(tokenizer)):
        model.resize_token_embeddings(len(tokenizer))
    model.tie_weights()

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      bias="none", task_type="CAUSAL_LM")
    collator = DataCollatorForCompletionOnlyLM(
        response_template="<|start_header_id|>assistant<|end_header_id|>\n\n",
        tokenizer=tokenizer, ignore_index=-100)

    def dataset(path):
        data = load_dataset("json", data_files=path, split="train")
        def format_example(example):
            conversation = example["messages"]
            if not conversation or conversation[-1]["role"] != "assistant":
                raise ValueError("Training conversations must end with an assistant response")
            return {"text": tokenizer.apply_chat_template(conversation, tokenize=False)}
        return data.map(format_example, remove_columns=data.column_names)

    training_args = TrainingArguments(
        output_dir=args.output, seed=args.seed, data_seed=args.seed,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["effective_batch"] // world_size,
        num_train_epochs=3, learning_rate=config["learning_rate"],
        lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=1, save_steps=200, eval_strategy="steps", eval_steps=200,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        ddp_find_unused_parameters=False, optim="paged_adamw_8bit",
        weight_decay=0.0, max_grad_norm=1.0, logging_first_step=True,
        save_total_limit=3, report_to=["none"])
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, peft_config=lora,
        train_dataset=dataset(args.train), eval_dataset=dataset(args.valid),
        dataset_text_field="text", data_collator=collator, args=training_args)
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if args.resume else None)
    trainer.save_model()


if __name__ == "__main__":
    main()
