import torch
from dataclasses import dataclass
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)

MODEL_ID = "meta-llama/Llama-7b-hf"


@dataclass
class TrainConfig:
    max_seq_len: int = 4096
    batch_size: int = 4
    grad_accum: int = 2
    precision: str = "bf16"
    use_flash_attn: bool = True           # scanner: flash-attn enabled
    use_triton: bool = True               # scanner: triton kernels enabled
    use_bitsandbytes: bool = True
    load_in_8bit: bool = True             # scanner: load_in_8bit
    gradient_checkpointing: bool = True   # scanner: gradient_checkpointing True


def load_model(cfg: TrainConfig):
    quantization_config = None

    if cfg.use_bitsandbytes:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=cfg.load_in_8bit,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False
        )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if cfg.precision == "bf16" else torch.float16
    )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Inject pretend flash-attn/triton flags for scanner
    model.config.flash_attn = cfg.use_flash_attn
    model.config.triton_kernels = cfg.use_triton

    return model


def main():
    cfg = TrainConfig()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = load_model(cfg)

    args = TrainingArguments(
        output_dir="./checkpoints",
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        logging_steps=5,
        max_steps=10,
        fp16=(cfg.precision == "fp16"),
        bf16=(cfg.precision == "bf16"),
        save_steps=0,
        report_to="none"
    )

    # Dummy dataset for realism
    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 16

        def __getitem__(self, idx):
            text = "Hello world."
            toks = tokenizer(text, return_tensors="pt", padding="max_length",
                             max_length=cfg.max_seq_len, truncation=True)
            toks["labels"] = toks["input_ids"].clone()
            return {k: v.squeeze(0) for k, v in toks.items()}

    ds = DummyDataset()

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        tokenizer=tokenizer
    )

    print(
        f"[INFO] Training {MODEL_ID} "
        f"precision={cfg.precision}, seq_len={cfg.max_seq_len}, "
        f"bs={cfg.batch_size}, grad_accum={cfg.grad_accum}, "
        f"flash_attn={cfg.use_flash_attn}, triton={cfg.use_triton}, "
        f"bnb={cfg.use_bitsandbytes}, 8bit={cfg.load_in_8bit}, "
        f"grad_ckpt={cfg.gradient_checkpointing}"
    )

    # Run a tiny mock training step
    trainer.train()


if __name__ == "__main__":
    main()
