import os
from pathlib import Path

import torch
from dataset import create_datasets
from transformers import (
    AutoProcessor,
    Qwen3_5ForConditionalGeneration,
    set_seed,
)
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling


MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ROOT = (
    "/home/oleg/extend_lerobot/lerobot/datasets/"
    "leyland_merged_500_with_success_reward"
)
OUTPUT_DIR = Path("/home/oleg/extend_lerobot/outputs/qwen35-success")


def main():
    set_seed(42)
    os.environ.setdefault("WANDB_PROJECT", "qwen35-success")

    train_dataset, eval_dataset = create_datasets(
        repo_id="local/leyland_merged_500_with_success_reward",
        root=DATASET_ROOT,
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")

    # Use BF16 on supported GPUs; otherwise use FP32.
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "right"

    # Make the processor consistently use Qwen's non-thinking mode.
    # Saving the processor below also saves this template.
    template = processor.chat_template
    processor.chat_template = (
        "{% set enable_thinking = false %}" + template
    )

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        attn_implementation="sdpa",
    )

    # Trainer handles device placement. Do not use device_map="auto".
    model.config.use_cache = False
    model.config.text_config.use_cache = False

    collator = DataCollatorForVisionLanguageModeling(
        processor=processor,
        completion_only_loss=True,
        max_length=None,
    )

    # Check that the collator produces supervised answer tokens.
    batch = collator([train_dataset[0]])
    answer_tokens = batch["labels"][0]
    answer_tokens = answer_tokens[answer_tokens != -100]

    if answer_tokens.numel() == 0:
        raise RuntimeError("The sample has no supervised answer tokens.")

    print(
        "Example training target:",
        processor.tokenizer.decode(
            answer_tokens.tolist(),
            skip_special_tokens=False,
        ),
    )
    del batch, answer_tokens

    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,

        
        
        args=SFTConfig(
            output_dir=str(OUTPUT_DIR),

            # Keep the lazy LeRobot wrapper and process each batch on demand.
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            completion_only_loss=True,
            max_length=None,
            packing=False,

            # Training.
            num_train_epochs=3,
            learning_rate=2e-5,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            per_device_train_batch_size=32,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=use_bf16,
            fp16=False,
            optim="adamw_torch",
            torch_compile=False,
            torch_compile_backend="inductor",
            torch_compile_mode="default",

            # Start with single-process video decoding.
            dataloader_num_workers=0,

            # Evaluate and checkpoint after each epoch.
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            prediction_loss_only=True,

            logging_steps=10,
            report_to="wandb",
            run_name=os.environ.get("WANDB_NAME", "qwen35-0.8b-leyland-success"),
            seed=42,
        ),
    )

    trainer.train()

    # load_best_model_at_end makes this the best checkpoint by eval loss.
    final_dir = OUTPUT_DIR / "final"
    trainer.save_model(str(final_dir))
    if trainer.is_world_process_zero():
        processor.save_pretrained(str(final_dir))

    print(f"Saved model and processor to {final_dir}")


if __name__ == "__main__":
    main()