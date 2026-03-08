import os
import json
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import get_peft_model, LoraConfig, TaskType
from torch.utils.data import DataLoader
from accelerate import Accelerator
import logging
from datetime import datetime
import gc

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VRAMMonitorCallback:
    """Callback to monitor VRAM usage"""
    
    def __init__(self, log_steps=10):
        self.log_steps = log_steps
        self.step_count = 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_count += 1
        if self.step_count % self.log_steps == 0:
            vram_used = torch.cuda.memory_allocated(0) / (1024**3)
            logger.info(f"Step {self.step_count}: VRAM usage: {vram_used:.2f}GB")

class EvalCallback:
    """Callback for evaluation during training"""
    
    def __init__(self, eval_dataset, model, tokenizer, save_dir):
        self.eval_dataset = eval_dataset
        self.model = model
        self.tokenizer = tokenizer
        self.save_dir = save_dir
        self.best_eval_loss = float('inf')
        
    def on_evaluate(self, args, state, control, model, logs, **kwargs):
        eval_loss = logs.get('eval_loss', None)
        if eval_loss and eval_loss < self.best_eval_loss:
            self.best_eval_loss = eval_loss
            logger.info(f"New best eval loss: {eval_loss}")
            # Save checkpoint
            save_path = os.path.join(self.save_dir, f"checkpoint_{state.global_step}")
            model.save_pretrained(save_path)
            logger.info(f"Checkpoint saved to {save_path}")

def load_model_and_tokenizer():
    """Load base model and tokenizer"""
    model_name = "Qwen/Qwen3-Coder-30B"
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with full BF16 precision
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation="flash_attention_2"
    )
    
    return model, tokenizer

def setup_lora(model, lora_config):
    """Setup LoRA adapters"""
    peft_model = get_peft_model(model, lora_config)
    return peft_model

def load_and_prepare_data(train_path, val_path, tokenizer):
    """Load and prepare training data"""
    
    def format_chatml(example):
        # Format for chatML
        return {
            "text": f"<|im_start|>system\nYou are a helpful assistant.\n<|im_end|>\n<|im_start|>user\n{example['prompt']}\n<|im_end|>\n<|im_start|>assistant\n{example['response']}\n<|im_end|>\n"
        }
    
    train_dataset = load_dataset("json", data_files=train_path, split="train")
    val_dataset = load_dataset("json", data_files=val_path, split="train")
    
    train_dataset = train_dataset.map(format_chatml, remove_columns=train_dataset.column_names)
    val_dataset = val_dataset.map(format_chatml, remove_columns=val_dataset.column_names)
    
    return train_dataset, val_dataset

def main():
    """Main training function"""
    print("Starting BF16 LoRA fine-tuning...")
    
    # Load configurations
    with open("config/lora_config.json") as f:
        config = json.load(f)
    
    lora_config_data = config["lora_config"]
    train_args_data = config["training_args"]
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer()
    
    # Setup LoRA
    lora_config = LoraConfig(
        r=lora_config_data["r"],
        lora_alpha=lora_config_data["lora_alpha"],
        target_modules=lora_config_data["target_modules"],
        lora_dropout=lora_config_data["lora_dropout"],
        bias=lora_config_data["bias"],
        task_type=TaskType.CAUSAL_LM
    )
    
    model = setup_lora(model, lora_config)
    
    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=train_args_data["output_dir"],
        per_device_train_batch_size=train_args_data["per_device_train_batch_size"],
        gradient_accumulation_steps=train_args_data["gradient_accumulation_steps"],
        learning_rate=train_args_data["learning_rate"],
        lr_scheduler_type=train_args_data["lr_scheduler_type"],
        warmup_ratio=train_args_data["warmup_ratio"],
        bf16=train_args_data["bf16"],
        tf32=train_args_data["tf32"],
        optim=train_args_data["optim"],
        max_grad_norm=train_args_data["max_grad_norm"],
        num_train_epochs=train_args_data["num_train_epochs"],
        save_strategy=train_args_data["save_strategy"],
        save_steps=train_args_data["save_steps"],
        logging_steps=train_args_data["logging_steps"],
        report_to=train_args_data["report_to"],
        gradient_checkpointing=train_args_data["gradient_checkpointing"],
        remove_unused_columns=train_args_data["remove_unused_columns"],
        dataloader_num_workers=train_args_data["dataloader_num_workers"],
        dataloader_pin_memory=train_args_data["dataloader_pin_memory"],
        dataloader_prefetch_factor=train_args_data["dataloader_prefetch_factor"],
        save_total_limit=train_args_data["save_total_limit"],
        evaluation_strategy=train_args_data["evaluation_strategy"],
        eval_steps=train_args_data["eval_steps"],
        load_best_model_at_end=train_args_data["load_best_model_at_end"],
        metric_for_best_model=train_args_data["metric_for_best_model"],
        greater_is_better=train_args_data["greater_is_better"],
        # DeepSpeed specific args
        deepspeed="ds_config.json" if os.path.exists("ds_config.json") else None,
        # Torch compile
        torch_compile=train_args_data["torch_compile"],
        torch_compile_mode=train_args_data["torch_compile_mode"],
    )
    
    # Load and prepare data
    train_dataset, val_dataset = load_and_prepare_data(
        "datasets/training/train.jsonl", 
        "datasets/validation/validation.jsonl", 
        tokenizer
    )
    
    # Set up data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Setup callbacks
    vram_callback = VRAMMonitorCallback()
    
    # Setup trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[vram_callback]
    )
    
    # Start training
    logger.info("Starting training...")
    trainer.train()
    
    # Save final model
    final_save_path = os.path.join("adapters", "bf16_r64", f"final_checkpoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    trainer.save_model(final_save_path)
    logger.info(f"Final model saved to {final_save_path}")
    
    # Cleanup
    gc.collect()
    torch.cuda.empty_cache()
    
    print("Training completed successfully.")

if __name__ == "__main__":
    main()