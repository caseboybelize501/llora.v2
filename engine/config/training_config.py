import json
import os

def create_training_config():
    """Create and save LoRA training configuration"""
    
    # LoRA configuration
    lora_config = {
        "r": 64,
        "lora_alpha": 128,
        "target_modules": [
            "q_proj",
            "k_proj", 
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM"
    }
    
    # Training hyperparameters
    training_args = {
        "output_dir": "./results",
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "bf16": True,
        "tf32": True,
        "optim": "adamw_torch_fused",
        "max_grad_norm": 1.0,
        "num_train_epochs": 3,
        "save_strategy": "steps",
        "save_steps": 500,
        "logging_steps": 10,
        "report_to": ["none"],
        "gradient_checkpointing": False,
        "remove_unused_columns": False,
        "torch_compile": True,
        "torch_compile_mode": "max-autotune",
        "save_total_limit": 2,
        "evaluation_strategy": "steps",
        "eval_steps": 500,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "dataloader_num_workers": 14,
        "dataloader_pin_memory": True,
        "dataloader_prefetch_factor": 4,
        "optim_args": {
            "zero_stage": 2,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True
            }
        }
    }
    
    config = {
        "lora_config": lora_config,
        "training_args": training_args
    }
    
    os.makedirs("config", exist_ok=True)
    with open("config/lora_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("Training configuration saved to config/lora_config.json")

if __name__ == "__main__":
    create_training_config()