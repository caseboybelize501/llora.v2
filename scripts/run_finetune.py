import argparse
import sys
import os

def setup_directories():
    """Setup required directories"""
    dirs = [
        "config",
        "adapters/bf16_r64",
        "models/merged",
        "reports",
        "datasets/training",
        "datasets/validation",
        "cache/torch_compile"
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def main():
    """Main entry point for the training pipeline"""
    parser = argparse.ArgumentParser(description="BF16 LoRA Fine-tuner for qwen3-coder")
    parser.add_argument("--dataset", type=str, default="default", help="Dataset path")
    parser.add_argument("--rank", type=int, default=64, help="LoRA rank")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--resume-checkpoint", type=str, help="Checkpoint to resume from")
    parser.add_argument("--merge", action="store_true", help="Merge adapter after training")
    
    args = parser.parse_args()
    
    # Setup directories
    setup_directories()
    
    # Validate environment
    try:
        import engine.scanner.train_validator
        result = engine.scanner.train_validator.main()
        if result != 0:
            print("Environment validation failed. Exiting.")
            return
    except Exception as e:
        print(f"Failed to validate environment: {e}")
        return
    
    # Create training config
    try:
        import engine.config.training_config
        engine.config.training_config.create_training_config()
    except Exception as e:
        print(f"Failed to create training config: {e}")
        return
    
    # Run training
    try:
        import engine.trainer.bf16_trainer
        engine.trainer.bf16_trainer.main()
    except Exception as e:
        print(f"Training failed: {e}")
        return
    
    # Evaluate and merge if requested
    if args.merge:
        try:
            import engine.evaluator.adapter_eval
            engine.evaluator.adapter_eval.main()
        except Exception as e:
            print(f"Merge evaluation failed: {e}")

if __name__ == "__main__":
    main()