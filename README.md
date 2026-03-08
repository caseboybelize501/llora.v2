# llora.v2 - BF16 LoRA Fine-Tuner for qwen3-coder

A full-precision BF16 LoRA fine-tuner for qwen3-coder:30b on RTX 5090 hardware.

## Hardware Requirements
- NVIDIA RTX 5090 with 32GB VRAM
- AMD Ryzen 9 7950X (16C/32T)
- 128GB DDR5 RAM
- 16TB NVMe storage

## Features
- Full BF16 precision LoRA fine-tuning (not QLoRA)
- Uses 32GB VRAM headroom for optimal training
- Flash Attention 2 support
- DeepSpeed CPU offloading for optimizer states
- Torch compile autotuning
- VRAM monitoring during training
- Automatic adapter merging and GGUF export

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run environment validation:
   ```bash
   python engine/scanner/train_validator.py
   ```

## Usage

### Training
```bash
python scripts/run_finetune.py --epochs 3 --merge
```

### Arguments
- `--dataset`: Path to training dataset
- `--rank`: LoRA rank (default: 64)
- `--epochs`: Number of training epochs (default: 3)
- `--resume-checkpoint`: Resume from checkpoint
- `--merge`: Merge adapter after training

## Project Structure
```
bf16-lora-finetuner/
├── config/
│   ├── train_env.json
│   └── lora_config.json
├── engine/
│   ├── scanner/train_validator.py
│   ├── config/training_config.py
│   ├── trainer/bf16_trainer.py
│   └── evaluator/adapter_eval.py
├── datasets/
│   ├── training/
│   └── validation/
├── adapters/bf16_r64/
├── models/merged/
├── reports/
├── scripts/
│   └── run_finetune.py
└── requirements.txt
```

## Training Configuration
- LoRA rank: 64 (higher rank enabled by 32GB VRAM)
- Batch size: 4 (per device), gradient accumulation: 8 (effective batch = 32)
- Learning rate: 2e-4
- Optimizer: AdamW with fused CUDA kernels
- BF16 training with TF32 enabled
- Flash Attention 2 for attention computation
- CPU offloading for optimizer states (128GB RAM available)
- Torch compile with max-autotune for kernel optimization

## Validation
The system automatically validates:
1. CUDA memory ≥ 30GB
2. Compute capability ≥ 12.0 (RTX 5090)
3. Flash Attention 2 installation
4. Transformers version ≥ 4.40.0
5. VRAM headroom test with 28GB allocation

## Evaluation & Merging
After training, if the adapter shows significant improvement:
1. Adapter is merged with base model
2. Merged model is exported to GGUF Q8_0 format
3. Detailed report is generated in reports/