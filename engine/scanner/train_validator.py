import json
import os
import subprocess
import sys
import torch
from packaging import version

def check_cuda_memory():
    """Check if GPU has at least 30GB VRAM"""
    device_properties = torch.cuda.get_device_properties(0)
    total_memory_gb = device_properties.total_memory / (1024**3)
    if total_memory_gb < 30:
        print(f"ERROR: Insufficient VRAM. Detected: {total_memory_gb:.2f}GB, Required: 30GB")
        return False
    return True

def check_compute_capability():
    """Check CUDA compute capability"""
    device_properties = torch.cuda.get_device_properties(0)
    cc = device_properties.major * 10 + device_properties.minor
    if cc < 12:
        print(f"ERROR: Compute capability {cc} < 12.0 required for RTX 5090")
        return False
    return True

def check_flash_attn():
    """Check if flash-attn is installed and install if missing"""
    try:
        import flash_attn
        return True
    except ImportError:
        print("flash-attn not found. Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "flash-attn", "--no-build-isolation"])
            import flash_attn
            return True
        except Exception as e:
            print(f"Failed to install flash-attn: {e}")
            return False

def check_transformers_version():
    """Check if transformers version is sufficient"""
    try:
        import transformers
        if version.parse(transformers.__version__) < version.parse("4.40.0"):
            print(f"ERROR: transformers version {transformers.__version__} < 4.40.0 required")
            return False
        return True
    except ImportError:
        print("ERROR: transformers not found")
        return False

def test_vram_headroom():
    """Test VRAM headroom by allocating 28GB tensor"""
    try:
        # Allocate ~28GB tensor
        _ = torch.randn(28 * 1024**3 // 8, dtype=torch.bfloat16, device='cuda')
        torch.cuda.empty_cache()
        return True
    except torch.cuda.OutOfMemoryError:
        print("ERROR: Out of memory during VRAM headroom test")
        return False

def main():
    """Main validation function"""
    print("Validating training environment for RTX 5090 BF16 LoRA fine-tuning...")
    
    # Check all validations
    checks = [
        ("CUDA Memory", check_cuda_memory),
        ("Compute Capability", check_compute_capability),
        ("Flash Attention 2", check_flash_attn),
        ("Transformers Version", check_transformers_version),
        ("VRAM Headroom", test_vram_headroom)
    ]
    
    failed = []
    for name, check_func in checks:
        print(f"Checking {name}...", end=" ")
        try:
            if not check_func():
                print("FAILED")
                failed.append(name)
            else:
                print("PASSED")
        except Exception as e:
            print("FAILED")
            failed.append(name)
            print(f"  Error: {e}")
    
    if failed:
        print("\nValidation failed. Please fix the following issues:")
        for issue in failed:
            print(f"  - {issue}")
        print("\nSee README for troubleshooting instructions.")
        return 1
    
    # All checks passed, write config
    config = {
        "timestamp": torch.datetime.now().isoformat(),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3),
            "compute_capability": torch.cuda.get_device_properties(0).major * 10 + torch.cuda.get_device_properties(0).minor
        },
        "flash_attn_installed": True,
        "transformers_version": torch.__version__ if hasattr(torch, '__version__') else "unknown"
    }
    
    os.makedirs("config", exist_ok=True)
    with open("config/train_env.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("\nAll validations passed. Environment config saved to config/train_env.json")
    return 0

if __name__ == "__main__":
    sys.exit(main())