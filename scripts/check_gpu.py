import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print("GPU:", gpu.name)
    print("VRAM:", round(gpu.total_memory / 1024**3, 1), "GB")

    # Small test: multiply two matrices on the GPU
    x = torch.rand(1000, 1000, device="cuda")
    y = x @ x
    print("Test on GPU worked, result is on:", y.device)
else:
    print("No GPU found by PyTorch, so training would run on the CPU.")
    if "+cpu" in torch.__version__:
        print("You have the CPU-only build of PyTorch. Reinstall it with the")
        print("CUDA command from https://pytorch.org/get-started/locally/")
