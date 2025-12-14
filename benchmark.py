import torch
import time
from attention import custom_attention

def benchmark():
    device = "cuda"
    N = 256
    D = 128

    Q = torch.randn(N, D, device=device)
    K = torch.randn(N, D, device=device)

    # Warm-up
    for _ in range(10):
        _ = custom_attention(Q, K)
        _ = torch.matmul(Q, K.T)

    torch.cuda.synchronize()
    start = time.time()
    out_custom = custom_attention(Q, K)
    torch.cuda.synchronize()
    custom_time = time.time() - start

    torch.cuda.synchronize()
    start = time.time()
    out_torch = torch.matmul(Q, K.T)
    torch.cuda.synchronize()
    torch_time = time.time() - start

    max_diff = (out_custom - out_torch).abs().max().item()

    print(f"Custom CUDA time: {custom_time:.6f}s")
    print(f"PyTorch time:     {torch_time:.6f}s")
    print(f"Max difference:   {max_diff}")

if __name__ == "__main__":
    benchmark()
