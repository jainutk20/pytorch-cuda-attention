import torch
import attention_cuda

def custom_attention(Q, K):
    """
    Compute attention-style scores = Q @ K^T using a custom CUDA kernel.
    """
    assert Q.is_cuda and K.is_cuda
    return attention_cuda.forward(Q, K)