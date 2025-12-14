#include <torch/extension.h>
#include <vector>

torch::Tensor attention_cuda_forward(torch::Tensor Q, torch::Tensor K);

std::vector<torch::Tensor> attention_forward(torch::Tensor Q, torch::Tensor K) {
    return {attention_cuda_forward(Q, K)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &attention_cuda_forward, "Attention forward (CUDA)");
}