#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void attention_kernel(
    const float* Q,
    const float* K,
    float* output,
    int N,
    int D
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < D; i++) {
            sum += Q[row * D + i] * K[col * D + i];
        }
        output[row * N + col] = sum;
    }
}

torch::Tensor attention_cuda_forward(torch::Tensor Q, torch::Tensor K) {
    const auto N = Q.size(0);
    const auto D = Q.size(1);

    auto output = torch::zeros({N, N}, Q.options());

    const int TILE = 16;
    dim3 threads(TILE, TILE);
    dim3 blocks(
        (N + TILE - 1) / TILE,
        (N + TILE - 1) / TILE
    );

    attention_kernel<<<blocks, threads>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        D
    );

    return output;
}
