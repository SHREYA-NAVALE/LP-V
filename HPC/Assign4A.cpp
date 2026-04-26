// Write a CUDA Program for : 
// 1. Addition of two large vectors 
// 2. Matrix Multiplication using CUDA C 


//nvcc --version
//File.cu

#include <iostream>
using namespace std;

__global__ void vectorAdd(int *A, int *B, int *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    int n = 10;
    int size = n * sizeof(int);

    int A[10], B[10], C[10];

    // Initialize
    for(int i = 0; i < n; i++) {
        A[i] = i;
        B[i] = i * 2;
    }

    int *d_A, *d_B, *d_C;

    // Allocate memory on GPU
    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    // Copy to GPU
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    // Launch kernel
    vectorAdd<<<1, n>>>(d_A, d_B, d_C, n);

    // Copy back to CPU
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

    // Print result
    cout << "Result: ";
    for(int i = 0; i < n; i++)
        cout << C[i] << " ";

    // Free memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}

// nvcc vector_add.cu 
// ./a.out