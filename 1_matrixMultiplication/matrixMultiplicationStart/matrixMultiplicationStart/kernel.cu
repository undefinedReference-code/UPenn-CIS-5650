#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include<iostream>

void MatrixMultiplyOnHost(float* M, float* N, float* P, int width) 
{ 
    for (int i = 0; i < width; ++i)
    {
        for (int j = 0; j < width; ++j)
        {
            float sum = 0;
            for (int k = 0; k < width; ++k)
            {
                float a = M[i * width + k];
                float b = N[k * width + j];
                sum += a * b;
                
                P[i * width + j] = sum;
            }
        }
    }
}

void PrintMatrix(float* matrix, int width) {
    std::cout << "The " << width << "x" << width << " matrix (Row-Major Order) is:\n";
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < width; ++j) {
            std::cout << matrix[i * width + j] << "\t";
        }
        std::cout << std::endl;
    }
}

void GenerateMatrixElm(float* matrix, int width) {
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < width; ++j) {
            matrix[i * width + j] = std::rand() % 100; // 生成0-99的随机数
        }
    }
}

__global__ void MatrixMultiplyKernel(const float* devM, const float* devN,
    float* devP, const int width)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    // Initialize accumulator to 0
    float pValue = 0;
    // Multiply and add
    for (int k = 0; k < width; k++) {
        float m = devM[ty * width + k];
        float n = devN[k * width + tx];
        pValue += m * n;
    }
    // Write value to device memory - each thread has unique index to write to
    devP[ty * width + tx] = pValue;
}

void MatrixMultiplyOnDevice(float* hostP, const float* hostM, const float* hostN, const int width)
{
    int sizeInBytes = width * width * sizeof(float);
    float* devM, * devN, * devP;
    // AllocateMandNon device
    cudaMalloc((void**)&devM, sizeInBytes);
    cudaMalloc((void**)&devN, sizeInBytes);
    // AllocateP
    cudaMalloc((void**)&devP, sizeInBytes);

    // CopyMandNfromhostto device
    cudaMemcpy(devM, hostM, sizeInBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(devN, hostN, sizeInBytes, cudaMemcpyHostToDevice);

    // Call the kernel here
    dim3 threads(width, width);
    dim3 blocks(1, 1);

    // Launch the kernel
    MatrixMultiplyKernel<<<blocks, threads>>>(devM, devN, devP, width);

    // CopyPmatrixfromdeviceto host
    cudaMemcpy(hostP, devP, sizeInBytes, cudaMemcpyDeviceToHost);
    // Freeallocatedmemory
    cudaFree(devM);    cudaFree(devN);    cudaFree(devP);
}


int main() {
    const int width = 4;
    const int totalElements = width * width;

    float* matrixA = new float[totalElements];
    float* matrixB = new float[totalElements];
    float* matrixC = new float[totalElements];

    GenerateMatrixElm(matrixA, width);
    GenerateMatrixElm(matrixB, width);

    MatrixMultiplyOnHost(matrixA, matrixB, matrixC, width);
    PrintMatrix(matrixC, width);
    MatrixMultiplyOnDevice(matrixA, matrixB, matrixC, width);
    PrintMatrix(matrixC, width);
    
}