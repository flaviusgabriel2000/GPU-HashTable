#include <iostream>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <ctime>
#include <sstream>
#include <string>
#include "test_map.hpp"
#include "gpu_hashtable.hpp"

using namespace std;

/*
Allocate CUDA memory only through glbGpuAllocator
cudaMalloc -> glbGpuAllocator->_cudaMalloc
cudaMallocManaged -> glbGpuAllocator->_cudaMallocManaged
cudaFree -> glbGpuAllocator->_cudaFree
*/

/**
 * Function constructor GpuHashTable
 * Performs init
 * Example on using wrapper allocators _cudaMalloc and _cudaFree
 */
GpuHashTable::GpuHashTable(int size) {
	uint32_t blocksNo = size / blockSize;
 
	if (size % blockSize) 
  		blocksNo++;

	// Allocate memory for the hash table and zeroize it
	glbGpuAllocator->_cudaMalloc((void **)&(GpuHashTable::hashTable), size * sizeof(HashTable));
	DIE(cudaSuccess != cudaGetLastError(), "_cudaMalloc");
	cudaMemset(GpuHashTable::hashTable, defaultKey, size * sizeof(HashTable));
	DIE(cudaSuccess != cudaGetLastError(), "cudaMemset");

	GpuHashTable::tableSize = size;
	GpuHashTable::insertedPairsNo = 0;
}

/**
 * Function desctructor GpuHashTable
 */
GpuHashTable::~GpuHashTable() {
	glbGpuAllocator->_cudaFree(GpuHashTable::hashTable);
}

/**
 * Function reshape
 * Performs resize of the hashtable based on load factor
 */
void GpuHashTable::reshape(int numBucketsReshape) {
	// Initialize a bigger hash table and zeroize it
	HashTable *reshapedHashTable;

	glbGpuAllocator->_cudaMalloc((void **)&reshapedHashTable, numBucketsReshape * sizeof(HashTable));
	DIE(cudaSuccess != cudaGetLastError(), "_cudaMalloc");
	cudaMemset(reshapedHashTable, defaultKey, numBucketsReshape * sizeof(HashTable));
	DIE(cudaSuccess != cudaGetLastError(), "cudaMemset");


	uint32_t blocksNo = GpuHashTable::tableSize / blockSize;
	if (GpuHashTable::tableSize % blockSize)
		blocksNo++;

	// Copy the pairs to the new hash table
	reshapeHashTable<<<blocksNo, blockSize>>>(GpuHashTable::hashTable, GpuHashTable::tableSize,
												reshapedHashTable, (uint32_t)numBucketsReshape);
	cudaDeviceSynchronize();

	// Free the old hash table and make it point to the bigger one
	glbGpuAllocator->_cudaFree(GpuHashTable::hashTable);
	GpuHashTable::hashTable = reshapedHashTable;
	GpuHashTable::tableSize = numBucketsReshape;
}

/**
 * Function insertBatch
 * Inserts a batch of key:value, using GPU and wrapper allocators
 */
bool GpuHashTable::insertBatch(int *keys, int* values, int numKeys) {
	// Before inserting a batch, we need to make sure we don't exceed the
	// load factor. If we do, we need to reshape the hash table
	float currentLoadFactor = (float)(GpuHashTable::insertedPairsNo + numKeys) / GpuHashTable::tableSize;
	if (currentLoadFactor > maxLoadFactor)
		GpuHashTable::reshape(1.5 * GpuHashTable::tableSize);

	uint32_t blocksNo = numKeys / blockSize;
 
	if (numKeys % blockSize) 
  		blocksNo++;

	// Allocate memory for device arrays and copy the contents from Host to Device
	uint32_t *deviceK = 0;
	uint32_t *deviceV = 0;

	glbGpuAllocator->_cudaMalloc((void **)&deviceK, numKeys * sizeof(uint32_t));
	DIE(cudaSuccess != cudaGetLastError(), "_cudaMalloc");
	cudaMemcpy(deviceK, keys, numKeys * sizeof(uint32_t), cudaMemcpyHostToDevice);
	DIE(cudaSuccess != cudaGetLastError(), "cudaMemcpy");

	glbGpuAllocator->_cudaMalloc((void **)&deviceV, numKeys * sizeof(uint32_t));
	DIE(cudaSuccess != cudaGetLastError(), "_cudaMalloc");
	cudaMemcpy(deviceV, values, numKeys * sizeof(uint32_t), cudaMemcpyHostToDevice);
	DIE(cudaSuccess != cudaGetLastError(), "cudaMemcpy");

	// Insert the batch into the hash table
	insertIntoHashTable<<<blocksNo, blockSize>>>(GpuHashTable::hashTable, GpuHashTable::tableSize,
											deviceK, deviceV, (uint32_t)numKeys);
	cudaDeviceSynchronize();

	GpuHashTable::insertedPairsNo += numKeys;

	glbGpuAllocator->_cudaFree(deviceK);
	glbGpuAllocator->_cudaFree(deviceV);

	return true;
}

/**
 * Function getBatch
 * Gets a batch of key:value, using GPU
 */
int* GpuHashTable::getBatch(int* keys, int numKeys) {
	uint32_t blocksNo = numKeys / blockSize;
	if (numKeys % blockSize)
		blocksNo++;

	// Allocate memory for device arrays and copy the contents from Host keys to Device keys
	uint32_t *deviceK = 0;
	uint32_t *deviceV = 0;

	glbGpuAllocator->_cudaMalloc((void **)&deviceK, numKeys * sizeof(uint32_t));
	DIE(cudaSuccess != cudaGetLastError(), "_cudaMalloc");
	cudaMemcpy(deviceK, keys, numKeys * sizeof(uint32_t), cudaMemcpyHostToDevice);

	glbGpuAllocator->_cudaMalloc((void **)&deviceV, numKeys * sizeof(uint32_t));
	DIE(cudaSuccess != cudaGetLastError(), "_cudaMalloc");

	// Launch kernel and save the values to deviceV array 
	getFromHashTable<<<blocksNo, blockSize>>>(GpuHashTable::hashTable, GpuHashTable::tableSize,
											deviceK, deviceV, (uint32_t)numKeys);
	cudaDeviceSynchronize();

	// Copy the contents from device values array to host values array and return the result
	int *resultBatch = (int *)malloc(numKeys * sizeof(int));
	DIE(!resultBatch, "malloc");
	cudaMemcpy(resultBatch, deviceV, numKeys * sizeof(int), cudaMemcpyDeviceToHost);

	glbGpuAllocator->_cudaFree(deviceK);
	glbGpuAllocator->_cudaFree(deviceV);

	return resultBatch;
}
