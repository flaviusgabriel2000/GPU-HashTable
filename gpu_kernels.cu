#include "gpu_hashtable.hpp"


/*
	The GPU kernels used to effectively insert/get batches into/from the
	hash table or reshape the table in case of load factor exceeding
*/

__global__ void insertIntoHashTable(HashTable *hashTable, uint32_t tableSize, uint32_t *keys,
								uint32_t *values, uint32_t numKeys) {
	uint32_t tid = threadIdx.x + blockDim.x * blockIdx.x;

	if (tid < numKeys) {
		uint32_t hash;
		computeHash(keys[tid], tableSize, hash);

		while(1) {
			// Try to swap the current key
			// key == defaultKey => new entry
			// key == keys[tid] => just update the old entry
			uint32_t ret = atomicCAS(&hashTable[hash].key, defaultKey, keys[tid]);

			// New entry or update old entry
			if (ret == defaultKey || ret == keys[tid]) {
				atomicExch(&hashTable[hash].value, values[tid]);
				return;
			}
			// Go to the next slot. The loop will always end due to our
			// load factor - reshape approach
			hash++;
			hash %= tableSize;
		}
	}
}

__global__ void reshapeHashTable(HashTable *oldHashTable, uint32_t tableSize,
								HashTable *reshapedHashTable, uint32_t reshapedTableSize) {
	int tid = threadIdx.x + blockDim.x * blockIdx.x;

	if (tid < tableSize && oldHashTable[tid].key != defaultKey) {
		uint32_t hash;
		computeHash(oldHashTable[tid].key, reshapedTableSize, hash);

		while (1) {
			// Try to swap the current key
			// key == defaultKey => new entry
			// key == oldHashTable[tid].key => just update the old entry
			uint32_t ret = atomicCAS(&reshapedHashTable[hash].key, defaultKey, oldHashTable[tid].key);

			// New entry or update old entry
			if (ret == defaultKey || ret == oldHashTable[tid].key) {
				atomicExch(&reshapedHashTable[hash].value, oldHashTable[tid].value);
				return;
			}
			// Go to the next slot. The loop will always end due to our
			// load factor - reshape approach
			hash++;
			hash %= reshapedTableSize;
		}
	}
}

__global__ void getFromHashTable(HashTable *hashTable, uint32_t tableSize, uint32_t *keys,
								uint32_t *values, uint32_t numKeys) {
	uint32_t tid = threadIdx.x + blockDim.x * blockIdx.x;

	if (tid < numKeys) {
		uint32_t hash;
		computeHash(keys[tid], tableSize, hash);

		while (1) {
			if (hashTable[hash].key == keys[tid]) {
				atomicExch(&values[tid], hashTable[hash].value);
				return;
			}
			hash++;
			hash %= tableSize;
		}
	}
}