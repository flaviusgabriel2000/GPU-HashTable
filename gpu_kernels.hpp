#ifndef __GPU_KERNELS_H__
#define __GPU_KERNELS_H__

#include <stdint.h>

typedef struct hashtable {
	uint32_t key;
	uint32_t value;
} HashTable;

__global__ void insertIntoHashTable(HashTable *hashTable, uint32_t tableSize, uint32_t *keys,
								uint32_t *values, uint32_t numKeys);
__global__ void reshapeHashTable(HashTable *oldHashTable, uint32_t tableSize,
								HashTable *reshapedHashTable, uint32_t reshapedTableSize);
__global__ void getFromHashTable(HashTable *hashTable, uint32_t tableSize, uint32_t *keys,
								uint32_t *values, uint32_t numKeys);

#endif