#ifndef _HASHCPU_
#define _HASHCPU_


#include "gpu_kernels.hpp"

constexpr auto blockSize = 256;
constexpr auto defaultKey = 0;
constexpr auto maxLoadFactor = 0.9;

/*
	Compute the hash using three hash functions of form
	a * x + b, where a and b are big prime numbers
*/
#define computeHash(key, tableSize, finalHash) \
	uint32_t hash1 = (839237 * key) % 2147483647; \
    uint32_t hash2 = (691919 * key) % 2147483647; \
    uint32_t hash3 = (547601 * key) % 2147483647; \
    finalHash = (uint32_t)((hash1 + hash2 + hash3) % tableSize);

/**
 * Class GpuHashTable to implement functions
 */
class GpuHashTable
{
	private:
		/*
			An array of key-value pairs
		*/
		HashTable *hashTable;
		/*
			The current size of the hash table
		*/
		uint32_t tableSize;
		/*
			We need to track the load factor of the hash table
			in case of a reshape
		*/
		uint32_t insertedPairsNo;

	public:
		GpuHashTable(int size);
		void reshape(int sizeReshape);

		bool insertBatch(int *keys, int* values, int numKeys);
		int* getBatch(int* key, int numItems);

		~GpuHashTable();

};

#endif
