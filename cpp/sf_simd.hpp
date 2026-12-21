// One binary for every x86-64 CPU: the loader picks the widest clone of a
// SF_CLONES function the machine supports. Elsewhere it is a no-op.
#pragma once

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__)
#define SF_CLONES __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define SF_CLONES
#endif
