/* Monotonic nanosecond clock for the Fortran core.
 * gfortran's system_clock ticks at only 1 kHz on macOS, which rounds most
 * millisecond-budget fits to time_ms == 0; the Rust reference uses Instant
 * (nanosecond resolution), so the Fortran tracker needs the same. */
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <time.h>

int64_t sf_mono_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

double sf_mono_now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
