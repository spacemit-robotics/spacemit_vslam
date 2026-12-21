/**
 * @file backend_affinity.cpp
 * @brief Apply optional Linux CPU affinity to an individual VIO backend worker.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/backend_affinity.h"

#ifdef __linux__
#include <pthread.h>
#include <sched.h>

#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#endif

namespace vio {
void ConfigureBackendAffinity(const char* name) noexcept {
#ifdef __linux__
    const char* setting = std::getenv("VIO_BACKEND_CPU");
    if (!setting || !*setting)
        return;

    unsigned int cpu = 0;
    const char* end = setting + std::strlen(setting);
    const auto parsed = std::from_chars(setting, end, cpu);
    if (parsed.ec != std::errc{} || parsed.ptr != end || cpu >= CPU_SETSIZE) {
        std::fprintf(stderr, "%s: invalid VIO_BACKEND_CPU '%s'\n", name, setting);
        return;
    }

    // sched_setaffinity can otherwise widen a taskset mask inherited from the launcher.
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        std::fprintf(stderr, "%s: sched_getaffinity failed (errno %d)\n", name, errno);
        return;
    }
    if (!CPU_ISSET(cpu, &allowed)) {
        std::fprintf(stderr, "%s: CPU %u outside inherited affinity\n", name, cpu);
        return;
    }

    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(cpu, &target);
    if (sched_setaffinity(0, sizeof(target), &target) != 0) {
        std::fprintf(stderr, "%s: cannot bind to CPU %u (errno %d)\n", name, cpu, errno);
        return;
    }
    const int error = pthread_setname_np(pthread_self(), name);
    if (error != 0)
        std::fprintf(stderr, "%s: pthread_setname_np failed (error %d)\n", name, error);
#else
    (void)name;
#endif
}
}  // namespace vio
