#pragma once
// Host shim for <android/dlext.h>
#include <dlfcn.h>
#include <stdint.h>
typedef struct android_namespace_t android_namespace_t;
enum { ANDROID_DLEXT_USE_NAMESPACE = 0x200 };
typedef struct {
    uint64_t flags;
    void *reserved_addr;
    size_t reserved_size;
    int relro_fd;
    int library_fd;
    int64_t library_fd_offset;
    android_namespace_t *library_namespace;
} android_dlextinfo;
static inline void *android_dlopen_ext(const char *f, int fl, const android_dlextinfo *) { return dlopen(f, fl); }
