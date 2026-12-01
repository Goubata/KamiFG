#pragma once
// Host shim for <android/log.h>
#include <stdarg.h>
#include <stdio.h>
enum { ANDROID_LOG_DEBUG = 3, ANDROID_LOG_INFO = 4, ANDROID_LOG_WARN = 5, ANDROID_LOG_ERROR = 6 };
static inline int __android_log_print(int prio, const char *tag, const char *fmt, ...) {
    static const char lv[] = "??VDIWEF";
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "%c/%s: ", lv[prio & 7], tag);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    return 0;
}
static inline int __android_log_write(int prio, const char *tag, const char *msg) {
    static const char lv[] = "??VDIWEF";
    fprintf(stderr, "%c/%s: %s\n", lv[prio & 7], tag, msg);
    return 0;
}
