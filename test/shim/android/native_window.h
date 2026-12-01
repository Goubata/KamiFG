#pragma once
// Host shim for <android/native_window.h>
typedef struct ANativeWindow ANativeWindow;
static inline void ANativeWindow_acquire(ANativeWindow *) {}
static inline void ANativeWindow_release(ANativeWindow *) {}
