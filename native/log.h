#pragma once
#include <android/log.h>

extern int g_kamifg_verbose;
// Also appended to <app data>/cache/kamifg_log.txt once set: some games silence their
// process' logcat output entirely, so the file is the reliable record.
extern char g_kfg_log_path[300];
void kfg_log(int prio, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

#define KFG_TAG "kamifg"
#define LOGI(...) kfg_log(ANDROID_LOG_INFO, __VA_ARGS__)
#define LOGW(...) kfg_log(ANDROID_LOG_WARN, __VA_ARGS__)
#define LOGE(...) kfg_log(ANDROID_LOG_ERROR, __VA_ARGS__)
#define LOGD(...) do { if (g_kamifg_verbose) kfg_log(ANDROID_LOG_DEBUG, __VA_ARGS__); } while (0)

// Logs fatal signals (module + offset backtrace) to the log file, then chains on.
void kfg_install_crash_log();
