#pragma once
#include <android/log.h>

extern int g_kamifg_verbose;

#define KFG_TAG "kamifg"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, KFG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, KFG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, KFG_TAG, __VA_ARGS__)
#define LOGD(...) do { if (g_kamifg_verbose) __android_log_print(ANDROID_LOG_DEBUG, KFG_TAG, __VA_ARGS__); } while (0)
