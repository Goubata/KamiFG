// KamiFG zygisk entry + root companion.
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "config.h"
#include "log.h"
#include "zygisk.hpp"

FgConfig g_cfg;
int g_kamifg_verbose = 0;
bool kfg_install_vulkan_hooks();
bool kfg_install_gl_hooks();

namespace {

bool xfer(int fd, void *buf, size_t n, bool send) {
    uint8_t *p = (uint8_t *)buf;
    while (n) {
        ssize_t r = send ? write(fd, p, n) : read(fd, p, n);
        if (r <= 0) return false;
        p += r;
        n -= (size_t)r;
    }
    return true;
}

// Runs as root inside the zygisk daemon.
void companion(int client) {
    char pkg[128] = {};
    if (!xfer(client, pkg, sizeof(pkg), false)) return;
    pkg[sizeof(pkg) - 1] = 0;
    FgConfig c;
    fg_config_load_for(&c, pkg);
    xfer(client, &c, sizeof(c), true);
}

class KamiFG : public zygisk::ModuleBase {
    zygisk::Api *api = nullptr;
    JNIEnv *env = nullptr;
    bool selected = false;
    FgConfig cfg{};

public:
    void onLoad(zygisk::Api *a, JNIEnv *e) override {
        api = a;
        env = e;
    }

    void preAppSpecialize(zygisk::AppSpecializeArgs *args) override {
        int app_id = args->uid % 100000;
        char pkg[128] = {}, data_dir[256] = {};
        if (args->nice_name) {
            const char *n = env->GetStringUTFChars(args->nice_name, nullptr);
            if (n) {
                snprintf(pkg, sizeof(pkg), "%s", n);
                env->ReleaseStringUTFChars(args->nice_name, n);
            }
        }
        if (args->app_data_dir) {
            const char *d = env->GetStringUTFChars(args->app_data_dir, nullptr);
            if (d) {
                snprintf(data_dir, sizeof(data_dir), "%s", d);
                env->ReleaseStringUTFChars(args->app_data_dir, d);
            }
        }
        // apps only; skip isolated/service sub-processes (":name") and our own settings app
        if (app_id < 10000 || app_id >= 90000 || !pkg[0] || strchr(pkg, ':') || !data_dir[0] ||
            !strcmp(pkg, "io.kamifg.app")) {
            api->setOption(zygisk::DLCLOSE_MODULE_LIBRARY);
            return;
        }
        // Right after boot the zygisk daemon may still be starting its companion: retry a few
        // times instead of silently skipping the first launched game.
        bool got = false;
        int tries = 0, last_fd = -1;
        for (; tries < 5 && !got; tries++) {
            if (tries) usleep(60000 * tries);
            int s = api->connectCompanion();
            last_fd = s;
            if (s < 0) continue;
            got = xfer(s, pkg, sizeof(pkg), true) && xfer(s, &cfg, sizeof(cfg), false) && cfg.magic == KAMIFG_MAGIC;
            close(s);
        }
        if (!got) LOGW("%s: settings unavailable (companion fd=%d after %d tries) - not armed", pkg, last_fd, tries);
        else if (tries > 1) LOGI("%s: settings received after %d tries", pkg, tries);
        selected = got && cfg.targeted;
        if (!selected) {
            api->setOption(zygisk::DLCLOSE_MODULE_LIBRARY);
            return;
        }
        snprintf(cfg.package, sizeof(cfg.package), "%s", pkg);
        snprintf(cfg.data_dir, sizeof(cfg.data_dir), "%s", data_dir);
    }

    void postAppSpecialize(const zygisk::AppSpecializeArgs *) override {
        if (selected && cfg.data_dir[0]) {
            snprintf(g_kfg_log_path, sizeof(g_kfg_log_path), "%s/cache/kamifg_log.txt", cfg.data_dir);
            kfg_install_crash_log();
        }
        if (!selected) return;
        g_cfg = cfg;
        g_kamifg_verbose = cfg.debug_log;
        if (!kfg_install_vulkan_hooks()) {
            LOGE("%s: Vulkan hooks not installed", cfg.package);
            return;
        }
        // OpenGL ES games are bridged onto the same Vulkan engine
        if (cfg.gl && !kfg_install_gl_hooks()) LOGW("%s: GL hooks not installed", cfg.package);
        LOGI("%s: KamiFG armed (engine=%d mode=%d target=%d mult=%d quality=%d)", cfg.package, cfg.engine, cfg.mode,
             cfg.target_fps, cfg.multiplier, cfg.quality);
    }

    void preServerSpecialize(zygisk::ServerSpecializeArgs *) override {
        api->setOption(zygisk::DLCLOSE_MODULE_LIBRARY);
    }
};

} // namespace

REGISTER_ZYGISK_MODULE(KamiFG)
REGISTER_ZYGISK_COMPANION(companion)
