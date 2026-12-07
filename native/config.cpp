#include <algorithm>
#include "config.h"

#include <atomic>

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

namespace {

int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

int parse_enum(const char *v, const char *const *names, int count, int fallback) {
    for (int i = 0; i < count; i++)
        if (strcasecmp(v, names[i]) == 0) return i;
    char *end = nullptr;
    long n = strtol(v, &end, 10);
    if (end != v && n >= 0 && n < count) return (int)n;
    return fallback;
}

bool parse_bool(const char *v) {
    return strcasecmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0 ||
           strcasecmp(v, "yes") == 0;
}

void apply(FgConfig *c, const char *k, const char *v) {
    static const char *const engines[] = {"gpu", "npu", "hybrid"};
    static const char *const modes[] = {"target", "multiplier", "auto"};
    static const char *const qualities[] = {"performance", "balanced", "quality", "ultra"};
    static const char *const perfs[] = {"efficient", "balanced", "burst"};
    long n = strtol(v, nullptr, 10);
    if (!strcmp(k, "enabled")) c->targeted = parse_bool(v);
    else if (!strcmp(k, "engine")) c->engine = parse_enum(v, engines, 3, c->engine);
    else if (!strcmp(k, "mode")) c->mode = parse_enum(v, modes, 3, c->mode);
    else if (!strcmp(k, "target_fps")) c->target_fps = clampi((int)n, 30, 240);
    else if (!strcmp(k, "multiplier")) c->multiplier = clampi((int)n, 2, 8);
    else if (!strcmp(k, "max_gen")) c->max_gen = clampi((int)n, 1, 7);
    else if (!strcmp(k, "quality")) c->quality = parse_enum(v, qualities, 4, c->quality);
    else if (!strcmp(k, "hud_protect")) c->hud_protect = parse_bool(v);
    else if (!strcmp(k, "scene_cut")) c->scene_cut = parse_bool(v);
    else if (!strcmp(k, "passthrough_above")) c->passthrough_above = parse_bool(v);
    else if (!strcmp(k, "min_source_fps")) c->min_source_fps = clampi((int)n, 0, 120);
    else if (!strcmp(k, "frame_rate_vote")) c->frame_rate_vote = parse_bool(v);
    else if (!strcmp(k, "display_timing")) c->display_timing = parse_bool(v);
    else if (!strcmp(k, "latency_margin_us")) c->latency_margin_us = clampi((int)n, 0, 20000);
    else if (!strcmp(k, "npu_perf")) c->npu_perf = parse_enum(v, perfs, 3, c->npu_perf);
    else if (!strcmp(k, "npu_model")) c->npu_model = clampi((int)n, 0, 3);
    else if (!strcmp(k, "force_fifo")) c->force_fifo = parse_bool(v);
    else if (!strcmp(k, "extra_images")) c->extra_images = clampi((int)n, 2, 4);
    else if (!strcmp(k, "high_priority")) c->high_priority = parse_bool(v);
    else if (!strcmp(k, "stats")) c->stats = parse_bool(v);
    else if (!strcmp(k, "debug_log")) c->debug_log = parse_bool(v);
    else if (!strcmp(k, "gl")) c->gl = parse_bool(v);
    else if (!strcmp(k, "hdr")) c->hdr = parse_bool(v);
    else if (!strcmp(k, "hdr_peak")) c->hdr_peak = atoi(v);
    else if (!strcmp(k, "hdr_white")) c->hdr_white = atoi(v);
    else if (!strcmp(k, "hdr_panel")) c->hdr_panel = atoi(v);
    else if (!strcmp(k, "hdr_ds")) c->hdr_ds = (int32_t)strtoul(v, nullptr, 0);
    else if (!strcmp(k, "hdr_tf")) c->hdr_tf = !strcmp(v, "pq") || !strcmp(v, "1");
    else if (!strcmp(k, "hdr_boost")) c->hdr_boost = atoi(v);
    else if (!strcmp(k, "hdr_gamma")) c->hdr_gamma = !strcmp(v, "srgb") ? 0 : (int)(atof(v) * (strchr(v, '.') ? 100 : 1));
    else if (!strcmp(k, "hdr_contrast")) c->hdr_contrast = atoi(v);
    else if (!strcmp(k, "hdr_sat")) c->hdr_sat = atoi(v);
    else if (!strcmp(k, "npu_auto")) c->npu_auto = parse_bool(v);
    else if (!strcmp(k, "stable_select")) c->stable_select = parse_bool(v);
    else if (!strcmp(k, "elastic")) c->elastic = parse_bool(v);
    else if (!strcmp(k, "light")) c->light = parse_bool(v);
    else if (!strcmp(k, "interp")) c->interp = parse_bool(v);
    else if (!strcmp(k, "light_game_depth")) c->light_game_depth = parse_bool(v);
    else if (!strcmp(k, "light_ao")) c->light_ao = std::clamp(atoi(v), 0, 200);
    else if (!strcmp(k, "light_debug")) c->light_debug = atoi(v) > 1 ? atoi(v) : parse_bool(v);  // 2 depth, 3 HUD mask, 4 shadows only, 5 reflections only
    else if (!strcmp(k, "light_bloom")) c->light_bloom = std::clamp(atoi(v), 0, 200);
    else if (!strcmp(k, "light_rays")) c->light_rays = std::clamp(atoi(v), 0, 200);
    else if (!strcmp(k, "hdr_rec")) c->hdr_rec = std::clamp(atoi(v), 0, 100);
    else if (!strcmp(k, "hdr_meta")) c->hdr_meta = parse_bool(v);
    else if (!strcmp(k, "light_bounce")) c->light_bounce = std::clamp(atoi(v), 0, 200);
    else if (!strcmp(k, "light_refl")) c->light_refl = std::clamp(atoi(v), 0, 200);
    else if (!strcmp(k, "light_ao_on")) c->light_ao_on = parse_bool(v);
    else if (!strcmp(k, "light_refl_on")) c->light_refl_on = parse_bool(v);
    else if (!strcmp(k, "light_bloom_on")) c->light_bloom_on = parse_bool(v);
    else if (!strcmp(k, "light_rays_on")) c->light_rays_on = parse_bool(v);
    else if (!strcmp(k, "accel")) c->accel = parse_bool(v);
    else if (!strcmp(k, "acq_clock")) c->acq_clock = parse_bool(v);
    else if (!strcmp(k, "ts_gain")) c->ts_gain = atoi(v) < 10 ? 10 : atoi(v) > 100 ? 100 : atoi(v);
}

char *trim(char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\r') s++;
    char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) *--e = 0;
    return s;
}

bool read_file(const char *path, char *buf, size_t cap, size_t *len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    size_t off = 0;
    while (off + 1 < cap) {
        ssize_t r = read(fd, buf + off, cap - 1 - off);
        if (r <= 0) break;
        off += (size_t)r;
    }
    close(fd);
    buf[off] = 0;
    *len = off;
    return true;
}

bool valid_pkg(const char *pkg) {
    if (!pkg || !*pkg || strlen(pkg) >= 128) return false;
    for (const char *p = pkg; *p; p++) {
        char ch = *p;
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '.' ||
              ch == '_'))
            return false;
    }
    return true;
}

} // namespace

void fg_config_parse(FgConfig *c, const char *text, size_t len) {
    char line[512];
    size_t i = 0;
    while (i < len) {
        size_t j = 0;
        while (i < len && text[i] != '\n') {
            if (j + 1 < sizeof(line)) line[j++] = text[i];
            i++;
        }
        i++;
        line[j] = 0;
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *k = trim(line), *v = trim(eq + 1);
        if (*k) apply(c, k, v);
    }
}

bool fg_config_load_for(FgConfig *c, const char *pkg) {
    fg_config_defaults(c);
    if (!valid_pkg(pkg)) return false;
    static char buf[16384];
    size_t len = 0;
    if (read_file(KAMIFG_DATA_DIR "/global.conf", buf, sizeof(buf), &len)) {
        int targeted = c->targeted;
        fg_config_parse(c, buf, len);
        c->targeted = targeted;  // "enabled" in global.conf means the master switch, see below
    }
    bool master = true;
    if (read_file(KAMIFG_DATA_DIR "/global.conf", buf, sizeof(buf), &len)) {
        FgConfig g;
        fg_config_defaults(&g);
        g.targeted = 1;
        fg_config_parse(&g, buf, len);
        master = g.targeted != 0;
    }
    char path[256];
    snprintf(path, sizeof(path), KAMIFG_DATA_DIR "/apps/%s.conf", pkg);
    if (!read_file(path, buf, sizeof(buf), &len)) return false;
    c->targeted = 1;  // a per-app file exists: enabled unless it says enabled=0
    fg_config_parse(c, buf, len);
    if (!master) c->targeted = 0;
    snprintf(c->package, sizeof(c->package), "%s", pkg);
    return c->targeted != 0;
}

// ------------------------------------------------------------------ logging
#include <pthread.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <time.h>
#include "log.h"

char g_kfg_log_path[300] = {0};

void kfg_log(int prio, const char *fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    __android_log_write(prio, KFG_TAG, msg);
    if (!g_kfg_log_path[0]) return;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    struct stat st;
    bool trunc = stat(g_kfg_log_path, &st) == 0 && st.st_size > 512 * 1024;
    int fd = open(g_kfg_log_path, O_WRONLY | O_CREAT | O_CLOEXEC | (trunc ? O_TRUNC : O_APPEND), 0600);
    if (fd >= 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        struct tm tm;
        localtime_r(&ts.tv_sec, &tm);
        char line[1100];
        const char lv = prio >= ANDROID_LOG_ERROR ? 'E' : prio == ANDROID_LOG_WARN ? 'W' : prio == ANDROID_LOG_INFO ? 'I' : 'D';
        int n = snprintf(line, sizeof(line), "%02d-%02d %02d:%02d:%02d.%03ld %d %c %s\n", tm.tm_mon + 1, tm.tm_mday,
                         tm.tm_hour, tm.tm_min, tm.tm_sec, ts.tv_nsec / 1000000, (int)gettid(), lv, msg);
        if (n > 0) (void)!write(fd, line, (size_t)(n < (int)sizeof(line) ? n : (int)sizeof(line) - 1));
        close(fd);
    }
    pthread_mutex_unlock(&mu);
}

// ------------------------------------------------------------------ crash record
// A fatal signal in the game process is written to the log file with the faulting module
// and offset (so a crash caused by -- or near -- KamiFG can be located), then handed on to
// the previous handler (the game's own crash reporter / debuggerd) unchanged.
#include <dlfcn.h>
#include <signal.h>
#include <ucontext.h>
#include <unwind.h>

namespace {
std::atomic<int> g_crash_logged{0};

// the mapping that contains a (from /proc/self/maps)
void map_of(uintptr_t a, char *out, size_t n) {
    out[0] = 0;
    FILE *f = fopen("/proc/self/maps", "re");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        uintptr_t s = 0, e = 0;
        if (sscanf(line, "%lx-%lx", &s, &e) == 2 && a >= s && a < e) {
            size_t l = strlen(line);
            if (l && line[l - 1] == '\n') line[l - 1] = 0;
            snprintf(out, n, "%s (+0x%lx)", line, (unsigned long)(a - s));
            break;
        }
    }
    fclose(f);
}

bool in_runtime(uintptr_t pc) {  // ART-managed code: its own faults (null checks, stack checks)
    Dl_info di{};
    if (!dladdr((void *)pc, &di) || !di.dli_fname) {
        char m[600];
        map_of(pc, m, sizeof(m));
        return strstr(m, "jit-cache") || strstr(m, "jit-zygote") || strstr(m, ".oat") || strstr(m, ".odex");
    }
    const char *n = di.dli_fname;
    return strstr(n, "libart.so") || strstr(n, ".oat") || strstr(n, ".odex") || strstr(n, "boot");
}

void log_pc(const char *what, uintptr_t pc) {
    Dl_info di{};
    if (pc && dladdr((void *)pc, &di) && di.dli_fname) {
        const char *b = strrchr(di.dli_fname, '/');
        kfg_log(ANDROID_LOG_ERROR, "crash:   %s %s+0x%lx %s", what, b ? b + 1 : di.dli_fname,
                (unsigned long)(pc - (uintptr_t)di.dli_fbase), di.dli_sname ? di.dli_sname : "");
    } else {
        char m[600];
        map_of(pc, m, sizeof(m));
        kfg_log(ANDROID_LOG_ERROR, "crash:   %s 0x%lx in %s", what, (unsigned long)pc, m[0] ? m : "(unmapped)");
    }
}

struct Bt { int n; };
_Unwind_Reason_Code bt_cb(struct _Unwind_Context *ctx, void *arg) {
    Bt *b = (Bt *)arg;
    uintptr_t pc = _Unwind_GetIP(ctx);
    if (pc) log_pc("#", pc);
    return ++b->n >= 24 ? _URC_END_OF_STACK : _URC_NO_REASON;
}

// Called by libsigchain after ART's own handlers declined the signal (so ART's implicit
// null/stack checks never reach us). We only record and return false: the signal then
// continues to the app's handlers and debuggerd exactly as without KamiFG.
bool on_fatal(int sig, siginfo_t *si, void *uc_) {
    auto *uc = (ucontext_t *)uc_;
    uintptr_t pc = 0, lr = 0;
#if defined(__aarch64__)
    if (uc) {
        pc = (uintptr_t)uc->uc_mcontext.pc;
        lr = (uintptr_t)uc->uc_mcontext.regs[30];
    }
#endif
    bool runtime_fault = sig == SIGSEGV && si && (uintptr_t)si->si_addr < 0x10000 && in_runtime(pc);
    if (!runtime_fault && g_crash_logged.fetch_add(1) < 3) {
        kfg_log(ANDROID_LOG_ERROR, "crash: signal %d code %d addr %p tid %d", sig, si ? si->si_code : 0,
                si ? si->si_addr : nullptr, (int)gettid());
        log_pc("pc", pc);
        log_pc("lr", lr);
#if defined(__aarch64__)
        if (uc) {
            const auto &r = uc->uc_mcontext.regs;
            for (int k = 0; k < 31; k += 4)
                kfg_log(ANDROID_LOG_ERROR, "crash:   x%-2d %016llx %016llx %016llx %016llx", k,
                        (unsigned long long)r[k], (unsigned long long)(k + 1 < 31 ? r[k + 1] : 0),
                        (unsigned long long)(k + 2 < 31 ? r[k + 2] : 0), (unsigned long long)(k + 3 < 31 ? r[k + 3] : 0));
        }
#endif
        Bt b{0};
        _Unwind_Backtrace(bt_cb, &b);
    }
    return false;
}
} // namespace

void kfg_install_crash_log() {
    // libsigchain's special-handler API (what ART itself uses); without it nothing is
    // installed -- a plain sigaction() could disturb ART's signal handling
    struct SigchainAction {
        bool (*sc_sigaction)(int, siginfo_t *, void *);
        sigset_t sc_mask;
        uint64_t sc_flags;
    };
    typedef void (*PFN_add)(int, SigchainAction *);
    auto add = (PFN_add)dlsym(RTLD_DEFAULT, "AddSpecialSignalHandlerFn");
    if (!add) {
        kfg_log(ANDROID_LOG_INFO, "crash record unavailable (no libsigchain)");
        return;
    }
    const int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE};
    for (int sig : sigs) {
        SigchainAction a{};
        a.sc_sigaction = on_fatal;
        sigemptyset(&a.sc_mask);
        a.sc_flags = 0;
        add(sig, &a);
    }
}
