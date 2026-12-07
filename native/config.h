// KamiFG configuration shared between the zygisk module, its root companion and
// (as a text format) the settings app.
//
// Files (owned by root, written by the app through su):
//   /data/adb/kamifg/global.conf          defaults for every app
//   /data/adb/kamifg/apps/<package>.conf  per-app overrides (presence + enabled=1 => target)
// Format: one "key=value" per line, '#' starts a comment.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define KAMIFG_DATA_DIR "/data/adb/kamifg"
#define KAMIFG_LIB_DIR "/data/local/tmp/kamifg/lib"
#define KAMIFG_MODEL_DIR "/data/local/tmp/kamifg/models"
#define KAMIFG_MAGIC 0x4B464731u  // "KFG1"

enum FgEngine : int32_t {
    FG_ENGINE_GPU = 0,     // GPU motion estimation + GPU synthesis
    FG_ENGINE_NPU = 1,     // NPU optical flow (GPU only synthesises)
    FG_ENGINE_HYBRID = 2,  // NPU + GPU flow, per-pixel best candidate (default)
};

enum FgMode : int32_t {
    FG_MODE_TARGET = 0,      // any source fps -> fixed target fps
    FG_MODE_MULTIPLIER = 1,  // source fps x N
    FG_MODE_AUTO = 2,        // target = current display refresh
};

enum FgQuality : int32_t {
    FG_Q_PERFORMANCE = 0,
    FG_Q_BALANCED = 1,
    FG_Q_QUALITY = 2,
    FG_Q_ULTRA = 3,
};

enum FgNpuPerf : int32_t {
    FG_NPU_EFFICIENT = 0,  // DCVS on, nominal corner
    FG_NPU_BALANCED = 1,   // DCVS on, turbo floor
    FG_NPU_BURST = 2,      // DCVS off, max corner
};

struct FgConfig {
    uint32_t magic;
    int32_t targeted;          // 1 if frame generation should run in this app
    int32_t engine;            // FgEngine
    int32_t mode;              // FgMode
    int32_t target_fps;        // FG_MODE_TARGET
    int32_t multiplier;        // FG_MODE_MULTIPLIER (2..8)
    int32_t max_gen;           // cap of generated frames per real frame (1..7)
    int32_t quality;           // FgQuality
    int32_t hud_protect;       // keep static pixels (HUD/UI) crisp
    int32_t scene_cut;         // detect cuts and do not blend across them
    int32_t passthrough_above; // stop generating when source fps >= target
    int32_t min_source_fps;    // below this, do not generate (stutter guard), 0 = off
    int32_t frame_rate_vote;   // ANativeWindow_setFrameRate(target)
    int32_t display_timing;    // use VK_GOOGLE_display_timing when present
    int32_t latency_margin_us; // extra pacing margin
    int32_t npu_perf;          // FgNpuPerf
    int32_t npu_model;         // 0 = auto by quality, 1 = 576x256, 2 = 1152x512, 3 = 1728x768
    int32_t force_fifo;        // force FIFO present mode for even pacing
    int32_t extra_images;      // extra swapchain images (2..4)
    int32_t high_priority;     // ask for a high-priority private queue
    int32_t stats;             // write live stats for the overlay
    int32_t debug_log;         // verbose logcat
    int32_t gl;                // also hook OpenGL ES (eglSwapBuffers)
    int32_t hdr;               // SDR -> HDR (HLG) output while generating
    int32_t hdr_peak;          // HDR highlight peak (nits)
    int32_t hdr_white;         // SDR white level in HDR (nits)
    int32_t hdr_panel;         // panel peak luminance (nits, written by the app)
    int32_t hdr_tf;            // 0 = HLG, 1 = PQ (HDR10): picked by the app from the panel's HDR types
    int32_t hdr_ds;            // test: dataspace override (0 = default)
    int32_t hdr_boost;         // highlight stretch toward the peak, 0..100 %
    int32_t hdr_gamma;         // SDR decode gamma x100 (180..260), 0 = sRGB curve
    int32_t hdr_contrast;      // S-curve contrast, 50..150 %
    int32_t hdr_sat;           // saturation, 50..150 %
    int32_t npu_auto;          // 1 = trust check + confidence gate decide when the NPU is used; 0 = always use it
    int32_t ts_gain;
    int32_t light;             // experimental neural lighting (NPU depth -> AO)
    int32_t interp;            // frame generation on (0: HDR / lighting only, frames passed through)
    int32_t light_game_depth;  // lighting uses the game's own depth buffer when it can be read (Vulkan)
    int32_t light_ao;          // AO strength %
    int32_t light_debug;       // show the lighting only
    int32_t light_bloom;       // bloom %
    int32_t light_rays;        // god rays %
    int32_t light_bounce;
    int32_t hdr_rec;           // screen recording compensation % (0 = off)
    int32_t hdr_meta;          // HDR metadata on the window (screen recording brightness)      // light bounced off walls and floors onto nearby surfaces %
    int32_t light_refl;        // screen-space reflections %
    int32_t light_ao_on, light_refl_on, light_bloom_on, light_rays_on;  // per-effect switches
    int32_t accel;             // speed-continuous in-between times (camera acceleration)
    int32_t acq_clock;         // frame timestamps from the acquire call (frame start) instead of present
    int32_t elastic;           // ease out of source hitches instead of skipping ahead           // percent: how closely source timestamps follow the present call (tuning)
    int32_t stable_select;     // choose motion once per real pair (less shimmer, slightly less exact per frame)
    char package[128];
    char data_dir[256];
};

static inline void fg_config_defaults(FgConfig *c) {
    *c = FgConfig{};
    c->magic = KAMIFG_MAGIC;
    c->targeted = 0;
    c->engine = FG_ENGINE_HYBRID;
    c->mode = FG_MODE_TARGET;
    c->target_fps = 120;
    c->multiplier = 2;
    c->max_gen = 5;
    c->quality = FG_Q_QUALITY;
    c->hud_protect = 1;
    c->scene_cut = 1;
    c->passthrough_above = 1;
    c->min_source_fps = 12;
    c->frame_rate_vote = 1;
    c->display_timing = 1;
    c->latency_margin_us = 1500;
    c->npu_perf = FG_NPU_BALANCED;
    c->npu_model = 0;
    c->force_fifo = 1;
    c->extra_images = 3;
    c->high_priority = 1;
    c->stats = 1;
    c->debug_log = 0;
    c->gl = 1;
    c->hdr = 0;
    c->hdr_peak = 1000;
    c->hdr_white = 250;
    c->hdr_panel = 1000;
    c->hdr_tf = 0;
    c->hdr_ds = 0;
    c->hdr_boost = 100;
    c->hdr_gamma = 220;
    c->hdr_contrast = 100;
    c->hdr_sat = 100;
    c->npu_auto = 1;
    c->stable_select = 0;
    c->ts_gain = 100;
    c->elastic = 1;
    c->acq_clock = 1;
    c->light = 0;
    c->interp = 1;
    c->light_game_depth = 1;
    c->light_ao = 60;
    c->light_debug = 0;
    c->light_bloom = 35;
    c->light_rays = 100;
    c->light_bounce = 70;
    c->hdr_meta = 1;
    c->hdr_rec = 100;
    c->light_refl = 55;
    c->light_ao_on = c->light_refl_on = c->light_bloom_on = c->light_rays_on = 1;
    c->accel = 0;  // not yet verified on device
}

// Parses "key=value" text into c (unknown keys ignored). Implemented in config.cpp.
void fg_config_parse(FgConfig *c, const char *text, size_t len);
// Reads global.conf then apps/<pkg>.conf (companion side, root).
bool fg_config_load_for(FgConfig *c, const char *pkg);
