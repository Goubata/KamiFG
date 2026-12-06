#pragma once
#include <atomic>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <string>

struct NpuLayout {
    int ch[4] = {0, 1, 2, 3};
    float sgn[4] = {1, 1, 1, 1};
    int kind = 0;  // 0 centred t-flows, 1 bidirectional full flows
    int mask_ch = -1;
    float mask_pol = 1.0f;
    float bias = 0.0f;  // subtracted from dequantised flow channels
};

struct NpuInfo {
    int w = 0, h = 0;      // input tensor width/height
    int ow = 0, oh = 0;    // output tensor width/height
    int cin = 0, cout = 0; // channels
    float out_scale = 1.0f, out_offset = 0.0f;
    size_t in_bytes = 0, prior_bytes = 0, out_bytes = 0;
};

class NpuFlow {
public:
    // Returns the process-wide engine; starts asynchronous initialisation on first call.
    static NpuFlow *get(int model_choice, int perf, const char *cache_dir);

    bool ready() const { return state_.load() == 2; }
    bool failed() const { return state_.load() < 0; }
    const NpuInfo &info() const { return info_; }

    // Executes one inference (blocking). in/out must hold info().in_bytes/out_bytes.
    bool run(const void *in, const void *prior, void *out, float *ms);

    // Self-calibration of the output tensor semantics. Feed (input, output) pairs;
    // returns true once a layout has been locked in.
    bool calibrated() const { return calibrated_.load(); }
    bool trusted() const { return trusted_.load(); }
    void calibrate(const uint8_t *in, const uint8_t *out);
    void maybe_recheck();
    NpuLayout layout() {
        std::lock_guard<std::mutex> lk(cal_mu_);
        return layout_;
    }
    void set_perf(int perf);

    // experimental neural lighting: single-frame inverse depth (KDepthNet), if the model exists
    bool depth_ready() const { return ready() && depth_ok_.load(); }
    void request_depth();
    const NpuInfo &depth_info() const { return dinfo_; }
    bool run_depth(const void *in, void *out, float *ms);

    struct Impl;

private:
    NpuFlow() = default;
    void init_thread(int model_choice, int perf, std::string cache_dir);
    bool init(int model_choice, int perf, const std::string &cache_dir, bool bundled_only, bool *retry_bundled);
    bool init_depth(const std::string &cache_dir);
    std::atomic<bool> depth_ok_{false};
    std::atomic<int> depth_state_{0};
    std::string cache_dir_;
    NpuInfo dinfo_;

    std::atomic<int> state_{0};
    NpuInfo info_;
    std::mutex run_mu_;
    Impl *impl_ = nullptr;

    std::mutex cal_mu_;
    std::atomic<bool> calibrated_{false}, trusted_{false};
    NpuLayout layout_;
    double cal_err_[64] = {};
    double cal_zero_ = 0;
    int cal_pairs_ = 0, cal_seen_ = 0;
    int rechecks_ = 0;
    int64_t untrusted_t_ = 0;
};
