// Device tool: runs KFlowNet on the NPU for a given fp16 NHWC input file and writes the
// raw fp16 NHWC output, to compare the QNN graph against the PyTorch reference.
//   kflowcheck <in.f16> <out.f16> [iterations] [prior.f16]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <vector>

#include "../config.h"
#include "../npu.h"

FgConfig g_cfg;
int g_kamifg_verbose = 1;

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int iters = argc > 3 ? atoi(argv[3]) : 20;
    NpuFlow *n = NpuFlow::get(1, 2, "/data/local/tmp");
    for (int i = 0; i < 300 && !n->ready() && !n->failed(); i++) usleep(20000);
    if (!n->ready()) {
        fprintf(stderr, "npu not ready\n");
        return 1;
    }
    const NpuInfo &ni = n->info();
    std::vector<uint8_t> in(ni.in_bytes), prior(ni.prior_bytes), out(ni.out_bytes);
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(in.data(), 1, in.size(), f) != in.size()) {
        fprintf(stderr, "bad input (need %zu bytes)\n", in.size());
        return 1;
    }
    fclose(f);
    if (argc > 4) {
        FILE *pf = fopen(argv[4], "rb");
        if (!pf || fread(prior.data(), 1, prior.size(), pf) != prior.size()) return 1;
        fclose(pf);
    }
    float ms = 0, best = 1e9, sum = 0;
    for (int i = 0; i < iters; i++) {
        if (!n->run(in.data(), prior.data(), out.data(), &ms)) return 1;
        if (i) {
            sum += ms;
            if (ms < best) best = ms;
        }
    }
    fprintf(stderr, "in %dx%d out %dx%d  latency best %.2f ms avg %.2f ms\n", ni.w, ni.h, ni.ow, ni.oh, best,
           sum / (iters > 1 ? iters - 1 : 1));
    f = fopen(argv[2], "wb");
    fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    fflush(stderr);
    _exit(0);  // skip QNN teardown at exit
}
