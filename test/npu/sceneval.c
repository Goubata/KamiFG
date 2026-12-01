// NPU flow-model semantics by end-to-end interpolation quality.
//   sceneval gen <dir> N          writes N scene pairs (NCHW u8 6ch) + ground-truth mids
//   sceneval eval <dir> N         reads NPU outputs (NCHW u8 8ch) and searches the decode
//                                 that maximises PSNR(interpolated, ground truth)
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef TW
#define TW 576
#define TH 256
#endif
enum { W = TW, H = TH };
static double SPEEDS[] = {0.6, 1.0, 1.6, 2.4};

static uint32_t h2(int x, int y) { uint32_t h = x * 374761393u + y * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return h ^ (h >> 16); }
static float vn(float x, float y) {
    int xi = floorf(x), yi = floorf(y); float fx = x - xi, fy = y - yi;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
#define V(a, b) ((h2(a, b) & 0xffff) / 65535.f)
    float a = V(xi, yi) * (1 - fx) + V(xi + 1, yi) * fx, b = V(xi, yi + 1) * (1 - fx) + V(xi + 1, yi + 1) * fx;
    return a * (1 - fy) + b * fy;
}
static float tex(float x, float y, float s) {
    return 0.55f * vn(x / (18 * s), y / (18 * s)) + 0.3f * vn(x / (5 * s), y / (5 * s)) +
           0.15f * ((((int)floorf(x / (40 * s)) + (int)floorf(y / (40 * s))) & 1) ? 1.f : 0.f);
}
// same scene as test/fgtest.cpp (scaled to the tensor size)
static void scene(double t, double sp, int x, int y, float *o) {
    float bx = x + 160 * sp * t * 0.6f, by = y + 25 * sin(t * 0.9) * 0.6f;
    float v = tex(bx, by, 0.6f);
    o[0] = 0.25f + 0.6f * v; o[1] = 0.3f + 0.5f * v; o[2] = 0.45f + 0.4f * v;
    float px = fmodf((float)(x + 480 * sp * t * 0.6), 180.0f); if (px < 0) px += 180;
    if (px < 42) { float w = tex(px + floorf((x + 480 * sp * t * 0.6f) / 180.f) * 97.f, y, 0.4f); o[0] = 0.7f * w + 0.2f; o[1] = 0.35f * w; o[2] = 0.2f * w; }
    double cx = W * 0.5 + W * 0.33 * sin(1.1 * sp * t), cy = H * 0.5 + H * 0.28 * sin(1.7 * sp * t);
    double dx = x - cx, dy = y - cy, r = sqrt(dx * dx + dy * dy);
    if (r < H * 0.2) { double a = 0.8 * sp * t, ca = cos(a), sa = sin(a); float u = dx * ca - dy * sa, w = dx * sa + dy * ca;
        float q = tex(u + 500, w + 500, 0.3f); o[0] = 0.95f * q; o[1] = 0.85f * q + 0.1f; o[2] = 0.2f; }
    if ((y > 8 && y < 26 && x > 8 && x < 150) || (y > H - 24 && y < H - 8 && x > W - 170 && x < W - 10)) {
        int st = ((x / 4) % 3 == 0) || ((y / 3) % 3 == 1); o[0] = o[1] = o[2] = st ? 1.f : 0.05f; }
}
static uint8_t q8(float v) { int q = (int)(v * 255 + 0.5f); return q < 0 ? 0 : q > 255 ? 255 : q; }

static void pair_times(int i, double *t0, double *t1, double *sp) {
    *sp = SPEEDS[i % 4];
    *t0 = 0.37 * i + 0.11;
    *t1 = *t0 + 1.0 / 20.0;  // 20 fps source
}

static float img[3][H][W][3];  // A, B, GT(mid)

static float samp(int k, float x, float y, int c) {
    if (x < 0) x = 0; if (y < 0) y = 0; if (x > W - 1.001f) x = W - 1.001f; if (y > H - 1.001f) y = H - 1.001f;
    int x0 = (int)x, y0 = (int)y; float fx = x - x0, fy = y - y0;
    float a = img[k][y0][x0][c] * (1 - fx) + img[k][y0][x0 + 1][c] * fx;
    float b = img[k][y0 + 1][x0][c] * (1 - fx) + img[k][y0 + 1][x0 + 1][c] * fx;
    return a * (1 - fy) + b * fy;
}

static void render_pair(int i) {
    double t0, t1, sp; pair_times(i, &t0, &t1, &sp);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        scene(t0, sp, x, y, img[0][y][x]); scene(t1, sp, x, y, img[1][y][x]); scene(0.5 * (t0 + t1), sp, x, y, img[2][y][x]); }
}

int main(int ac, char **av) {
    const char *dir = av[2]; int N = atoi(av[3]); char fn[512];
    if (!strcmp(av[1], "gengt")) {  // ground-truth mid frames (NCHW u8 3ch) for external evaluation
        static uint8_t buf[3 * H * W];
        for (int i = 0; i < N; i++) {
            render_pair(i);
            for (int c = 0; c < 3; c++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
                buf[(size_t)c * W * H + y * W + x] = q8(img[2][y][x][c]);
            snprintf(fn, sizeof fn, "%s/g_%02d.raw", dir, i);
            FILE *o = fopen(fn, "wb"); fwrite(buf, 1, sizeof buf, o); fclose(o);
        }
        return 0;
    }
    if (!strcmp(av[1], "gen")) {
        static uint8_t buf[6 * H * W];
        for (int i = 0; i < N; i++) {
            render_pair(i);
            for (int f = 0; f < 2; f++) for (int c = 0; c < 3; c++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
                buf[getenv("NHWC") ? ((size_t)y * W + x) * 6 + f * 3 + c : (size_t)(f * 3 + c) * W * H + y * W + x] = q8(img[f][y][x][c]);
            snprintf(fn, sizeof fn, "%s/s_%02d.raw", dir, i);
            FILE *o = fopen(fn, "wb"); fwrite(buf, 1, sizeof buf, o); fclose(o);
        }
        return 0;
    }
    // eval: decode candidates, merged = m*A(p+F0) + (1-m)*B(p+F1)
    static uint8_t out[8 * H * W];
    const double ks[] = {8, 16, 32, 48, 64, 96, 128, 154, 192, 256, 320};
    const int NK = sizeof ks / sizeof ks[0];
    // kx, ky (px per unit of (v-0.5)), mask mode: 0 none, 1 m->A, 2 m->B
    double se[NK][NK][3]; memset(se, 0, sizeof se);
    double se_rep = 0, se_blend = 0; long n = 0;
    for (int i = 0; i < N; i++) {
        render_pair(i);
        snprintf(fn, sizeof fn, "%s/o_s_%02d.raw", dir, i);
        FILE *f = fopen(fn, "rb"); if (!f) { fprintf(stderr, "missing %s\n", fn); return 1; }
        fread(out, 1, sizeof out, f); fclose(f);
        for (int y = 2; y < H - 2; y += 2) for (int x = 2; x < W - 2; x += 2) {
            float v[5]; for (int c = 0; c < 5; c++) v[c] = out[(size_t)c * W * H + y * W + x] / 255.f;
            for (int c = 0; c < 3; c++) {
                float g = img[2][y][x][c];
                float r = img[0][y][x][c] - g; se_rep += r * r;
                float b = 0.5f * (img[0][y][x][c] + img[1][y][x][c]) - g; se_blend += b * b;
            }
            for (int a = 0; a < NK; a++) for (int b = 0; b < NK; b++) {
                float f0x = (v[0] - 0.5f) * ks[a], f0y = (v[1] - 0.5f) * ks[b];
                float f1x = (v[2] - 0.5f) * ks[a], f1y = (v[3] - 0.5f) * ks[b];
                for (int c = 0; c < 3; c++) {
                    float g = img[2][y][x][c];
                    float A = samp(0, x + f0x, y + f0y, c), B = samp(1, x + f1x, y + f1y, c);
                    float e0 = 0.5f * (A + B) - g, e1 = v[4] * A + (1 - v[4]) * B - g, e2 = (1 - v[4]) * A + v[4] * B - g;
                    se[a][b][0] += e0 * e0; se[a][b][1] += e1 * e1; se[a][b][2] += e2 * e2;
                }
            }
            n += 3;
        }
    }
    double best = 1e30; int ba = 0, bb = 0, bm = 0;
    for (int a = 0; a < NK; a++) for (int b = 0; b < NK; b++) for (int m = 0; m < 3; m++)
        if (se[a][b][m] < best) { best = se[a][b][m]; ba = a; bb = b; bm = m; }
    #define PS(x) (10 * log10(1.0 / ((x) / n)))
    printf("repeat=%.2f dB blend=%.2f dB\n", PS(se_rep), PS(se_blend));
    printf("BEST kx=%.0f ky=%.0f mask=%d -> %.2f dB\n", ks[ba], ks[bb], bm, PS(best));
    for (int m = 0; m < 3; m++) printf("  mask=%d at best k: %.2f dB\n", m, PS(se[ba][bb][m]));
    printf("  kx sweep (ky best, mask best):"); for (int a = 0; a < NK; a++) printf(" %.0f:%.2f", ks[a], PS(se[a][bb][bm])); printf("\n");
    printf("  ky sweep (kx best, mask best):"); for (int b = 0; b < NK; b++) printf(" %.0f:%.2f", ks[b], PS(se[ba][b][bm])); printf("\n");
    return 0;
}
