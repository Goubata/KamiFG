// On-device self test for OpenGL ES games: a fake GL game renders the animated scene
// with GLES and swaps through the (hooked) EGL entry points, so the GL -> Vulkan bridge,
// the hook layer and the frame-generation engine are all exercised for real.
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <android/native_window_jni.h>
#include <jni.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <map>
#include <random>
#include <string>

#include "../fg.h"
#include "../log.h"

bool kfg_install_vulkan_hooks();
bool kfg_install_gl_hooks();
extern int g_kamifg_verbose;
std::string st_read_stats(const char *data_dir);
void st_begin();
double st_cpu_seconds();
std::string st_analyze(const std::string &header, std::map<uint64_t, double> &content, int64_t start, double wall,
                       double cpu, const char *data_dir, const std::string &stats);

namespace {

int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

const char *kVs = "#version 300 es\n"
                  "void main(){ vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));"
                  " gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";

// GLSL ES port of selftest/scene.frag
const char *kFs = R"(#version 300 es
precision highp float;
precision highp int;
out vec4 o;
uniform float t; uniform float speed; uniform vec2 size;
uint h2(ivec2 p) { uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return h ^ (h >> 16); }
float vn(vec2 p) { ivec2 i = ivec2(floor(p)); vec2 f = p - vec2(i); f = f * f * (3.0 - 2.0 * f);
  float a = float(h2(i) & 0xffffu) / 65535.0, b = float(h2(i + ivec2(1, 0)) & 0xffffu) / 65535.0;
  float c = float(h2(i + ivec2(0, 1)) & 0xffffu) / 65535.0, d = float(h2(i + ivec2(1, 1)) & 0xffffu) / 65535.0;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y); }
float tex(vec2 p, float s) { ivec2 q = ivec2(floor(p / (40.0 * s)));
  return 0.55 * vn(p / (18.0 * s)) + 0.3 * vn(p / (5.0 * s)) + 0.15 * float((q.x + q.y) & 1); }
void main() {
  vec2 xy = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y);
  float W = size.x, H = size.y, sp = speed, s = H / 432.0;
  float v = tex(vec2(xy.x + 160.0 * sp * s * t, xy.y + 25.0 * s * sin(t * 0.9)), s);
  vec3 c = vec3(0.25 + 0.6 * v, 0.3 + 0.5 * v, 0.45 + 0.4 * v);
  float px = mod(xy.x + 480.0 * sp * s * t, 300.0 * s);
  if (px < 70.0 * s) { float w = tex(vec2(px + floor((xy.x + 480.0 * sp * s * t) / (300.0 * s)) * 97.0, xy.y), 0.6 * s);
    c = vec3(0.7 * w + 0.2, 0.35 * w, 0.2 * w); }
  vec2 cen = vec2(W * 0.5 + W * 0.33 * sin(1.1 * sp * t), H * 0.5 + H * 0.28 * sin(1.7 * sp * t));
  vec2 d = xy - cen;
  if (length(d) < min(W, H) * 0.2) { float a = 0.8 * sp * t;
    vec2 uv = vec2(d.x * cos(a) - d.y * sin(a), d.x * sin(a) + d.y * cos(a));
    float q = tex(uv + 500.0, 0.5 * s); c = vec3(0.95 * q, 0.85 * q + 0.1, 0.2); }
  if ((xy.y > 12.0 * s && xy.y < 44.0 * s && xy.x > 14.0 * s && xy.x < 260.0 * s) ||
      (xy.y > H - 40.0 * s && xy.y < H - 14.0 * s && xy.x > W - 300.0 * s && xy.x < W - 16.0 * s)) {
    bool st = (int(xy.x / (6.0 * s)) % 3 == 0) || (int(xy.y / (5.0 * s)) % 3 == 1);
    c = st ? vec3(1.0) : vec3(0.05, 0.05, 0.08); }
  o = vec4(c, 1.0);
}
)";

GLuint compile(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        LOGE("gltest: shader: %s", log);
    }
    return s;
}

std::string run_gl(ANativeWindow *win, int src_fps, int target, int seconds, int engine, int quality, int mode,
                   float speed, const char *data_dir) {
    fg_config_defaults(&g_cfg);
    g_cfg.targeted = engine >= 0;
    g_cfg.engine = engine < 0 ? 0 : engine;
    g_cfg.quality = quality;
    g_cfg.mode = mode;
    g_cfg.target_fps = target;
    g_cfg.min_source_fps = 0;
    g_cfg.stats = 1;
    g_cfg.gl = 1;
    snprintf(g_cfg.package, sizeof(g_cfg.package), "io.kamifg.app");
    snprintf(g_cfg.data_dir, sizeof(g_cfg.data_dir), "%s", data_dir);
    // optional extra keys for experiments (e.g. hdr=1): /data/local/tmp/kamifg/selftest_extra.conf
    if (FILE *xf = fopen("/data/local/tmp/kamifg/selftest_extra.conf", "r")) {
        char xb[2048];
        size_t xn = fread(xb, 1, sizeof(xb), xf);
        fclose(xf);
        fg_config_parse(&g_cfg, xb, xn);
    }
    g_kamifg_verbose = 1;
    static bool hooked = false;
    if (!hooked) {
        if (!kfg_install_vulkan_hooks() || !kfg_install_gl_hooks()) return "ERROR hooks not installed";
        hooked = true;
    }
    st_begin();

    EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(dpy, nullptr, nullptr);
    const EGLint ca[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_SURFACE_TYPE, EGL_WINDOW_BIT, EGL_RED_SIZE, 8,
                         EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE};
    EGLConfig cfg;
    EGLint nc = 0;
    if (!eglChooseConfig(dpy, ca, &cfg, 1, &nc) || nc < 1) return "ERROR no EGL config";
    EGLSurface surf = eglCreateWindowSurface(dpy, cfg, win, nullptr);  // hooked: bridged
    const EGLint xa[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, xa);
    if (surf == EGL_NO_SURFACE || ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, surf, surf, ctx))
        return "ERROR EGL setup failed";
    eglSwapInterval(dpy, 0);  // the test paces itself (jittery game)
    EGLint w = 0, h = 0;
    eglQuerySurface(dpy, surf, EGL_WIDTH, &w);
    eglQuerySurface(dpy, surf, EGL_HEIGHT, &h);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, compile(GL_VERTEX_SHADER, kVs));
    glAttachShader(prog, compile(GL_FRAGMENT_SHADER, kFs));
    glLinkProgram(prog);
    glUseProgram(prog);
    GLint ut = glGetUniformLocation(prog, "t"), us = glGetUniformLocation(prog, "speed"),
          uz = glGetUniformLocation(prog, "size");
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glViewport(0, 0, w, h);

    std::mt19937 rng(11);
    std::uniform_real_distribution<double> jit(0.75, 1.25);
    std::map<uint64_t, double> content;
    const int64_t start = now_ns();
    const double cpu0 = st_cpu_seconds();
    double t = 0;
    uint64_t seq = 0;
    while (t < seconds) {
        double dt = 1.0 / src_fps * jit(rng);
        if (seq % 60 == 59) dt *= 2.2;
        t += dt;
        int64_t due = start + (int64_t)(t * 1e9);
        while (now_ns() < due) usleep(300);
        glUniform1f(ut, (float)t);
        glUniform1f(us, speed);
        glUniform2f(uz, (float)w, (float)h);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        seq++;
        content[seq] = t;
        eglSwapBuffers(dpy, surf);  // hooked
    }
    usleep(500000);
    const double wall = (now_ns() - start) / 1e9;
    const double cpu = st_cpu_seconds() - cpu0;
    std::string stats = st_read_stats(data_dir);
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    eglDestroySurface(dpy, surf);  // hooked: bridge + FG torn down
    char hdr[512];
    snprintf(hdr, sizeof(hdr),
             "OpenGL ES game via bridge, surface %dx%d\n"
             "src_fps=%d target=%d engine=%d quality=%d mode=%d speed=%.1f seconds=%d\n",
             w, h, src_fps, target, engine, quality, mode, speed, seconds);
    std::string out = st_analyze(hdr, content, start, wall, cpu, data_dir, stats);
    LOGI("SELFTEST\n%s", out.c_str());
    return out;
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL Java_io_kamifg_app_SelfTest_nativeRunGl(JNIEnv *env, jclass, jobject surface,
                                                                            jint src, jint target, jint secs,
                                                                            jint engine, jint quality, jint mode,
                                                                            jfloat speed, jstring dataDir) {
    ANativeWindow *win = ANativeWindow_fromSurface(env, surface);
    const char *dd = env->GetStringUTFChars(dataDir, nullptr);
    std::string r = win ? run_gl(win, src, target, secs, engine, quality, mode, speed, dd) : "ERROR no window";
    env->ReleaseStringUTFChars(dataDir, dd);
    if (win) ANativeWindow_release(win);
    return env->NewStringUTF(r.c_str());
}
