#version 450
// Self-test "game": the analytic scene of test/fgtest.cpp, rendered on the GPU.
layout(location = 0) out vec4 o;
layout(push_constant) uniform P { float t; float speed; vec2 size; } pc;

uint h2(ivec2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}
float vn(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    f = f * f * (3.0 - 2.0 * f);
    float a = float(h2(i) & 0xffffu) / 65535.0, b = float(h2(i + ivec2(1, 0)) & 0xffffu) / 65535.0;
    float c = float(h2(i + ivec2(0, 1)) & 0xffffu) / 65535.0, d = float(h2(i + ivec2(1, 1)) & 0xffffu) / 65535.0;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float tex(vec2 p, float s) {
    ivec2 q = ivec2(floor(p / (40.0 * s)));
    return 0.55 * vn(p / (18.0 * s)) + 0.3 * vn(p / (5.0 * s)) + 0.15 * float((q.x + q.y) & 1);
}

void main() {
    vec2 xy = gl_FragCoord.xy;
    float W = pc.size.x, H = pc.size.y, t = pc.t, sp = pc.speed;
    float s = H / 432.0;  // scale features with resolution
    float v = tex(vec2(xy.x + 160.0 * sp * s * t, xy.y + 25.0 * s * sin(t * 0.9)), s);
    vec3 c = vec3(0.25 + 0.6 * v, 0.3 + 0.5 * v, 0.45 + 0.4 * v);
    float px = mod(xy.x + 480.0 * sp * s * t, 300.0 * s);
    if (px < 70.0 * s) {
        float w = tex(vec2(px + floor((xy.x + 480.0 * sp * s * t) / (300.0 * s)) * 97.0, xy.y), 0.6 * s);
        c = vec3(0.7 * w + 0.2, 0.35 * w, 0.2 * w);
    }
    vec2 cen = vec2(W * 0.5 + W * 0.33 * sin(1.1 * sp * t), H * 0.5 + H * 0.28 * sin(1.7 * sp * t));
    vec2 d = xy - cen;
    if (length(d) < min(W, H) * 0.2) {
        float a = 0.8 * sp * t;
        vec2 uv = vec2(d.x * cos(a) - d.y * sin(a), d.x * sin(a) + d.y * cos(a));
        float q = tex(uv + 500.0, 0.5 * s);
        c = vec3(0.95 * q, 0.85 * q + 0.1, 0.2);
    }
    if ((xy.y > 12.0 * s && xy.y < 44.0 * s && xy.x > 14.0 * s && xy.x < 260.0 * s) ||
        (xy.y > H - 40.0 * s && xy.y < H - 14.0 * s && xy.x > W - 300.0 * s && xy.x < W - 16.0 * s)) {
        bool st = (int(xy.x / (6.0 * s)) % 3 == 0) || (int(xy.y / (5.0 * s)) % 3 == 1);
        c = st ? vec3(1.0) : vec3(0.05, 0.05, 0.08);
    }
    o = vec4(c, 1.0);
}
