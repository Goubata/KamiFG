#version 450
// Self-test 3D "game": a plaza rendered by analytic ray casting with a real depth buffer.
//   floor: tiles, polished stone, asphalt road, grass, a puddle the game reflects itself, mirror-
//   polished marble, a bumpy steel plate, a wooden deck, sand, a shallow pool the game does NOT
//   reflect (KamiFG should: mirror-like), each with its own reflection type and roughness
//   objects: crates and pillars along the way, lamp posts, a walking person, buildings, sky + sun
//   HUD: opaque text / minimap, semi-transparent joystick and buttons (background shows through)
//   rain (pc.rain): falling streaks; the game draws no shadows or AO of its own, so KamiFG's
//   lighting effects can be judged against known geometry
layout(location = 0) out vec4 o;
layout(push_constant) uniform P { float t; float speed; vec2 size; float rain; float hud; float pad0, pad1; } pc;

const vec3 SUN = normalize(vec3(-0.45, 0.5, -0.75));  // the sun: lights the scene, high on the left behind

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
float fbm(vec2 p) { return 0.5 * vn(p) + 0.3 * vn(p * 2.7) + 0.2 * vn(p * 7.1); }

struct Hit { float t; vec3 n; int id; vec3 p; };

void box(vec3 ro, vec3 rd, vec3 c, vec3 h, int id, inout Hit H) {
    vec3 inv = 1.0 / rd;
    vec3 t0 = (c - h - ro) * inv, t1 = (c + h - ro) * inv;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    float a = max(max(tn.x, tn.y), tn.z), b = min(min(tf.x, tf.y), tf.z);
    if (a > 0.0 && a < b && a < H.t) {
        H.t = a; H.id = id;
        H.n = -sign(rd) * step(tn.yzx, tn.xyz) * step(tn.zxy, tn.xyz);
    }
}
void sphere(vec3 ro, vec3 rd, vec3 c, float r, int id, inout Hit H) {
    vec3 oc = ro - c;
    float b = dot(oc, rd), q = dot(oc, oc) - r * r, d = b * b - q;
    if (d < 0.0) return;
    float t = -b - sqrt(d);
    if (t > 0.0 && t < H.t) { H.t = t; H.id = id; H.n = normalize(ro + rd * t - c); }
}
void cyl(vec3 ro, vec3 rd, vec3 c, float r, float y0, float y1, int id, inout Hit H) {  // vertical
    vec2 o2 = ro.xz - c.xz, d2 = rd.xz;
    float a = dot(d2, d2), b = dot(o2, d2), q = dot(o2, o2) - r * r, d = b * b - a * q;
    if (d < 0.0 || a < 1e-6) return;
    float t = (-b - sqrt(d)) / a;
    float y = ro.y + rd.y * t;
    if (t > 0.0 && t < H.t && y > y0 && y < y1) { H.t = t; H.id = id; H.n = normalize(vec3(o2 + d2 * t, 0.0).xzy); }
}

vec3 person_pos(float t) { return vec3(2.6 * t * pc.speed + 5.0, 0.0, -0.8 + 0.5 * sin(t * 0.7)); }

Hit trace(vec3 ro, vec3 rd, float t) {
    Hit H; H.t = 1e9; H.id = 0; H.n = vec3(0.0, 1.0, 0.0);
    if (rd.y < 0.0) { float tp = -ro.y / rd.y; if (tp < H.t) { H.t = tp; H.id = 1; H.n = vec3(0.0, 1.0, 0.0); } }
    // crates and pillars every 7 m on both sides, lamp posts every 11 m
    float base = floor(ro.x / 7.0);
    for (int i = -1; i < 8; i++) {
        float x = (base + float(i)) * 7.0;
        float k = float(h2(ivec2(int(base) + i, 3)) & 255u) / 255.0;
        box(ro, rd, vec3(x + 1.0, 0.45, -3.2 - 0.6 * k), vec3(0.45 + 0.2 * k, 0.45 + 0.25 * k, 0.45), 2, H);  // crate
        box(ro, rd, vec3(x + 3.5, 1.6, 3.4), vec3(0.3, 1.6, 0.3), 3, H);                                    // pillar
    }
    float lb = floor(ro.x / 11.0);
    for (int i = -1; i < 6; i++) cyl(ro, rd, vec3((lb + float(i)) * 11.0 + 6.0, 0.0, -1.9), 0.06, 0.0, 3.4, 4, H);
    // buildings across the far side
    float bb = floor(ro.x / 9.0);
    for (int i = -3; i < 10; i++) {
        float x = (bb + float(i)) * 9.0;
        float k = float(h2(ivec2(int(bb) + i, 9)) & 255u) / 255.0;
        box(ro, rd, vec3(x, 5.0 + 6.0 * k, -16.0), vec3(3.6, 5.0 + 6.0 * k, 3.0), 5, H);
    }
    // the person walking ahead of the camera
    vec3 pp = person_pos(t);
    cyl(ro, rd, pp, 0.22, 0.0, 1.45, 6, H);
    sphere(ro, rd, pp + vec3(0.0, 1.62, 0.0), 0.17, 7, H);
    H.p = ro + rd * H.t;
    return H;
}

// floor material: 0 tiles, 1 polished stone, 2 asphalt, 3 grass, 4 puddle (reflects the scene),
// 5 mirror marble, 6 steel plate (bumps), 7 wooden deck, 8 sand, 9 pool (not reflected by the game)
int floor_mat(vec2 xz) {
    if (xz.y > 6.0 && xz.y < 10.0) return 2;
    if (xz.y < -6.0 && xz.y > -9.0) return 3;
    float m = mod(xz.x, 28.0);
    if (m > 9.0 && m < 15.0 && xz.y > -2.5 && xz.y < 2.0) return 1;
    if (m > 15.0 && m < 20.0 && xz.y > -2.5 && xz.y < 2.0) return 5;
    if (m > 20.0 && m < 24.0 && xz.y > -2.5 && xz.y < 2.0) return 6;
    if (m > 0.5 && m < 5.0 && xz.y > -2.5 && xz.y < 2.0) return 7;
    if (xz.y > 2.5 && xz.y < 5.8 && m > 15.0 && m < 26.0) return 9;
    if (xz.y > 2.0 && xz.y < 6.0 && m > 3.0 && m < 10.0) return 8;
    vec2 q = vec2(mod(xz.x, 19.0) - 13.0, xz.y + 4.5);
    if (dot(q, q * vec2(0.5, 1.5)) < 2.2 + 0.4 * vn(xz * 1.3)) return 4;
    return 0;
}

vec3 sky(vec3 rd) {
    vec3 c = mix(vec3(0.75, 0.82, 0.9), vec3(0.3, 0.5, 0.85), smoothstep(0.0, 0.5, rd.y));
    float s = max(dot(rd, SUN), 0.0);
    c += vec3(1.0, 0.9, 0.7) * (pow(s, 600.0) * 6.0 + pow(s, 12.0) * 0.35);
    return c;
}

vec3 shade(Hit H, vec3 rd, float t) {
    vec3 n = H.n, p = H.p, alb;
    if (H.id == 0) return sky(rd);
    if (H.id == 1) {
        int m = floor_mat(p.xz);
        if (m == 0) {
            vec2 g = abs(fract(p.xz / 0.8) - 0.5);
            float grout = step(0.46, max(g.x, g.y));
            alb = mix(vec3(0.62, 0.58, 0.52) * (0.85 + 0.3 * fbm(p.xz * 3.0)), vec3(0.3), grout);
        } else if (m == 1) alb = vec3(0.78, 0.76, 0.74) * (0.95 + 0.05 * vn(p.xz * 0.7));
        else if (m == 2) alb = vec3(0.17) * (0.8 + 0.4 * fbm(p.xz * 9.0));
        else if (m == 3) alb = vec3(0.18, 0.42, 0.12) * (0.6 + 0.8 * fbm(p.xz * 14.0));
        else if (m == 5) {  // marble: pale with dark veins
            float v = abs(sin(p.x * 1.7 + 3.0 * fbm(p.xz * 0.9)));
            alb = vec3(0.86, 0.85, 0.83) * (0.82 + 0.18 * smoothstep(0.0, 0.25, v));
        } else if (m == 6) {  // steel diamond plate: raised ridges
            vec2 d = fract(vec2(p.x + p.z, p.x - p.z) / 0.35) - 0.5;
            float ridge = step(abs(d.x), 0.08) * step(abs(d.y), 0.3);
            alb = vec3(0.45, 0.47, 0.5) * (0.9 + 0.35 * ridge);
            n = normalize(vec3(0.25 * ridge * sign(d.y), 1.0, 0.25 * ridge * sign(d.x)));
        } else if (m == 7) {  // planks along x
            float pl = fract(p.z / 0.25);
            alb = vec3(0.45, 0.3, 0.17) * (0.7 + 0.4 * fbm(vec2(p.x * 0.6, floor(p.z / 0.25) * 7.0 + p.x * 4.0))) * (pl < 0.06 ? 0.4 : 1.0);
        } else if (m == 8) alb = vec3(0.76, 0.68, 0.5) * (0.85 + 0.25 * fbm(p.xz * 20.0));
        else if (m == 9) {  // water: dark, with slight ripples
            alb = vec3(0.08, 0.14, 0.18) * (0.9 + 0.2 * vn(p.xz * 6.0 + pc.t));
        } else alb = vec3(0.12, 0.15, 0.2);
    } else if (H.id == 2) alb = vec3(0.55, 0.38, 0.2) * (0.75 + 0.4 * fbm(p.xy * 6.0 + p.z));
    else if (H.id == 3) alb = vec3(0.7, 0.7, 0.72);
    else if (H.id == 4) alb = vec3(0.15);
    else if (H.id == 5) {
        vec2 w = fract(vec2(p.x + p.z, p.y) / vec2(1.4, 1.8));
        alb = (w.x > 0.25 && w.y > 0.3) ? vec3(0.35, 0.45, 0.55) : vec3(0.6, 0.58, 0.55);
    } else if (H.id == 6) alb = vec3(0.95, 0.5, 0.12);
    else alb = vec3(0.9, 0.75, 0.65);
    float dif = max(dot(n, SUN), 0.0);  // lit by the sun (no shadows: KamiFG adds them)
    vec3 c = alb * (0.45 + 0.75 * dif);
    // only the puddle has a reflection drawn by the "game" itself
    if (H.id == 1 && floor_mat(p.xz) == 4) {
        vec3 rr = reflect(rd, n);
        Hit R = trace(p + n * 0.01, rr, t);
        vec3 rc = R.id == 0 ? sky(rr) : alb * 0.0 + (R.id == 1 ? vec3(0.5) : vec3(0.0)) + 0.6 * vec3(0.6);
        if (R.id >= 2) rc = vec3(0.4) * (0.45 + 0.75 * max(dot(R.n, SUN), 0.0));
        c = mix(c, rc, 0.75);
    }
    // distance haze
    return mix(c, vec3(0.72, 0.8, 0.88), 1.0 - exp(-H.t * 0.012));
}

void main() {
    // a portrait surface shows the game landscape and rotated, the way landscape games render into a
    // portrait-native swapchain: landscape x = image y, landscape y = image x
    vec2 xy = gl_FragCoord.xy;
    float W = pc.size.x, H_ = pc.size.y, t = pc.t;
    if (W < H_) { xy = xy.yx; W = pc.size.y; H_ = pc.size.x; }
    vec2 uv = (xy - 0.5 * vec2(W, H_)) / H_;
    uv.y = -uv.y;
    // camera: walks along +x, looks slightly toward -z with a gentle sway
    vec3 ro = vec3(2.6 * t * pc.speed, 1.7, 2.2);
    float yaw = -0.25 + 0.18 * sin(t * 0.37);
    vec3 fw = normalize(vec3(cos(yaw), -0.12, sin(yaw)));
    vec3 rt = normalize(cross(fw, vec3(0.0, 1.0, 0.0))), up = cross(rt, fw);
    vec3 rd = normalize(fw + uv.x * 1.15 * rt + uv.y * 1.15 * up);
    Hit h = trace(ro, rd, t);
    vec3 c = shade(h, rd, t);
    // reversed-Z depth like most modern engines (near = 0.1, sky = 0)
    float vz = h.id == 0 ? 1e9 : h.t * dot(rd, fw);
    gl_FragDepth = clamp(0.1 / vz, 0.0, 1.0);

    // rain: thin falling streaks over the whole view
    if (pc.rain > 0.0) {
        vec2 q = vec2(xy.x / W * 180.0, xy.y / H_ * 6.0 - t * 14.0 + float(h2(ivec2(int(xy.x / W * 180.0), 1)) & 255u) / 40.0);
        float col_ = fract(q.x), row = fract(q.y);
        float streak = step(0.92, col_) * step(row, 0.18) * step(0.55, float(h2(ivec2(floor(q))) & 255u) / 255.0);
        c = mix(c, vec3(0.85, 0.88, 0.92), 0.45 * streak * pc.rain);
        c *= 1.0 - 0.15 * pc.rain;
    }
    c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));

    if (pc.hud > 0.0) {
        float s = min(W, H_) / 432.0;
        // opaque: text bars (top left) and a minimap (top right)
        if (xy.y > 12.0 * s && xy.y < 44.0 * s && xy.x > 14.0 * s && xy.x < 260.0 * s) {
            bool st = (int(xy.x / (6.0 * s)) % 3 == 0) || (int(xy.y / (5.0 * s)) % 3 == 1);
            c = st ? vec3(1.0) : vec3(0.05, 0.05, 0.08);
        }
        vec2 mm = xy - vec2(W - 70.0 * s, 70.0 * s);
        if (length(mm) < 52.0 * s) c = length(mm) > 48.0 * s ? vec3(0.95) : vec3(0.15, 0.2, 0.18) + 0.1 * step(0.5, fract(mm.x / (9.0 * s)));
        // semi-transparent: joystick (bottom left) and action buttons (bottom right)
        vec2 js = xy - vec2(110.0 * s, H_ - 110.0 * s);
        float r = length(js);
        float ring = smoothstep(2.5 * s, 0.0, abs(r - 78.0 * s));
        float knob = smoothstep(30.0 * s, 28.0 * s, r);
        c = mix(c, vec3(1.0), 0.55 * ring + 0.25 * knob);
        for (int i = 0; i < 3; i++) {
            vec2 bp = xy - vec2(W - (70.0 + 85.0 * float(i)) * s, H_ - (80.0 + 40.0 * float(i & 1)) * s);
            float br = length(bp);
            c = mix(c, vec3(1.0), 0.5 * smoothstep(2.0 * s, 0.0, abs(br - 34.0 * s)) + 0.18 * step(br, 34.0 * s));
        }
    }
    o = vec4(c, 1.0);
}
