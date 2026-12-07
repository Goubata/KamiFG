#version 320 es
precision highp float;
precision highp int;
// Frame synthesis at time t in (0,1) between real frames A (t=0) and B (t=1).
//
// Candidates (each gives a pair of samples ca from A, cb from B):
//   zero motion, GPU block flow, NPU learned flow, and -- where nothing matches --
//   the four surrounding GPU grid vectors (motion-boundary repair).
// The candidate whose two samples agree best wins (photometric consistency). This
// keeps static HUD/UI pixels exact, lets NPU and GPU flow cover for each other per
// pixel, and never invents content that is in neither frame.
layout(location = 0) out mediump vec4 outColor;

layout(binding = 0) uniform mediump sampler2D A;
layout(binding = 1) uniform mediump sampler2D B;
layout(binding = 2) uniform sampler2D gpuFlow;  // xy: centred half displacement (full px)
layout(binding = 3) uniform sampler2D npuFlow;  // xy: F(.5->0), zw: F(.5->1) (full px)
layout(binding = 4) uniform mediump sampler2D npuMask;
layout(binding = 5, std430) readonly buffer Stats { uint s[]; } stats;
layout(binding = 6) uniform mediump sampler2D Prev;
// neural lighting (experimental): AO of frames A and B (1 = unoccluded), game orientation
layout(binding = 7) uniform mediump sampler2D AoA;
layout(binding = 8) uniform mediump sampler2D AoB;
layout(binding = 9) uniform sampler2D RfA;   // reflection: weight, mirror line, axis
layout(binding = 10) uniform sampler2D RfB;  // a third frame (before A) for the static-overlay lock
layout(binding = 11) uniform mediump sampler2D ShA;  // fine 3D shading from the game's depth: r = multiplier
layout(binding = 12) uniform mediump sampler2D ShB;
layout(binding = 13) uniform sampler2D RhA;  // reflections traced in 3D: hit uv, weight, roughness
layout(binding = 14) uniform sampler2D RhB;
layout(binding = 15) uniform sampler2D GiA;  // bounced light: rgb, a = direction it comes from (angle / pi)
layout(binding = 16) uniform sampler2D GiB;

layout(push_constant) uniform P {
    vec2 inv_size;
    float t;
    int flags;        // 1 gpu, 2 npu, 4 hud protect, 8 scene cut, 16 boundary repair, 32 sharp resample, 64 patch selection, 128 HDR out, 256 sRGB target, 512 static lock, 1024 stable selection
    ivec2 gsize;      // GPU flow grid size
    int stats_base;
    float occl;       // occlusion sharpening strength
    float hdr_white;    // nits of SDR white (paper white)
    float hdr_peak;     // nits of the brightest highlight
    float hdr_boost;    // 0..1: how far highlights are stretched toward the peak
    float hdr_gamma;    // SDR decode gamma, 0 = sRGB curve
    float hdr_contrast; // S-curve strength, 1 = unchanged (black and white fixed)
    float hdr_sat;      // saturation, 1 = as drawn
    float hdr_lw;       // panel peak nits (HLG display reference)
    int hdr_tf;         // 0 HLG, 1 PQ
} pc;

mediump vec4 ca_best, cb_best;
mediump float err_best;
float wa_hint;  // -1 = use time weights, otherwise weight of A from NPU mask
vec2 ua_best, ub_best;  // winner's t-independent vectors: A at p + 2t*ua, B at p + 2(1-t)*ub
float ts;               // time at which candidates are compared (0.5 = stable across a pair)
vec2 g_fa, g_fb;        // final displacements of A and B for this pixel (effects follow them)
float g_wb;             // weight of B in the output

// Catmull-Rom (5 bilinear taps): generated frames keep the sharpness of real ones, so
// the output does not alternate sharp/soft (perceived as shimmer and lost smoothness)
mediump vec4 sample_cr(mediump sampler2D tex, vec2 px) {
    vec2 tsz = 1.0 / pc.inv_size;
    vec2 t1 = floor(px - 0.5) + 0.5;
    vec2 f = px - t1;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 p0 = (t1 - 1.0) * pc.inv_size, p3 = (t1 + 2.0) * pc.inv_size;
    vec2 p12 = (t1 + w2 / w12) * pc.inv_size;
    vec4 r = texture(tex, vec2(p12.x, p0.y)) * (w12.x * w0.y) + texture(tex, vec2(p0.x, p12.y)) * (w0.x * w12.y) +
             texture(tex, p12) * (w12.x * w12.y) + texture(tex, vec2(p3.x, p12.y)) * (w3.x * w12.y) +
             texture(tex, vec2(p12.x, p3.y)) * (w12.x * w3.y);
    float n = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return clamp(r / n, 0.0, 1.0);
}

mediump float diff(mediump vec4 a, mediump vec4 b) {
    mediump vec3 d = abs(a.rgb - b.rgb);
    return d.r * 0.3 + d.g * 0.55 + d.b * 0.15;
}

void try_cand(vec2 p, vec2 ua, vec2 ub, float bias, float hint) {
    vec2 fa = 2.0 * ts * ua, fb = 2.0 * (1.0 - ts) * ub;
    mediump vec4 a = texture(A, (p + fa) * pc.inv_size);
    mediump vec4 b = texture(B, (p + fb) * pc.inv_size);
    mediump float e = diff(a, b);
    // patch cost >= half the centre cost: a candidate that cannot win skips the extra taps
    // (identical result, far fewer fetches)
    if ((pc.flags & 64) != 0 && e * 0.5 + bias < err_best) {
        // patch consistency: two diagonal bilinear taps (each a 2x2 footprint) make the
        // choice robust in flat/repetitive texture -- no isolated wrong-vector pixels
        vec2 o1 = vec2(1.5, 1.5), o2 = vec2(-1.5, 1.5);
        e = e * 0.5 + 0.25 * (diff(texture(A, (p + fa + o1) * pc.inv_size), texture(B, (p + fb + o1) * pc.inv_size)) +
                              diff(texture(A, (p + fa - o1) * pc.inv_size), texture(B, (p + fb - o1) * pc.inv_size))) * 0.5 +
            0.25 * (diff(texture(A, (p + fa + o2) * pc.inv_size), texture(B, (p + fb + o2) * pc.inv_size)) +
                    diff(texture(A, (p + fa - o2) * pc.inv_size), texture(B, (p + fb - o2) * pc.inv_size))) * 0.5;
    }
    else if ((pc.flags & 64) != 0) e = e * 0.5 + 0.5;  // bounded out: cannot win
    e += bias;
    if (e < err_best) {
        err_best = e;
        ca_best = a;
        cb_best = b;
        wa_hint = hint;
        ua_best = ua;
        ub_best = ub;
    }
}

void synth() {
    vec2 p = gl_FragCoord.xy;
    float t = pc.t;
    g_fa = vec2(0.0);
    g_fb = vec2(0.0);
    g_wb = t >= 0.5 ? 1.0 : 0.0;
    // 2048: HDR conversion of a real frame while nothing is generated (copy, no search)
    if ((pc.flags & 2048) != 0) {
        outColor = texture(B, p * pc.inv_size);
        return;
    }

    if ((pc.flags & 8) != 0) {
        uint n = max(stats.s[pc.stats_base + 2], 1u);
        float best = float(stats.s[pc.stats_base + 0]) / (4096.0 * float(n));
        float zero = float(stats.s[pc.stats_base + 1]) / (4096.0 * float(n));
        // after motion compensation the frames still disagree strongly: scene cut
        if (best > 0.11 && best > zero * 0.75) {
            outColor = t < 0.5 ? texture(A, p * pc.inv_size) : texture(B, p * pc.inv_size);
            return;
        }
    }

    err_best = 1e9;
    wa_hint = -1.0;

    // zero motion: exact for static content; slight preference only with HUD protection
    // 1024: temporally stable selection -- every frame generated between the same two real
    // frames compares candidates at t = .5, so the chosen motion does not flip from one
    // generated frame to the next (shimmer); the winner is then sampled at the real t
    ts = (pc.flags & 1024) != 0 ? 0.5 : t;
    try_cand(p, vec2(0.0), vec2(0.0), (pc.flags & 4) != 0 ? -0.004 : 0.002, -1.0);

    // three-frame static-overlay lock: identical at the same place in three frames means a
    // HUD / text / dial pixel (moving scenery practically never stays put that long). It is
    // never re-drawn from moving background -- no broken digits, no swimming gauges.
    if ((pc.flags & 512) != 0) {
        mediump vec4 c = texture(Prev, p * pc.inv_size);
        if (diff(ca_best, cb_best) < 0.010 && diff(c, ca_best) < 0.010) {
            outColor = mix(ca_best, cb_best, t);
            return;
        }
    }

    if ((pc.flags & 1) != 0) {
        vec2 c = texture(gpuFlow, p * pc.inv_size).xy;
        // still pixel fast path: both frames agree in place and the local motion is
        // ~zero -- nothing can pass through here, the remaining candidates are skipped
        if (err_best < 0.006 && dot(c, c) < 0.0625) {
            outColor = mix(ca_best, cb_best, t);
            return;
        }
        try_cand(p, -c, c, 0.0, -1.0);
    }
    if ((pc.flags & 2) != 0) {
        vec4 f = texture(npuFlow, p * pc.inv_size);
        float m = texture(npuMask, p * pc.inv_size).r;
        try_cand(p, f.xy, f.zw, -0.001, m);
    }

    // motion boundary repair: bilinear flow mixes two motions at object edges; where the
    // surrounding grid vectors really differ, try each pure vector instead. Smoothly
    // moving texture (all neighbours alike) skips the extra colour fetches entirely.
    if ((pc.flags & 17) == 17 && err_best > 0.035) {
        vec2 gp = p * pc.inv_size * vec2(pc.gsize) - 0.5;
        ivec2 g0 = ivec2(floor(gp));
        vec2 c0 = texelFetch(gpuFlow, clamp(g0, ivec2(0), pc.gsize - 1), 0).xy;
        vec2 c1 = texelFetch(gpuFlow, clamp(g0 + ivec2(1, 0), ivec2(0), pc.gsize - 1), 0).xy;
        vec2 c2 = texelFetch(gpuFlow, clamp(g0 + ivec2(0, 1), ivec2(0), pc.gsize - 1), 0).xy;
        vec2 c3 = texelFetch(gpuFlow, clamp(g0 + ivec2(1, 1), ivec2(0), pc.gsize - 1), 0).xy;
        vec2 lo = min(min(c0, c1), min(c2, c3)), hi = max(max(c0, c1), max(c2, c3));
        if (max(hi.x - lo.x, hi.y - lo.y) > 0.5) {  // > 1 px of displacement disagreement
            // a pure grid vector must be clearly better than the smooth field: the candidate
            // set changes at every cell edge, so near-ties would flip and draw square tiles
            float rb = 0.004 + 0.3 * err_best;
            try_cand(p, -c0, c0, rb, -1.0);
            try_cand(p, -c1, c1, rb, -1.0);
            try_cand(p, -c2, c2, rb, -1.0);
            try_cand(p, -c3, c3, rb, -1.0);
        }
    }

    // blend weights: temporal distance, sharpened toward the nearer frame where the
    // two warped samples disagree (occlusion / disocclusion) to avoid ghosting
    float wb = t;
    if (wa_hint >= 0.0) {
        float a = (1.0 - t) * wa_hint, b = t * (1.0 - wa_hint);
        wb = b / max(a + b, 1e-4);
    }
    float k = 1.0 + pc.occl * smoothstep(0.03, 0.15, err_best);
    wb = clamp((wb - 0.5) * k + 0.5, 0.0, 1.0);
    vec2 fa = 2.0 * t * ua_best, fb = 2.0 * (1.0 - t) * ub_best;
    if ((pc.flags & 32) != 0) {
        // sharp resample of the winner only (bilinear stays for the candidate search);
        // a frame whose weight is negligible is not refetched
        if (wb < 0.98) ca_best = sample_cr(A, p + fa);
        if (wb > 0.02) cb_best = sample_cr(B, p + fb);
    } else if (ts != t) {  // stable selection without the sharp pass: sample the winner at t
        ca_best = texture(A, (p + fa) * pc.inv_size);
        cb_best = texture(B, (p + fb) * pc.inv_size);
    }
    outColor = mix(ca_best, cb_best, wb);
    g_fa = fa;
    g_fb = fb;
    g_wb = wb;
}

// ---- SDR -> HDR (HLG, BT.2020) output: inverse tone mapping that keeps the SDR look
// for midtones and expands highlights into the panel's HDR headroom
vec3 srgb_to_linear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 linear_to_srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }

float hlg_oetf(float e) {
    const float a = 0.17883277, b = 0.28466892, c = 0.55991073;
    return e <= 1.0 / 12.0 ? sqrt(3.0 * e) : a * log(12.0 * e - b) + c;
}

float pq_oetf(float nits) {
    float l = pow(clamp(nits / 10000.0, 0.0, 1.0), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * l) / (1.0 + 18.6875 * l), 78.84375);
}

vec3 to_hdr(vec3 c) {
    // 1. the SDR signal (0..1, display-encoded)
    vec3 x = (pc.flags & 256) != 0 ? linear_to_srgb(clamp(c, 0.0, 1.0)) : clamp(c, 0.0, 1.0);
    // 2. contrast: an S-curve that keeps black and white where they are
    if (pc.hdr_contrast > 1.0) x = mix(x, x * x * (3.0 - 2.0 * x), pc.hdr_contrast - 1.0);
    else if (pc.hdr_contrast < 1.0) x = mix(x, 0.5 - sin(asin(clamp(1.0 - 2.0 * x, -1.0, 1.0)) / 3.0), 1.0 - pc.hdr_contrast);
    // 3. to linear light with the chosen decode curve (higher gamma = deeper shadows)
    vec3 lin = pc.hdr_gamma <= 0.0 ? srgb_to_linear(x) : pow(x, vec3(pc.hdr_gamma));
    // 4. BT.709 -> BT.2020 primaries, then saturation around the luminance
    const mat3 M = mat3(0.6274, 0.0691, 0.0164,
                        0.3293, 0.9195, 0.0880,
                        0.0433, 0.0114, 0.8956);
    vec3 r = max(M * lin, 0.0);
    float y = dot(r, vec3(0.2627, 0.6780, 0.0593));
    r = max(vec3(y) + (r - vec3(y)) * pc.hdr_sat, 0.0);
    // 5. display light: SDR white at paper white, the brightest part stretched toward the peak
    float k = smoothstep(0.6, 1.0, y);
    float mult = 1.0 + (pc.hdr_peak / pc.hdr_white - 1.0) * pc.hdr_boost * k * k;
    vec3 nits = min(r * pc.hdr_white * mult, vec3(pc.hdr_peak));
    vec3 sig;
    if (pc.hdr_tf == 1) {
        sig = vec3(pq_oetf(nits.r), pq_oetf(nits.g), pq_oetf(nits.b));
    } else {
        // HLG: undo the panel's OOTF (Yd = Lw * E^g), then the HLG OETF
        float g = 1.2 + 0.42 * log(pc.hdr_lw / 1000.0) / log(10.0);
        vec3 e = pow(clamp(nits / pc.hdr_lw, 0.0, 1.0), vec3(1.0 / g));
        sig = vec3(hlg_oetf(e.r), hlg_oetf(e.g), hlg_oetf(e.b));
    }
    // an sRGB attachment re-encodes what we write: hand it the value that encodes to sig
    return (pc.flags & 256) != 0 ? srgb_to_linear(sig) : sig;
}

// joint bilateral upsample: the lighting is computed at a low resolution; each of the four
// surrounding lighting texels counts only as far as the full-resolution colour at its centre
// matches this pixel's colour, so shadows stop at object outlines instead of bleeding over them.
// The reflection's mirror line is averaged over the reflecting texels only.
vec4 g_rf;
vec4 lit_up(mediump sampler2D Lt, sampler2D Rt, mediump sampler2D Col, vec2 pos) {
    vec2 ls = vec2(textureSize(Lt, 0));
    vec2 uv = pos * pc.inv_size;
    vec3 cp = texture(Col, uv).rgb;
    vec2 x = uv * ls - 0.5;
    ivec2 i0 = ivec2(floor(x));
    vec2 f = x - vec2(i0);
    vec4 acc = vec4(0.0);
    float wsum = 0.0, rx = 0.0, ry = 0.0, rws = 0.0, rz = 0.0, rr = 0.0;
    for (int k = 0; k < 4; k++) {
        ivec2 o = ivec2(k & 1, k >> 1);
        ivec2 q = clamp(i0 + o, ivec2(0), ivec2(ls) - 1);
        float wb = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        vec3 cq = texture(Col, (vec2(q) + 0.5) / ls).rgb;
        vec3 d = abs(cq - cp);
        float wc = exp(-14.0 * (d.r + d.g + d.b));
        float w = wb * wc + 1e-4 * wb;
        acc += texelFetch(Lt, q, 0) * w;
        vec4 r = texelFetch(Rt, q, 0);
        rx += r.x * w;
        ry += r.y * r.x * w;
        rr += r.w * r.x * w;
        rws += r.x * w;
        rz = r.z;
        wsum += w;
    }
    g_rf = vec4(rx / wsum, rws > 1e-5 ? ry / rws : 0.0, rz, rws > 1e-5 ? rr / rws : 0.0);
    return acc / wsum;
}

// reflection colour: the full-resolution frame mirrored about the contact line (sharp)
float lum3(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// reflection colour: the full-resolution frame mirrored about the contact line.
//   bumps: the floor texture's own relief (its brightness gradient) bends the mirrored ray, so
//          tiles, ripples and grooves distort the reflection like real uneven surfaces
//   rough (g_rf.w): blurred and stretched along the mirror axis (like real glossy floors) and
//          only bright lights survive -- concrete or asphalt shows lamp streaks, not an image
vec3 refl_col(mediump sampler2D Col, vec2 pos) {
    vec2 guv = pos * pc.inv_size;
    bool ax = g_rf.z > 0.5;  // tensor y is game x
    vec2 along = ax ? vec2(pc.inv_size.x, 0.0) : vec2(0.0, pc.inv_size.y);
    vec2 across = ax ? vec2(0.0, pc.inv_size.y) : vec2(pc.inv_size.x, 0.0);
    float rough = g_rf.w;
    vec2 m = guv;
    if (ax) m.x = 2.0 * g_rf.y - guv.x;
    else m.y = 2.0 * g_rf.y - guv.y;
    // relief of the floor texture at this pixel (two-pixel central differences)
    float gA = lum3(texture(Col, guv + 2.0 * across).rgb) - lum3(texture(Col, guv - 2.0 * across).rgb);
    float gL = lum3(texture(Col, guv + 2.0 * along).rgb) - lum3(texture(Col, guv - 2.0 * along).rgb);
    float bump = mix(14.0, 30.0, rough);
    m += (across * gA + along * gL) * bump;
    vec3 c = vec3(0.0);
    float spread = 2.0 + rough * 48.0;  // px along the mirror axis
    for (int i = -2; i <= 2; i++) {
        vec2 o = along * (float(i) * 0.5 * spread) + across * (float(i & 1) - 0.5) * (1.0 + rough * 6.0);
        c += texture(Col, m + o).rgb;
    }
    c *= 0.2;
    vec3 lin = (pc.flags & 256) != 0 ? c : srgb_to_linear(c);
    return mix(lin, max(lin - vec3(0.35), 0.0) * 2.5, rough);  // rough: highlights only
}

// the texture's relief here: its brightness gradient (brightness read as height)
vec2 relief_grad(mediump sampler2D Col, vec2 guv) {
    vec2 ix = vec2(2.0 * pc.inv_size.x, 0.0), iy = vec2(0.0, 2.0 * pc.inv_size.y);
    return vec2(lum3(texture(Col, guv + ix).rgb) - lum3(texture(Col, guv - ix).rgb),
                lum3(texture(Col, guv + iy).rgb) - lum3(texture(Col, guv - iy).rgb));
}

vec3 refl_hit(mediump sampler2D Col, vec4 rh, vec2 hg) {
    float rough = rh.w;
    // the relief bends the mirrored ray
    vec2 m = rh.xy + hg * pc.inv_size * mix(5.0, 13.0, rough);
    vec3 c = texture(Col, m).rgb;
    if (rough > 0.05) {  // rough: blurred (smooth mirrors need one tap)
        float spread = rough * 24.0;  // px
        for (int i = 1; i < 4; i++) {
            float a = float(i) * 2.0944;
            c += texture(Col, m + vec2(cos(a), sin(a)) * spread * pc.inv_size).rgb;
        }
        c *= 0.25;
    }
    vec3 lin = (pc.flags & 256) != 0 ? c : srgb_to_linear(c);
    return mix(lin, max(lin - vec3(0.35), 0.0) * 2.5, rough);  // rough: highlights only
}

// 4096: lighting; it moves with the same vectors as the colours, so a generated frame's
// shading matches its own content. 16384: A's not available (use B's). 32768: B's not ready
// in time (use A's, the previous frame's) so the lighting never blinks.
// fine 3D shading: five taps over 1.5 of its texels -- smooths the ray-march pattern on shadow
// edges (a soft penumbra) while keeping their shape
float shade_at(mediump sampler2D Sh, vec2 uv) {
    vec2 t = 1.5 / vec2(textureSize(Sh, 0));
    return 0.4 * texture(Sh, uv).r + 0.15 * (texture(Sh, uv + vec2(t.x, t.y)).r + texture(Sh, uv + vec2(-t.x, t.y)).r +
                                             texture(Sh, uv + vec2(t.x, -t.y)).r + texture(Sh, uv - t).r);
}

void apply_ao() {
    vec2 p = gl_FragCoord.xy;
    bool useA = (pc.flags & 32768) != 0 || ((pc.flags & 16384) == 0 && g_wb < 0.5);
    // the nearer frame's lighting only: blending two frames' shadows would draw them twice
    vec2 q = useA ? p + g_fa : p + g_fb;
    vec4 l = useA ? lit_up(AoA, RfA, A, q) : lit_up(AoB, RfB, B, q);  // a: multiplier, rgb: added light

    vec3 add = l.rgb;
    if (g_rf.x > 0.003 && g_rf.z < 1.5) add += g_rf.x * (useA ? refl_col(A, q) : refl_col(B, q));
    // traced in 3D (game depth): the colour at the hit, bent by the floor's relief, blurred by its
    // roughness (rough: highlights only); the floor's own colour gives way to the reflection
    // nearest: hit positions must not be blended across reflection outlines
    vec4 rh = useA ? texelFetch(RhA, ivec2(q * pc.inv_size * vec2(textureSize(RhA, 0))), 0)
                   : texelFetch(RhB, ivec2(q * pc.inv_size * vec2(textureSize(RhB, 0))), 0);
    vec4 gi = useA ? texture(GiA, q * pc.inv_size) : texture(GiB, q * pc.inv_size);
    vec4 shd = useA ? texture(ShA, q * pc.inv_size) : texture(ShB, q * pc.inv_size);
    bool need = rh.z > 0.003 || max(gi.r, max(gi.g, gi.b)) > 1e-4 || shd.g > 0.01;
    vec2 hg = need ? (useA ? relief_grad(A, q * pc.inv_size) : relief_grad(B, q * pc.inv_size)) : vec2(0.0);
    if (rh.z > 0.003) {
        vec3 rc = useA ? refl_hit(A, rh, hg) : refl_hit(B, rh, hg);
        float keep = 1.0 - rh.z * (1.0 - rh.w);
        l.a *= keep;
        add += rh.z * rc;
        g_rf.x = max(g_rf.x, rh.z);
    }
    // bounced light: the surface's own colour lit by what nearby walls and floors send. The
    // texture's relief (its brightness as height) faces that light or turns away from it.
    {   // shadows at near full resolution; two bilinear taps a texel apart smooth the ray-march
        // pattern on their edges (a soft penumbra) at little cost
        vec2 t = 0.75 / vec2(textureSize(ShA, 0));
        vec2 u = q * pc.inv_size;
        float s2 = useA ? texture(ShA, u + vec2(t.x, -t.y)).r + texture(ShA, u - vec2(t.x, -t.y)).r
                        : texture(ShB, u + vec2(t.x, -t.y)).r + texture(ShB, u - vec2(t.x, -t.y)).r;
        l.a *= 0.25 * (s2 + 2.0 * shd.r);
    }
    if (max(gi.r, max(gi.g, gi.b)) > 1e-4 || shd.g > 0.01) {
        vec3 alb = (pc.flags & 256) != 0 ? clamp(outColor.rgb, 0.0, 1.0) : srgb_to_linear(clamp(outColor.rgb, 0.0, 1.0));
        // bounced colour, the relief lit from the side it comes from
        float an = gi.a * 3.14159;
        float relief = clamp(1.0 - 4.0 * dot(hg, vec2(cos(an), sin(an))), 0.3, 1.7);
        add += alb * gi.rgb * relief * l.a;
        // direct light: where the light lands it is brighter; the relief facing it more so
        vec2 ld = shd.ba * 2.0 - 1.0;
        float rel2 = clamp(1.0 - 5.0 * dot(hg, ld), 0.2, 1.8);
        add += alb * vec3(1.0, 0.96, 0.9) * 0.7 * shd.g * rel2;  // g carries the strength already
    }
    if ((pc.flags & 8192) != 0) {  // debug: the lighting alone on grey
        outColor.rgb = linear_to_srgb(vec3(0.18) * l.a + l.rgb + vec3(0.0, g_rf.x, 0.0));
        if ((pc.flags & 256) != 0) outColor.rgb = srgb_to_linear(outColor.rgb);
        return;
    }
    if ((pc.flags & 256) != 0) outColor.rgb = outColor.rgb * l.a + add;  // linear view
    else outColor.rgb = linear_to_srgb(srgb_to_linear(clamp(outColor.rgb, 0.0, 1.0)) * l.a + add);
}

void main() {
    synth();
    if ((pc.flags & 4096) != 0) apply_ao();
    if ((pc.flags & 128) != 0) outColor.rgb = to_hdr(outColor.rgb);
}
