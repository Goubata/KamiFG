#include "a64hook.h"

#include <algorithm>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "log.h"

namespace {

constexpr uint32_t kBtiC = 0xd503245f;
constexpr uint32_t kBtiJ = 0xd503249f;
constexpr uint32_t kBtiJC = 0xd50324df;
constexpr uint32_t kPaciasp = 0xd503233f;
constexpr uint32_t kPacibsp = 0xd503237f;

std::mutex g_mu;

// ---------------------------------------------------------------- code memory
// W^X-safe code pages: a memfd mapped twice, read+execute where the code runs and
// read+write elsewhere for writing it (like ART's JIT cache). Some systems refuse or
// silently neuter anonymous RWX pages -- jumping there faults with SEGV_ACCERR. Plain RWX
// is only a fallback, and every page is checked to really be executable before use.
struct Region {
    uint8_t *x = nullptr;  // executable view
    uint8_t *w = nullptr;  // writable view (== x for the RWX fallback)
    size_t size = 0, used = 0;
};

bool page_is_exec(uintptr_t a) {
    FILE *f = fopen("/proc/self/maps", "re");
    if (!f) return false;
    char line[512];
    bool ok = false;
    while (fgets(line, sizeof(line), f)) {
        uintptr_t s = 0, e = 0;
        char perm[8] = {0};
        if (sscanf(line, "%lx-%lx %7s", &s, &e, perm) != 3) continue;
        if (a >= s && a < e) {
            ok = perm[2] == 'x';
            break;
        }
    }
    fclose(f);
    return ok;
}

// hint == 0: anywhere; otherwise exactly there (MAP_FIXED_NOREPLACE semantics)
bool map_code(uintptr_t hint, size_t sz, Region *r) {
    int fd = (int)syscall(__NR_memfd_create, "kfg-code", 1u /* MFD_CLOEXEC */);
    if (fd >= 0) {
        if (ftruncate(fd, (off_t)sz) == 0) {
            int fl = MAP_SHARED | (hint ? MAP_FIXED_NOREPLACE : 0);
            void *x = mmap((void *)hint, sz, PROT_READ | PROT_EXEC, fl, fd, 0);
            if (x != MAP_FAILED && (!hint || (uintptr_t)x == hint)) {
                void *w = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                if (w != MAP_FAILED && page_is_exec((uintptr_t)x)) {
                    close(fd);
                    *r = {(uint8_t *)x, (uint8_t *)w, sz, 0};
                    LOGI("hook: code region %p-%p (memfd)", x, (void *)((uintptr_t)x + sz));
                    return true;
                }
                if (w != MAP_FAILED) munmap(w, sz);
            }
            if (x != MAP_FAILED) munmap(x, sz);
        }
        close(fd);
    }
    int fl = MAP_PRIVATE | MAP_ANONYMOUS | (hint ? MAP_FIXED_NOREPLACE : 0);
    void *p = mmap((void *)hint, sz, PROT_READ | PROT_WRITE | PROT_EXEC, fl, -1, 0);
    if (p == MAP_FAILED || (hint && (uintptr_t)p != hint)) {
        if (p != MAP_FAILED) munmap(p, sz);
        return false;
    }
    if (!page_is_exec((uintptr_t)p)) {
        munmap(p, sz);
        return false;
    }
    *r = {(uint8_t *)p, (uint8_t *)p, sz, 0};
    LOGI("hook: code region %p-%p (rwx fallback)", p, (void *)((uintptr_t)p + sz));
    return true;
}

struct Code {
    uint8_t *x = nullptr, *w = nullptr;
};

Region g_far;  // trampolines (anywhere)
bool g_far_failed = false;

Code alloc_far(size_t n) {
    n = (n + 15) & ~size_t(15);
    if (!g_far.x || g_far.used + n > g_far.size) {
        if (g_far_failed || !map_code(0, 16384, &g_far)) {
            g_far_failed = true;
            return {};
        }
    }
    Code c{g_far.x + g_far.used, g_far.w + g_far.used};
    g_far.used += n;
    return c;
}

// One page per near island region; islands are 16 bytes.
Region g_near[32];
int g_near_count = 0;

bool in_b_range(uintptr_t from, uintptr_t to) {
    intptr_t d = (intptr_t)to - (intptr_t)from;
    return d >= -(intptr_t)(128u << 20) + 4096 && d < (intptr_t)(128u << 20) - 4096;
}

Code alloc_near(uintptr_t pc, size_t n) {
    for (int i = 0; i < g_near_count; i++) {
        Region &p = g_near[i];
        if (p.used + n <= p.size && in_b_range(pc, (uintptr_t)p.x) && in_b_range(pc, (uintptr_t)p.x + p.size)) {
            Code c{p.x + p.used, p.w + p.used};
            p.used += n;
            return c;
        }
    }
    if (g_near_count >= 32) return {};
    // Find a free gap in /proc/self/maps within range.
    FILE *f = fopen("/proc/self/maps", "re");
    if (!f) return {};
    uintptr_t prev_end = 0;
    uintptr_t cand = 0;
    char line[512];
    const uintptr_t lo = pc > (120u << 20) ? pc - (120u << 20) : 0x10000;
    const uintptr_t hi = pc + (120u << 20);
    while (fgets(line, sizeof(line), f)) {
        uintptr_t s = 0, e = 0;
        if (sscanf(line, "%lx-%lx", &s, &e) != 2) continue;
        if (prev_end && s > prev_end + 2 * 4096) {
            uintptr_t gap_lo = prev_end + 4096, gap_hi = s - 4096;  // keep guard distance
            uintptr_t a = gap_lo > lo ? gap_lo : lo;
            uintptr_t b = gap_hi < hi ? gap_hi : hi;
            if (a + 4096 <= b) {
                a = (a + 4095) & ~uintptr_t(4095);
                // prefer the gap nearest to pc
                if (!cand || (a > pc ? a - pc : pc - a) < (cand > pc ? cand - pc : pc - cand)) cand = a;
            }
        }
        prev_end = e;
    }
    fclose(f);
    if (!cand) return {};
    Region r;
    if (!map_code(cand, 4096, &r)) return {};
    r.used = n;
    g_near[g_near_count++] = r;
    return {r.x, r.w};
}

// ---------------------------------------------------------------- emit helpers
struct Emitter {
    uint32_t *p;
    void w(uint32_t v) { *p++ = v; }
    void q(uint64_t v) {
        memcpy(p, &v, 8);
        p += 2;
    }
    // ldr xN, #8 ; b #12 ; .quad v
    void load_imm(int reg, uint64_t v) {
        w(0x58000040u | (uint32_t)reg);  // ldr xreg, [pc, #8]
        w(0x14000003u);                  // b +12
        q(v);
    }
    // absolute jump that does not need a BTI landing pad (ret x17)
    void jump_abs(uint64_t to) {
        w(0x58000051u);  // ldr x17, #8
        w(0xd65f0220u);  // ret x17
        q(to);
    }
    // absolute jump through x16 (br x16) for entering our own replacement code
    void jump_abs_br(uint64_t to) {
        w(0x58000050u);  // ldr x16, #8
        w(0xd61f0200u);  // br x16
        q(to);
    }
};

int64_t sext(uint64_t v, int bits) {
    uint64_t m = 1ull << (bits - 1);
    return (int64_t)((v ^ m) - m);
}

// Relocates one instruction located at `pc` into e. Returns false if unsupported.
bool relocate(Emitter &e, uint32_t ins, uintptr_t pc) {
    // B / BL
    if ((ins & 0x7c000000u) == 0x14000000u) {
        uint64_t to = pc + (sext(ins & 0x03ffffffu, 26) << 2);
        if (ins & 0x80000000u) {  // BL
            e.load_imm(30, pc + 4);
            e.jump_abs(to);
        } else {
            e.jump_abs(to);
        }
        return true;
    }
    // B.cond
    if ((ins & 0xff000010u) == 0x54000000u) {
        uint64_t to = pc + (sext((ins >> 5) & 0x7ffffu, 19) << 2);
        e.w((ins & 0xff00001fu) | (2u << 5));  // b.cond +8
        e.w(0x14000005u);                     // b +20 (skip taken block)
        e.jump_abs(to);
        return true;  // falls through to the generic "jump back" appended by caller
    }
    // CBZ/CBNZ
    if ((ins & 0x7e000000u) == 0x34000000u) {
        uint64_t to = pc + (sext((ins >> 5) & 0x7ffffu, 19) << 2);
        e.w((ins & 0xff00001fu) | (2u << 5));
        e.w(0x14000005u);
        e.jump_abs(to);
        return true;
    }
    // TBZ/TBNZ
    if ((ins & 0x7e000000u) == 0x36000000u) {
        uint64_t to = pc + (sext((ins >> 5) & 0x3fffu, 14) << 2);
        e.w((ins & 0xfff8001fu) | (2u << 5));
        e.w(0x14000005u);
        e.jump_abs(to);
        return true;
    }
    // ADR / ADRP
    if ((ins & 0x1f000000u) == 0x10000000u) {
        int rd = ins & 0x1f;
        uint64_t imm = ((ins >> 29) & 3u) | (((ins >> 5) & 0x7ffffu) << 2);
        uint64_t v;
        if (ins & 0x80000000u) v = (pc & ~uint64_t(4095)) + (sext(imm, 21) << 12);
        else v = pc + sext(imm, 21);
        e.load_imm(rd, v);
        return true;
    }
    // LDR (literal) GPR / LDRSW / PRFM / SIMD
    if ((ins & 0x3b000000u) == 0x18000000u) {
        int rt = ins & 0x1f;
        uint64_t addr = pc + (sext((ins >> 5) & 0x7ffffu, 19) << 2);
        uint32_t opc = ins >> 30;
        bool simd = (ins >> 26) & 1;
        e.load_imm(17, addr);
        if (!simd) {
            if (opc == 0) e.w(0xb9400000u | (17u << 5) | (uint32_t)rt);       // ldr wt, [x17]
            else if (opc == 1) e.w(0xf9400000u | (17u << 5) | (uint32_t)rt);  // ldr xt, [x17]
            else if (opc == 2) e.w(0xb9800000u | (17u << 5) | (uint32_t)rt);  // ldrsw xt, [x17]
            else e.w(0xf9800000u | (17u << 5) | (uint32_t)rt);                // prfm
        } else {
            if (opc == 0) e.w(0xbd400000u | (17u << 5) | (uint32_t)rt);       // ldr st
            else if (opc == 1) e.w(0xfd400000u | (17u << 5) | (uint32_t)rt);  // ldr dt
            else if (opc == 2) e.w(0x3dc00000u | (17u << 5) | (uint32_t)rt);  // ldr qt
            else return false;
        }
        return true;
    }
    // Anything else that reads PC is not expected in a prologue; copy verbatim.
    // Reject returns/indirect branches (function too short to patch safely).
    if ((ins & 0xfffffc1fu) == 0xd65f0000u || (ins & 0xfffffc1fu) == 0xd61f0000u ||
        (ins & 0xfffffc1fu) == 0xd63f0000u)
        return false;
    e.w(ins);
    return true;
}

// Replaces one code page by an identical, patched copy without ever making any page
// writable+executable: the page is copied into a memfd, patched there, and the memfd is
// mapped read+execute over the original address in one MAP_FIXED step (threads running
// in the page see identical bytes except the patched ones). No execmod, no RWX.
bool replace_page(uintptr_t page, uintptr_t addr, const void *src, size_t n) {
    int fd = (int)syscall(__NR_memfd_create, "kfg-text", 1u /* MFD_CLOEXEC */);
    if (fd < 0) return false;
    bool ok = false;
    if (ftruncate(fd, 4096) == 0) {
        void *w = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (w != MAP_FAILED) {
            memcpy(w, (const void *)page, 4096);
            memcpy((uint8_t *)w + (addr - page), src, n);
            munmap(w, 4096);
            void *x = mmap((void *)page, 4096, PROT_READ | PROT_EXEC, MAP_SHARED | MAP_FIXED, fd, 0);
            ok = x == (void *)page;
        }
    }
    close(fd);
    return ok;
}

// Writes over existing code. Order: /proc/self/mem (keeps the original mapping, needs a
// context that may open it), then the page replacement above. There is deliberately no
// mprotect route: re-adding PROT_EXEC to a modified file page needs SELinux execmod, and
// where it is refused (seen on Samsung, Android 17) the page stays writable and is not
// executed -- the next call into libvulkan faults with SEGV_ACCERR.
bool write_code(void *addr, const void *src, size_t n) {
    int fd = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t w = pwrite64(fd, src, n, (off64_t)(uintptr_t)addr);
        close(fd);
        if (w == (ssize_t)n && !memcmp(addr, src, n)) {
            __builtin___clear_cache((char *)addr, (char *)addr + n);
            return true;
        }
    }
    const uint8_t *b = (const uint8_t *)src;
    uintptr_t a = (uintptr_t)addr;
    while (n) {  // per page (a far patch may straddle two)
        uintptr_t page = a & ~uintptr_t(4095);
        size_t chunk = std::min<size_t>(n, page + 4096 - a);
        if (!replace_page(page, a, b, chunk)) {
            LOGE("hook: code page %p could not be replaced (errno %d)", (void *)page, errno);
            return false;
        }
        __builtin___clear_cache((char *)a, (char *)a + chunk);
        a += chunk;
        b += chunk;
        n -= chunk;
    }
    return memcmp(addr, src, (size_t)(a - (uintptr_t)addr)) == 0;
}




} // namespace

void *a64_resolve_tailcalls(void *fn) {
    uintptr_t pc = (uintptr_t)fn;
    for (int depth = 0; depth < 4 && pc; depth++) {
        uint32_t i0 = *(const uint32_t *)pc;
        uintptr_t at = pc;
        if (i0 == kBtiC || i0 == kBtiJC || i0 == kBtiJ) {
            at = pc + 4;
            i0 = *(const uint32_t *)at;
        }
        if ((i0 & 0xfc000000u) == 0x14000000u) {  // unconditional B
            pc = at + (sext(i0 & 0x03ffffffu, 26) << 2);
            continue;
        }
        break;
    }
    return (void *)pc;
}

bool a64_hook(void *target_in, void *replacement, void **orig) {
    std::lock_guard<std::mutex> lk(g_mu);
    uintptr_t target = (uintptr_t)a64_resolve_tailcalls(target_in);
    if (!target) return false;
    uint32_t *code = (uint32_t *)target;

    // Keep a leading BTI in place: hook the next instruction. A leading PACIASP/PACIBSP is
    // also an implicit landing pad, but it signs LR, so it cannot stay in front of the
    // replacement: swap it for BTI c and run it at the start of the trampoline instead.
    // Patching over it with a plain B makes indirect calls fault with SIGILL on BTI pages.
    uintptr_t patch = target;
    uint32_t pac = 0;
    if (code[0] == kBtiC || code[0] == kBtiJC || code[0] == kBtiJ) patch = target + 4;
    else if (code[0] == kPaciasp || code[0] == kPacibsp) {
        pac = code[0];
        patch = target + 4;
    }

    // Trampoline: [relocated instruction(s)] + jump back. Code is written through the
    // writable view and runs from the executable one (position independent).
    Code tc = alloc_far(128);
    if (!tc.x) {
        LOGE("hook %p: no executable memory for a trampoline", (void *)patch);
        return false;
    }
    uint32_t *tramp = (uint32_t *)tc.x;
    Emitter e{(uint32_t *)tc.w};
    if (patch != target) {
        // The original landing pad is executed by our callers? No: callers of the
        // trampoline come from our code via BLR, so a BTI c is what we need first.
        e.w(kBtiC);
        if (pac) e.w(pac);
    }
    auto flush_tramp = [&] {
        size_t len = (size_t)((uint8_t *)e.p - tc.w);
        __builtin___clear_cache((char *)tc.x, (char *)tc.x + len);
    };

    Code isl = alloc_near(patch, 16);
    if (isl.x) {
        uint32_t ins = *(const uint32_t *)patch;
        if (!relocate(e, ins, patch)) {
            LOGW("hook %p: unsupported first instruction %08x", (void *)patch, ins);
            return false;
        }
        e.jump_abs(patch + 4);
        flush_tramp();

        Emitter ie{(uint32_t *)isl.w};
        ie.jump_abs_br((uint64_t)replacement);
        __builtin___clear_cache((char *)isl.x, (char *)isl.x + 16);

        int64_t off = (int64_t)((uintptr_t)isl.x - patch);
        uint32_t b[2] = {kBtiC, 0x14000000u | (uint32_t)((off >> 2) & 0x03ffffffu)};
        *orig = (void *)tramp;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (!(pac ? write_code((void *)target, b, 8) : write_code((void *)patch, &b[1], 4))) {
            LOGE("hook %p: cannot write code (errno %d)", (void *)patch, errno);
            return false;
        }
        if (!page_is_exec(patch)) LOGE("hook %p: patched page is not executable", (void *)patch);
        LOGI("hook: %p [%08x %08x] -> island %p tramp %p", (void *)patch, ins, ((const uint32_t *)patch)[1],
             (void *)isl.x, (void *)tramp);
        return true;
    }

    // Far patch: 16 bytes, requires 4 straight-line instructions.
    for (int i = 0; i < 4; i++) {
        uint32_t ins = ((const uint32_t *)patch)[i];
        bool is_branch = (ins & 0x7c000000u) == 0x14000000u || (ins & 0xff000010u) == 0x54000000u ||
                         (ins & 0x7e000000u) == 0x34000000u || (ins & 0x7e000000u) == 0x36000000u ||
                         (ins & 0xfffffc1fu) == 0xd65f0000u || (ins & 0xfffffc1fu) == 0xd61f0000u;
        if (is_branch && i < 3) {
            LOGW("hook %p: too short for a far patch", (void *)patch);
            return false;
        }
        if (!relocate(e, ins, patch + 4 * i)) return false;
    }
    e.jump_abs(patch + 16);
    flush_tramp();
    uint32_t far[5] = {kBtiC};
    Emitter fe{far + 1};
    fe.jump_abs_br((uint64_t)replacement);
    *orig = tramp;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (!(pac ? write_code((void *)target, far, 20) : write_code((void *)patch, far + 1, 16))) return false;
    if (!page_is_exec(patch)) LOGE("hook %p: patched page is not executable", (void *)patch);
    return true;
}
