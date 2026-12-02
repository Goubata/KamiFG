// KamiFG host integration test (Linux + lavapipe).
//
// Runs the real engine (fg_engine.cpp, unmodified) against a headless Vulkan swapchain:
// a fake game renders an analytic scene at jittery, hitching frame rates and presents
// through fg_swapchain_present(); every image the engine presents is read back and
// compared with the exact ground truth for its content time.
//
// Usage: fgtest [W H src_fps target_fps seconds quality engine speed]
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <random>
#include <vector>

#include "fg.h"

FgConfig g_cfg;
double g_shimmer = 0;
int g_shimmer_n = 0;
int g_kamifg_verbose = 0;
std::atomic<uint32_t> g_kfg_present_paths[5];  // defined by vk_hooks.cpp on the device

namespace {

int W = 960, H = 432;
double SRC_FPS = 24, TARGET = 72, SECONDS = 8, SPEED = 1.0;

int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// ------------------------------------------------------------------ scene
inline uint32_t hash2(int x, int y) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}
inline float vnoise(float x, float y) {  // smooth value noise in [0,1]
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float fx = x - xi, fy = y - yi;
    fx = fx * fx * (3 - 2 * fx);
    fy = fy * fy * (3 - 2 * fy);
    auto v = [](int a, int b) { return (hash2(a, b) & 0xffff) / 65535.0f; };
    float a = v(xi, yi) * (1 - fx) + v(xi + 1, yi) * fx;
    float b = v(xi, yi + 1) * (1 - fx) + v(xi + 1, yi + 1) * fx;
    return a * (1 - fy) + b * fy;
}
inline float tex(float x, float y, float s) {
    return 0.55f * vnoise(x / (18 * s), y / (18 * s)) + 0.3f * vnoise(x / (5 * s), y / (5 * s)) +
           0.15f * ((((int)floorf(x / (40 * s)) + (int)floorf(y / (40 * s))) & 1) ? 1.f : 0.f);
}

struct Px { float r, g, b; };

Px scene(double t, int x, int y) {
    double sp = SPEED;
    // layer 0: far background (slow parallax pan)
    float bx = (float)(x + 160 * sp * t), by = (float)(y + 25 * sin(t * 0.9));
    float v = tex(bx, by, 1.0f);
    Px p{0.25f + 0.6f * v, 0.3f + 0.5f * v, 0.45f + 0.4f * v};
    // layer 1: pillars (fast, occlude the background)
    float px = fmodf((float)(x + 480 * sp * t), 300.0f);
    if (px < 0) px += 300;
    if (px < 70) {
        float w = tex(px + floorf((x + 480 * sp * t) / 300.f) * 97.f, (float)y, 0.6f);
        p = {0.7f * w + 0.2f, 0.35f * w, 0.2f * w};
    }
    // layer 2: rotating textured disc on a Lissajous path
    double cx = W * 0.5 + W * 0.33 * sin(1.1 * sp * t), cy = H * 0.5 + H * 0.28 * sin(1.7 * sp * t);
    double dx = x - cx, dy = y - cy, r = sqrt(dx * dx + dy * dy);
    if (r < H * 0.2) {
        double a = 0.8 * sp * t, ca = cos(a), sa = sin(a);
        float u = (float)(dx * ca - dy * sa), w = (float)(dx * sa + dy * ca);
        float q = tex(u + 500, w + 500, 0.5f);
        p = {0.95f * q, 0.85f * q + 0.1f, 0.2f};
    }
    // HUD: static boxes + "text" strokes (never move)
    if ((y > 12 && y < 44 && x > 14 && x < 260) || (y > H - 40 && y < H - 14 && x > W - 300 && x < W - 16)) {
        bool stroke = ((x / 6) % 3 == 0) || ((y / 5) % 3 == 1);
        p = stroke ? Px{1, 1, 1} : Px{0.05f, 0.05f, 0.08f};
    }
    return p;
}

void render(double t, uint8_t *out) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            Px p = scene(t, x, y);
            uint8_t *o = out + ((size_t)y * W + x) * 4;
            o[0] = (uint8_t)std::clamp(p.r * 255.f + 0.5f, 0.f, 255.f);
            o[1] = (uint8_t)std::clamp(p.g * 255.f + 0.5f, 0.f, 255.f);
            o[2] = (uint8_t)std::clamp(p.b * 255.f + 0.5f, 0.f, 255.f);
            o[3] = 255;
        }
}

double psnr(const uint8_t *a, const uint8_t *b, int x0 = 0, int y0 = 0, int x1 = -1, int y1 = -1) {
    if (x1 < 0) { x1 = W; y1 = H; }
    double se = 0;
    size_t n = 0;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            for (int c = 0; c < 3; c++) {
                double d = (double)a[((size_t)y * W + x) * 4 + c] - b[((size_t)y * W + x) * 4 + c];
                se += d * d;
                n++;
            }
    double mse = se / std::max<size_t>(n, 1);
    return mse < 1e-9 ? 99.0 : 10 * log10(255.0 * 255.0 / mse);
}

// ------------------------------------------------------------------ vulkan plumbing
#define VK(x) do { VkResult r_ = (x); if (r_ < 0) { fprintf(stderr, "%s -> %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)

VkInstance inst;
DeviceData dd;
InstanceData idata;
VkSurfaceKHR surface;
VkSwapchainKHR sc;
std::vector<VkImage> scimg;
FgSwapchain *fs;
VkCommandPool pool;
VkBuffer rbBuf;
VkDeviceMemory rbMem;
void *rbMap;
PFN_vkQueuePresentKHR realPresent;

struct Shot {
    int kind;
    uint64_t a, b;
    float t;
    int64_t when;
    std::vector<uint8_t> px;
};
std::vector<Shot> shots;
std::map<uint64_t, double> content_time;  // seq -> scene time
std::mutex obs_mu;
Shot pending;

uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags f) {
    for (uint32_t i = 0; i < dd.mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (dd.mem.memoryTypes[i].propertyFlags & f) == f) return i;
    return 0;
}

void observer(int kind, uint64_t a, uint64_t b, float t, uint32_t, uint32_t) {
    pending.kind = kind;
    pending.a = a;
    pending.b = b;
    pending.t = t;
}

// Stands in for the driver's vkQueuePresentKHR: read the image back, then present.
VKAPI_ATTR VkResult VKAPI_CALL test_present(VkQueue q, const VkPresentInfoKHR *pi) {
    uint32_t idx = pi->pImageIndices[0];
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dd.device, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cb, &bi);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = scimg[idx];
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 0, 0, 1, &b);
    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.imageExtent = {(uint32_t)W, (uint32_t)H, 1};
    vkCmdCopyImageToBuffer(cb, scimg[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbBuf, 1, &cp);
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.dstAccessMask = 0;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, 0, 0, 0, 1, &b);
    vkEndCommandBuffer(cb);
    std::vector<VkPipelineStageFlags> st(pi->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = pi->waitSemaphoreCount;
    si.pWaitSemaphores = pi->pWaitSemaphores;
    si.pWaitDstStageMask = st.data();
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));  // caller (engine) holds the queue lock
    VK(vkQueueWaitIdle(q));
    vkFreeCommandBuffers(dd.device, pool, 1, &cb);
    Shot s = pending;
    s.when = now_ns();
    s.px.assign((uint8_t *)rbMap, (uint8_t *)rbMap + (size_t)W * H * 4);
    {
        std::lock_guard<std::mutex> lk(obs_mu);
        shots.push_back(std::move(s));
    }
    VkPresentInfoKHR p2 = *pi;
    p2.waitSemaphoreCount = 0;
    p2.pNext = nullptr;
    return realPresent(q, &p2);
}

void setup() {
    const char *iext[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = iext;
    VK(vkCreateInstance(&ici, nullptr, &inst));
    idata.instance = inst;
#define L(n) idata.fn.n = (PFN_vk##n)vkGetInstanceProcAddr(inst, "vk" #n);
    KFG_INSTANCE_FUNCS(L)
#undef L
    uint32_t n = 1;
    VkPhysicalDevice phys;
    vkEnumeratePhysicalDevices(inst, &n, &phys);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char *dext[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dext;
    VkDevice dev;
    VK(vkCreateDevice(phys, &dci, nullptr, &dev));
    dd.device = dev;
    dd.phys = phys;
    dd.inst = &idata;
#define L(n) dd.fn.n = (PFN_vk##n)vkGetDeviceProcAddr(dev, "vk" #n);
    KFG_DEVICE_FUNCS(L)
#undef L
    realPresent = dd.fn.QueuePresentKHR;
    dd.fn.QueuePresentKHR = test_present;
    dd.family = 0;
    vkGetDeviceQueue(dev, 0, 0, &dd.queue);
    dd.shared_queue = true;  // lavapipe has one queue: exercises the locking path
    dd.usable = true;
    dd.storage_r8 = true;
    vkGetPhysicalDeviceMemoryProperties(phys, &dd.mem);
    vkGetPhysicalDeviceProperties(phys, &dd.props);

    VkHeadlessSurfaceCreateInfoEXT hs{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    auto mk = (PFN_vkCreateHeadlessSurfaceEXT)vkGetInstanceProcAddr(inst, "vkCreateHeadlessSurfaceEXT");
    VK(mk(inst, &hs, nullptr, &surface));

    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface;
    ci.minImageCount = 3;
    ci.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
    ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    ci.imageExtent = {(uint32_t)W, (uint32_t)H};
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;
    fg_adjust_swapchain_info(&dd, &ci);  // what the hook does
    VK(dd.fn.CreateSwapchainKHR(dev, &ci, nullptr, &sc));
    n = 0;
    vkGetSwapchainImagesKHR(dev, sc, &n, nullptr);
    scimg.resize(n);
    vkGetSwapchainImagesKHR(dev, sc, &n, scimg.data());

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)W * H * 4;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VK(vkCreateBuffer(dev, &bci, nullptr, &rbBuf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, rbBuf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK(vkAllocateMemory(dev, &mai, nullptr, &rbMem));
    vkBindBufferMemory(dev, rbBuf, rbMem, 0);
    vkMapMemory(dev, rbMem, 0, VK_WHOLE_SIZE, 0, &rbMap);

    g_kfg_present_observer = observer;
    fs = fg_swapchain_create(&dd, sc, &ci, nullptr);
    if (!fs) {
        fprintf(stderr, "fg_swapchain_create failed\n");
        exit(1);
    }
    printf("swapchain %dx%d images=%u\n", W, H, n);
}

// ------------------------------------------------------------------ fake game
void game() {
    VkDevice dev = dd.device;
    std::vector<VkSemaphore> acq(scimg.size() + 2), done(scimg.size());
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto &x : acq) vkCreateSemaphore(dev, &sci, nullptr, &x);
    for (auto &x : done) vkCreateSemaphore(dev, &sci, nullptr, &x);
    VkCommandPool gpool;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(dev, &pci, nullptr, &gpool);
    std::vector<VkCommandBuffer> cbs(scimg.size());
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = gpool;
    ai.commandBufferCount = (uint32_t)cbs.size();
    vkAllocateCommandBuffers(dev, &ai, cbs.data());
    std::vector<VkFence> fences(scimg.size());
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (auto &f : fences) vkCreateFence(dev, &fci, nullptr, &f);
    // staging buffers per image
    std::vector<VkBuffer> stg(scimg.size());
    std::vector<VkDeviceMemory> stgm(scimg.size());
    std::vector<void *> stgp(scimg.size());
    for (size_t i = 0; i < scimg.size(); i++) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = (VkDeviceSize)W * H * 4;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(dev, &bci, nullptr, &stg[i]);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, stg[i], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(dev, &mai, nullptr, &stgm[i]);
        vkBindBufferMemory(dev, stg[i], stgm[i], 0);
        vkMapMemory(dev, stgm[i], 0, VK_WHOLE_SIZE, 0, &stgp[i]);
    }

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> jit(0.75, 1.25);
    const int64_t start = now_ns();
    double t = 0;
    uint64_t seq = 0;
    int ai_i = 0;
    while (t < SECONDS) {
        double dt = 1.0 / SRC_FPS * jit(rng);
        if (seq % 60 == 59) dt *= 2.2;  // hitch
        if (getenv("FG_NOJITTER")) dt = 1.0 / SRC_FPS;
        t += dt;
        int64_t due = start + (int64_t)(t * 1e9);
        while (now_ns() < due) usleep(200);
        // acquire (same slicing as the hook)
        uint32_t idx = 0;
        VkSemaphore as = acq[ai_i];
        ai_i = (ai_i + 1) % (int)acq.size();
        for (;;) {
            VkResult r;
            {
                std::lock_guard<std::mutex> lk(fg_swapchain_lock(fs));
                r = dd.fn.AcquireNextImageKHR(dev, sc, KFG_ACQUIRE_SLICE_NS, as, VK_NULL_HANDLE, &idx);
            }
            if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) break;
            if (r != VK_TIMEOUT && r != VK_NOT_READY) { fprintf(stderr, "acquire %d\n", r); exit(1); }
            sched_yield();
        }
        vkWaitForFences(dev, 1, &fences[idx], VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fences[idx]);
        render(t, (uint8_t *)stgp[idx]);
        VkCommandBuffer cb = cbs[idx];
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cb, &bi);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = scimg[idx];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 0, 0, 1, &b);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {(uint32_t)W, (uint32_t)H, 1};
        vkCmdCopyBufferToImage(cb, stg[idx], scimg[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = 0;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, 0, 0, 0, 1, &b);
        vkEndCommandBuffer(cb);
        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &as;
        si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &done[idx];
        {
            std::lock_guard<std::mutex> lk(dd.queue_mu);  // hk_QueueSubmit does this
            VK(vkQueueSubmit(dd.queue, 1, &si, fences[idx]));
        }
        seq++;
        {
            std::lock_guard<std::mutex> lk(obs_mu);
            content_time[seq] = t;
        }
        VkResult r = fg_swapchain_present(fs, dd.queue, 0, idx, 1, &done[idx]);
        if (r < 0) { fprintf(stderr, "present %d\n", r); exit(1); }
    }
    usleep(400000);  // let the pacer drain
    fg_swapchain_destroy(fs);
    fs = nullptr;
}

} // namespace

int main(int argc, char **argv) {
    fg_config_defaults(&g_cfg);
    g_cfg.targeted = 1;
    g_cfg.mode = FG_MODE_TARGET;
    g_cfg.min_source_fps = 0;
    g_cfg.stats = 0;
    g_cfg.engine = FG_ENGINE_GPU;
    if (argc > 2) { W = atoi(argv[1]); H = atoi(argv[2]); }
    if (argc > 3) SRC_FPS = atof(argv[3]);
    if (argc > 4) TARGET = atof(argv[4]);
    if (argc > 5) SECONDS = atof(argv[5]);
    if (argc > 6) g_cfg.quality = atoi(argv[6]);
    if (argc > 7) g_cfg.engine = atoi(argv[7]);
    if (argc > 8) SPEED = atof(argv[8]);
    g_cfg.target_fps = (int)TARGET;
    if (getenv("FG_NOCUT")) g_cfg.scene_cut = 0;
    setup();
    game();

    // ---------------- analysis
    std::vector<uint8_t> gt((size_t)W * H * 4), ra((size_t)W * H * 4), rb((size_t)W * H * 4), bl((size_t)W * H * 4);
    double sum_g = 0, sum_rep = 0, sum_bl = 0, sum_hud = 0, worst = 99;
    int ng = 0, nr = 0, order_err = 0, dup = 0;
    uint64_t last_real = 0;
    std::vector<double> iv;
    for (size_t i = 0; i < shots.size(); i++) {
        const Shot &s = shots[i];
        if (i) iv.push_back((s.when - shots[i - 1].when) / 1e6);
        if (s.kind == 0) {
            if (s.a <= last_real) (s.a == last_real ? dup : order_err)++;
            last_real = s.a;
            nr++;
            continue;
        }
        if (!content_time.count(s.a) || !content_time.count(s.b)) continue;
        double ta = content_time[s.a], tb = content_time[s.b];
        double tc = ta + s.t * (tb - ta);
        render(tc, gt.data());
        double p = psnr(s.px.data(), gt.data());
        render(ta, ra.data());
        render(tb, rb.data());
        for (size_t k = 0; k < bl.size(); k++) bl[k] = (uint8_t)((ra[k] * (1 - s.t) + rb[k] * s.t) + 0.5f);
        double rep = psnr((s.t < 0.5 ? ra : rb).data(), gt.data());
        double b2 = psnr(bl.data(), gt.data());
        double hud = psnr(s.px.data(), gt.data(), 14, 12, 260, 44);
        sum_g += p; sum_rep += rep; sum_bl += b2; sum_hud += hud;
        if (getenv("PSNRHIST")) printf("PF t=%.3f psnr=%.2f rep=%.2f a=%llu b=%llu\n", s.t, p, rep, (unsigned long long)s.a, (unsigned long long)s.b);
        if (getenv("DUMPWORST") && p < worst) {
            FILE *f = fopen("worst.ppm", "wb");
            fprintf(f, "P6 %d %d 255\n", W, H * 3);
            for (int y = 0; y < H * 3; y++)
                for (int x = 0; x < W; x++) {
                    const uint8_t *q = y < H ? &s.px[((size_t)y * W + x) * 4]
                                     : y < 2 * H ? &gt[((size_t)(y - H) * W + x) * 4]
                                                 : &(s.t < 0.5 ? ra : rb)[((size_t)(y - 2 * H) * W + x) * 4];
                    fwrite(q, 1, 3, f);
                }
            fclose(f);
            printf("WORST t=%.3f a=%llu b=%llu psnr=%.2f\n", s.t, (unsigned long long)s.a, (unsigned long long)s.b, p);
        }
        worst = std::min(worst, p);
        // shimmer: how much the error pattern changes between consecutive generated frames of
        // the same real pair (stable artifacts are far less visible than flickering ones)
        {
            static std::vector<int16_t> prev_err;
            static uint64_t prev_a = 0, prev_b = 0;
            std::vector<int16_t> err(s.px.size());
            for (size_t k = 0; k < err.size(); k++) err[k] = (int16_t)s.px[k] - (int16_t)gt[k];
            if (prev_a == s.a && prev_b == s.b && prev_err.size() == err.size()) {
                double d = 0;
                for (size_t k = 0; k < err.size(); k++)
                    if ((k & 3) != 3) d += abs(err[k] - prev_err[k]);
                g_shimmer += d / (err.size() * 0.75);
                g_shimmer_n++;
            }
            prev_err.swap(err);
            prev_a = s.a;
            prev_b = s.b;
        }
        ng++;
    }
    // smoothness: content time shown by each output frame should advance evenly
    std::vector<double> cts;
    for (const Shot &s : shots) {
        if (!content_time.count(s.a) || !content_time.count(s.b)) continue;
        double ta = content_time[s.a], tb = content_time[s.b];
        cts.push_back(s.kind == 0 ? ta : ta + s.t * (tb - ta));
    }
    auto judder = [](const std::vector<double> &c) {
        if (c.size() < 3) return 0.0;
        std::vector<double> d;
        for (size_t i = 1; i < c.size(); i++) d.push_back(c[i] - c[i - 1]);
        double m = 0, v = 0;
        for (double x : d) m += x;
        m /= d.size();
        for (double x : d) v += (x - m) * (x - m);
        return sqrt(v / d.size()) / m;  // coefficient of variation of content steps
    };
    if (getenv("FG_TIMELINE")) {
        int64_t w0 = shots.empty() ? 0 : shots[0].when;
        size_t k = 0;
        for (const Shot &s : shots) {
            if (!content_time.count(s.a) || !content_time.count(s.b)) continue;
            double ta = content_time[s.a], tb = content_time[s.b];
            printf("TL %3zu wall=%8.2f kind=%d a=%llu b=%llu t=%.3f content=%8.2f\n", k++, (s.when - w0) / 1e6, s.kind,
                   (unsigned long long)s.a, (unsigned long long)s.b, s.t, 1e3 * (s.kind == 0 ? ta : ta + s.t * (tb - ta)));
        }
    }
    std::vector<double> src_ct;
    for (auto &kv : content_time) src_ct.push_back(kv.second);
    int backwards = 0;
    for (size_t i = 1; i < cts.size(); i++) if (cts[i] < cts[i - 1] - 1e-6) backwards++;
    // display-vs-content error: wall time minus content time should be constant
    {
        std::vector<double> d;
        int64_t w0 = shots.empty() ? 0 : shots[0].when;
        size_t k = 0;
        for (const Shot &s : shots) {
            if (!content_time.count(s.a) || !content_time.count(s.b)) continue;
            if (k < cts.size()) d.push_back((s.when - w0) / 1e9 - cts[k]);
            k++;
        }
        double m = 0, v = 0;
        for (double x : d) m += x;
        m /= std::max<size_t>(d.size(), 1);
        for (double x : d) v += (x - m) * (x - m);
        // source baseline: each real frame shown at its arrival (present call) time
        std::vector<double> ds;
        for (auto &kv : content_time) ds.push_back(0);  // arrival == content time in this harness
        printf("RESULT pacing: display-content jitter std=%.2f ms (mean latency %.1f ms)\n",
               1e3 * sqrt(v / std::max<size_t>(d.size(), 1)), 1e3 * m);
    }
    printf("RESULT smoothness: content-step CV output=%.3f vs source=%.3f (lower is smoother), backwards=%d\n",
           judder(cts), judder(src_ct), backwards);
    std::sort(iv.begin(), iv.end());
    double med = iv.empty() ? 0 : iv[iv.size() / 2], p95 = iv.empty() ? 0 : iv[iv.size() * 95 / 100];
    double dur = shots.size() > 1 ? (shots.back().when - shots.front().when) / 1e9 : 1;
    printf("RESULT real=%d gen=%d out_fps=%.1f (target %.0f, src %.0f)  interval median=%.2fms p95=%.2fms\n", nr, ng,
           shots.size() / dur, TARGET, SRC_FPS, med, p95);
    printf("RESULT order_errors=%d duplicate_reals=%d\n", order_err, dup);
    if (ng)
        printf("RESULT PSNR generated=%.2f dB (worst %.2f)  | repeat=%.2f  blend=%.2f  | HUD=%.2f dB  | gain over blend=%+.2f dB\n",
               sum_g / ng, worst, sum_rep / ng, sum_bl / ng, sum_hud / ng, (sum_g - sum_bl) / ng);
        printf("RESULT shimmer=%.3f (mean |error change| between consecutive generated frames, lower = steadier, %d pairs)\n",
               g_shimmer_n ? g_shimmer / g_shimmer_n : 0.0, g_shimmer_n);
    return order_err ? 2 : 0;
}
