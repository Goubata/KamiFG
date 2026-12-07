// KamiFG frame generation engine (per swapchain).
//
// Pipeline for every real frame n presented by the game:
//   app thread : copy swapchain image -> history slot, build luma pyramid   (app queue)
//   pacer      : symmetric hierarchical motion estimation for pair (n-1, n) (private queue)
//                + packs the NPU tensor; NPU worker runs the learned flow concurrently
//   pacer      : on a fixed output clock (target fps), maps each display tick to a time
//                tau on the source timeline delayed by ~one source interval, presents
//                the real frame when tau passes it, otherwise synthesises the frame at
//                alpha = (tau - t_a) / (t_b - t_a). Works for ANY and variable source fps.
#include <array>
#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <sys/system_properties.h>
// exported by bionic, declared only in the private header
extern "C" uint32_t __system_property_serial(const prop_info *pi);
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>

#include "fg.h"
#include "log.h"
#include "npu.h"
#include "shaders_spv.h"

void (*g_kfg_present_observer)(int, uint64_t, uint64_t, float, uint32_t, uint32_t) = nullptr;
void (*g_kfg_timing_observer)(uint32_t, uint64_t, uint64_t) = nullptr;
namespace {
pthread_key_t g_tls_key[KFG_TLS_COUNT];
pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
void tls_init() {
    for (auto &k : g_tls_key) pthread_key_create(&k, nullptr);
}
} // namespace
int64_t kfg_tls_get(int slot) {
    pthread_once(&g_tls_once, tls_init);
    return (int64_t)(intptr_t)pthread_getspecific(g_tls_key[slot]);
}
void kfg_tls_set(int slot, int64_t v) {
    pthread_once(&g_tls_once, tls_init);
    pthread_setspecific(g_tls_key[slot], (void *)(intptr_t)v);
}

namespace {

constexpr int S = 4;          // history slots
constexpr int MAXL = 7;       // pyramid levels
constexpr int K = 8;          // in-flight private-queue submissions
constexpr int ACQ = 4;        // acquire semaphores

int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

void sleep_until(int64_t t) {
    timespec ts{(time_t)(t / 1000000000LL), (long)(t % 1000000000LL)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
}

bool is_srgb(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return true;
    default:
        return false;
    }
}

struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
};

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map = nullptr;
    VkDeviceSize size = 0;
    bool coherent = true;
};

struct Pipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

// push constant blocks (std430-compatible layouts)
struct PcLuma { int32_t dw, dh; float isx, isy; int32_t srgb; int32_t pad[3]; };
struct PcDown { int32_t dw, dh; float isx, isy; };
struct PcMe {
    int32_t lw, lh, gw, gh, cw, ch;
    float lscale;
    int32_t mode, radius, refine;
    float lambda;
    int32_t flags, stats_base;
    float pad;
};
struct PcSmooth { int32_t gw, gh; };
struct PcPack { int32_t tw, th, transpose, srgb; float isx, isy, fx, fy; };
struct PcDec {
    int32_t tw, th, channels, transpose;
    float qscale, qoffset, fx, fy;
    int32_t ch[4];
    float sgn[4];
    int32_t kind, mask_ch;
    float mask_pol, bias;
};
extern std::atomic<bool> g_kfg_recording;
struct PcWarp {
    float isx, isy, t;
    int32_t flags;
    int32_t gw, gh, stats_base;
    float occl;
    // HDR output
    float hdr_white, hdr_peak, hdr_boost, hdr_gamma, hdr_contrast, hdr_sat, hdr_lw;
    int32_t hdr_tf;
};

struct PcDpack {
    int32_t tw, th, transpose, srgb;
    float isx, isy;
};
struct PcGd {
    int32_t dw, dh, transpose, conventional, mode, hw, hh;
};
struct PcAo {
    int32_t aw, ah, transpose, dw, dh, tw, th, mode;
    float radius, strength, bloom, rays, refl, sunx, suny, suns;
    float moving;
    int32_t prevok;
    float wet;
    int32_t debug;
    int32_t game;       // the depth is the game's own: med/mad restore inverse depth (3D shadows)
    float med, mad;
    float sund;
    float lx, ly, lz, lconf;  // light direction estimated from the game's shading
    int32_t hw, hh;           // fine game depth image
    int32_t frame;            // rotates the sampling pattern (averaged over frames)
    float bounce;             // indirect light strength
};

struct Frame {
    uint64_t seq = 0;
    int64_t t_app = 0;   // CPU time of the present call
    int64_t t_s = 0;     // smoothed source timestamp
    int64_t dts = 0;     // t_s - previous frame's t_s (0 after a timeline restart)
    uint32_t idx = 0;    // swapchain image index
    int slot = -1;       // history slot (-1 = not captured)
    bool presented = false;  // its application image has been presented (released)
    bool shown = false;      // its exact content has been displayed
    bool flow = false;   // flow for (prev, this) submitted
    uint64_t flow_sub = 0;  // private submission that computed it
    std::vector<VkSemaphore> waits;  // only for uncaptured frames
};

} // namespace

struct FgSwapchain {
    DeviceData *dd = nullptr;
    DeviceFns *f = nullptr;
    VkDevice dev = VK_NULL_HANDLE;
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkExtent2D ext{};
    ANativeWindow *win = nullptr;
    bool srgb = false;
    uint32_t hdr_live_serial = 0;  // last seen serial of debug.kamifg.hdr (0 = not read yet)
    bool hdr_live_seen = false;
    uint32_t light_live_serial = 0;
    bool light_live_seen = false;
    int hdr_on = -1;            // dataspace currently set by us (-1 = untouched)
    int32_t ds_orig = -1;       // the window's dataspace before HDR
    bool ok = false;
    FgConfig cfg;

    std::vector<VkImage> scimg;
    int64_t acq_t[16] = {};     // per image: start of the app acquire that returned it
    std::vector<VkImageView> scview;
    std::vector<VkFramebuffer> fb;
    std::vector<VkSemaphore> presentSem;  // per image: capture -> real present
    std::vector<VkSemaphore> renderSem;   // per image: synthesis -> present

    Img hist[S];
    Img pyr[S][MAXL];
    int nlev = 0, jf = 0;
    uint32_t lw[MAXL]{}, lh[MAXL]{}, gw[MAXL]{}, gh[MAXL]{};
    Img flowTmp[MAXL], flowLvl[MAXL];
    Img flowFinal[S];
    bool finalValid[S]{};
    Buf stats;
    Img dummyFlow, dummyMask;

    // NPU
    bool npu_on = false;
    NpuFlow *npu = nullptr;
    int tw = 0, th = 0, tc = 0;   // input tensor
    int tow = 0, toh = 0;         // output tensor
    bool transpose = false;
    Buf pack[2], nout[2], prior[2];
    Img npuFlow[2], npuMask[2], npuFb;
    uint64_t npu_fb_seq = 0;  // pair whose NPU flow is in npuFb
    std::atomic<uint64_t> npu_done_seq[2]{{0}, {0}};
    uint64_t npu_decoded_seq[2]{0, 0};

    VkSampler samp = VK_NULL_HANDLE;
    Pipe pLuma, pDown, pMe, pSmooth, pPack, pDec, pWarp;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkShaderModule modules[8]{};
    // ---- neural lighting (experimental): NPU depth per real frame -> AO per history slot
    bool light = false;            // resources ready
    bool light_failed = false;
    int ltw = 0, lth = 0, ldw = 0, ldh = 0;  // depth tensor in / out
    uint32_t aow = 0, aoh = 0;     // AO image (game orientation)
    Buf dpk[S], dout[S];
    Img aoImg[S];
    Img rfImg[S];  // reflections: weight, mirror line, axis (full-res colour fetched in the warp)
    Buf sunGrid;   // HUD likelihood at the CPU sun-search grid
    Img hudImg;
    Img depImg;
    Img giImg[S];              // bounced light: rgb irradiance, a = screen direction it comes from
    Img rfHi[S];               // reflections traced in 3D: hit uv, weight, roughness (same size as shImg)
    Img shImg[S];              // fine 3D shading (game depth), swapchain orientation, half its size
    Img gdHi[S];               // the game's depth at half its resolution (3D shadows, AO)
    uint32_t ghw = 0, ghh = 0;  // depth tensor as a texture (hardware bilinear for the lighting pass)  // persistent HUD/UI likelihood (lighting only on the 3D scene)
    Pipe pDpack, pAo, pGd;
    VkShaderModule lmod[3]{};
    VkSampler sampN = VK_NULL_HANDLE;  // nearest, for depth formats
    VkDescriptorSet sGd[S]{};
    uint64_t gd_seq = 0;               // game depth copy last used
    int gd_conv = -1;                  // game depth convention: -1 unknown, 0 reversed-Z, 1 conventional
    float gd_norm[S][3]{};             // per slot: median, MAD, 1 = the game's depth
    std::atomic<int> light_src{0};     // 0 NPU estimate, 1 the game's own depth
    VkDescriptorSet sDpack[S]{}, sAo[S]{};
    uint64_t dpack_sub[S]{}, ao_sub[S]{};
    std::atomic<uint64_t> depth_done[S]{};  // seq whose depth is in dout[slot]
    uint64_t ao_seq[S]{};          // seq whose AO pass has been submitted
    std::mutex light_mu;
    std::condition_variable light_cv;
    struct LightJob { int slot; uint64_t seq, sub; int64_t t; bool game; };
    std::deque<LightJob> light_jobs;
    std::thread light_thread;
    std::atomic<float> light_ms{0};
    float sun[S][4]{};             // per slot: bright distant light source (tensor uv, strength)
    float sun_ema[4]{0.5f, 0.2f, 0.0f, -1.0f};
    float ldir[S][4]{};                       // light direction from shading (view space) + confidence
    float ldir_ema[4]{-0.5f, 0.8f, 0.3f, 0.0f};
    float wet = 0.0f, rain = 0.0f;  // rain detection (streak share) -> ground wetness 0..1
    int ao_flags = 0;              // AO bits for the next render_generated
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet sLuma[S]{}, sDown[S][MAXL]{}, sMe[S][MAXL]{}, sSmooth[S][MAXL]{}, sPack[S][2]{}, sDec[2]{},
        sWarp[S][2]{};

    VkCommandPool capPool = VK_NULL_HANDLE, ourPool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> capCmd;  // [image][slot]
    VkFence capFence[S]{};
    bool capPending[S]{};
    VkSemaphore capSem[S]{};

    VkCommandBuffer subCmd[K]{};
    VkQueryPool qpool = VK_NULL_HANDLE;  // 2 timestamps per ring entry
    int subKind[K]{};                    // 0 other, 1 flow, 2 generated frame
    double ts_period_ns = 1.0;
    VkFence subFence[K]{};
    uint64_t subNo[K]{};
    uint64_t submitted = 0;
    std::mutex sub_mu;
    std::atomic<uint64_t> slotUse[S]{};  // last private submission number reading the slot
    std::atomic<uint64_t> decodeSub[2]{};  // last submission that decoded nout[p]
    VkSemaphore acqSem[ACQ]{};
    int acqNext = 0;

    // pacing
    std::mutex sc_mu;  // swapchain ownership for present/acquire by us vs. app present
    std::mutex in_mu;
    std::condition_variable in_cv;
    std::deque<Frame> incoming;
    std::deque<Frame> frames;
    std::thread pacer, npu_thread;
    std::atomic<bool> stop{false};
    std::atomic<bool> capture_on{false};
    std::atomic<VkResult> result{VK_SUCCESS};
    std::atomic<uint64_t> seq{0};
    std::atomic<uint64_t> oldest_needed{0};  // oldest frame the pacer may still read
    uint64_t prev_captured_seq = 0;
    int64_t D = 0;          // source interval estimate (ns)
    int64_t last_t_s = 0, last_t_app = 0;
    int64_t lag = 0;  // elastic timeline: how far content time runs behind the nominal clock
    int64_t refresh = 0;    // display refresh period (ns)
    int64_t refresh_t = 0;  // last refresh re-read
    int thermal = 0;        // AThermal status
    double last_zero = 0, last_motion = 0;
    uint64_t accel_seq = 0;  // pair (by b.seq) the speed-continuity curve was computed for
    float accel_c = 0.0f;
    int64_t want_since = 0;   // when the wanted mode started to differ (hysteresis)
    uint64_t static_seq = 0;  // last pair judged by pair_static
    int static_run = 0;       // consecutive static pairs
    int64_t extra_margin = 0;
    int stable_ticks = 0;
    bool fg_mode = false;
    int64_t phase_bias = 0;
    uint32_t present_id = 1;

    // NPU job mailbox
    std::mutex npu_mu;
    std::condition_variable npu_cv;
    bool npu_job = false;
    uint64_t npu_job_seq = 0, npu_job_sub = 0;
    int npu_job_par = 0;
    bool npu_busy = false;

    FgStats st;
    int64_t stats_t = 0;
    uint32_t stats_real = 0, stats_gen = 0;
    std::string stats_path;

    // ADPF
    void *hint = nullptr;
};

namespace {

// ------------------------------------------------------------------ resources
uint32_t find_mem(DeviceData *dd, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags *got = nullptr) {
    for (uint32_t i = 0; i < dd->mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (dd->mem.memoryTypes[i].propertyFlags & want) == want) {
            if (got) *got = dd->mem.memoryTypes[i].propertyFlags;
            return i;
        }
    return UINT32_MAX;
}

bool make_img(FgSwapchain *s, Img &im, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    auto &f = *s->f;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (f.CreateImage(s->dev, &ci, nullptr, &im.img) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    f.GetImageMemoryRequirements(s->dev, im.img, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem(s->dd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = find_mem(s->dd, mr.memoryTypeBits, 0);
    if (f.AllocateMemory(s->dev, &ai, nullptr, &im.mem) != VK_SUCCESS) return false;
    f.BindImageMemory(s->dev, im.img, im.mem, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (f.CreateImageView(s->dev, &vi, nullptr, &im.view) != VK_SUCCESS) return false;
    im.w = w;
    im.h = h;
    return true;
}

void free_img(FgSwapchain *s, Img &im) {
    auto &f = *s->f;
    if (im.view) f.DestroyImageView(s->dev, im.view, nullptr);
    if (im.img) f.DestroyImage(s->dev, im.img, nullptr);
    if (im.mem) f.FreeMemory(s->dev, im.mem, nullptr);
    im = Img{};
}

bool make_buf(FgSwapchain *s, Buf &b, VkDeviceSize size, VkBufferUsageFlags usage, bool host, bool cached) {
    auto &f = *s->f;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (f.CreateBuffer(s->dev, &ci, nullptr, &b.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    f.GetBufferMemoryRequirements(s->dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    VkMemoryPropertyFlags got = 0;
    if (host) {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     (cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        ai.memoryTypeIndex = find_mem(s->dd, mr.memoryTypeBits, want, &got);
        if (ai.memoryTypeIndex == UINT32_MAX)
            ai.memoryTypeIndex = find_mem(s->dd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, &got);
    } else {
        ai.memoryTypeIndex = find_mem(s->dd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &got);
    }
    if (ai.memoryTypeIndex == UINT32_MAX) return false;
    if (f.AllocateMemory(s->dev, &ai, nullptr, &b.mem) != VK_SUCCESS) return false;
    f.BindBufferMemory(s->dev, b.buf, b.mem, 0);
    b.size = size;
    b.coherent = (got & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (host && f.MapMemory(s->dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map) != VK_SUCCESS) return false;
    return true;
}

void free_buf(FgSwapchain *s, Buf &b) {
    auto &f = *s->f;
    if (b.map) f.UnmapMemory(s->dev, b.mem);
    if (b.buf) f.DestroyBuffer(s->dev, b.buf, nullptr);
    if (b.mem) f.FreeMemory(s->dev, b.mem, nullptr);
    b = Buf{};
}

VkShaderModule make_module(FgSwapchain *s, const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    s->f->CreateShaderModule(s->dev, &ci, nullptr, &m);
    return m;
}

// types: 'c' combined image sampler, 's' storage image, 'b' storage buffer
bool make_layout(FgSwapchain *s, Pipe &p, const char *types, VkShaderStageFlags stage, uint32_t pc_size) {
    VkDescriptorSetLayoutBinding b[20]{};
    uint32_t n = (uint32_t)strlen(types);
    for (uint32_t i = 0; i < n; i++) {
        b[i].binding = i;
        b[i].descriptorType = types[i] == 'c'   ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                              : types[i] == 's' ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = stage;
    }
    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = n;
    dci.pBindings = b;
    if (s->f->CreateDescriptorSetLayout(s->dev, &dci, nullptr, &p.dsl) != VK_SUCCESS) return false;
    VkPushConstantRange pr{stage, 0, pc_size};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &p.dsl;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &pr;
    return s->f->CreatePipelineLayout(s->dev, &lci, nullptr, &p.layout) == VK_SUCCESS;
}

bool make_compute(FgSwapchain *s, Pipe &p, VkShaderModule m, const char *types, uint32_t pc_size) {
    if (!m || !make_layout(s, p, types, VK_SHADER_STAGE_COMPUTE_BIT, pc_size)) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = p.layout;
    return s->f->CreateComputePipelines(s->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe) == VK_SUCCESS;
}

bool make_warp(FgSwapchain *s, VkShaderModule vs, VkShaderModule fs) {
    auto &f = *s->f;
    VkAttachmentDescription att{};
    att.format = s->fmt;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dep.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rci.attachmentCount = 1;
    rci.pAttachments = &att;
    rci.subpassCount = 1;
    rci.pSubpasses = &sub;
    rci.dependencyCount = 1;
    rci.pDependencies = &dep;
    if (f.CreateRenderPass(s->dev, &rci, nullptr, &s->rp) != VK_SUCCESS) return false;
    if (!make_layout(s, s->pWarp, "cccccbccccccccccc", VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(PcWarp))) return false;

    VkPipelineShaderStageCreateInfo st[2]{};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gci.stageCount = 2;
    gci.pStages = st;
    gci.pVertexInputState = &vin;
    gci.pInputAssemblyState = &ia;
    gci.pViewportState = &vp;
    gci.pRasterizationState = &rs;
    gci.pMultisampleState = &ms;
    gci.pColorBlendState = &cb;
    gci.pDynamicState = &ds;
    gci.layout = s->pWarp.layout;
    gci.renderPass = s->rp;
    return f.CreateGraphicsPipelines(s->dev, VK_NULL_HANDLE, 1, &gci, nullptr, &s->pWarp.pipe) == VK_SUCCESS;
}

VkDescriptorSet alloc_set(FgSwapchain *s, Pipe &p) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = s->dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (s->f->AllocateDescriptorSets(s->dev, &ai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    return set;
}

struct Wr {
    enum Kind { C, SI, SB } k;
    VkImageView v;
    VkBuffer b;
};
Wr C(const Img &i) { return {Wr::C, i.view, VK_NULL_HANDLE}; }
Wr SI(const Img &i) { return {Wr::SI, i.view, VK_NULL_HANDLE}; }
Wr SB(const Buf &b) { return {Wr::SB, VK_NULL_HANDLE, b.buf}; }

void write_set(FgSwapchain *s, VkDescriptorSet set, std::initializer_list<Wr> ws) {
    VkWriteDescriptorSet w[20]{};
    VkDescriptorImageInfo ii[20]{};
    VkDescriptorBufferInfo bi[20]{};
    uint32_t n = 0;
    for (const Wr &x : ws) {
        w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[n].dstSet = set;
        w[n].dstBinding = n;
        w[n].descriptorCount = 1;
        if (x.k == Wr::SB) {
            w[n].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bi[n] = {x.b, 0, VK_WHOLE_SIZE};
            w[n].pBufferInfo = &bi[n];
        } else {
            w[n].descriptorType =
                x.k == Wr::C ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            ii[n] = {x.k == Wr::C ? s->samp : VK_NULL_HANDLE, x.v, VK_IMAGE_LAYOUT_GENERAL};
            w[n].pImageInfo = &ii[n];
        }
        n++;
    }
    s->f->UpdateDescriptorSets(s->dev, n, w, 0, nullptr);
}

void barrier_compute(FgSwapchain *s, VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    s->f->CmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void img_barrier(FgSwapchain *s, VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                 VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = sa;
    b.dstAccessMask = da;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    s->f->CmdPipelineBarrier(cb, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
}

uint32_t groups(uint32_t n, uint32_t g) { return (n + g - 1) / g; }

// ------------------------------------------------------------------ private submissions
bool queue_submit(FgSwapchain *s, const VkSubmitInfo &si, VkFence fence) {
    DeviceData *dd = s->dd;
    std::unique_lock<std::mutex> lk(dd->queue_mu, std::defer_lock);
    if (dd->shared_queue) lk.lock();
    return s->f->QueueSubmit(dd->queue, 1, &si, fence) == VK_SUCCESS;
}

// Begins a private command buffer. Returns ring index.
int sub_begin(FgSwapchain *s, VkCommandBuffer *out, int kind = 0) {
    std::lock_guard<std::mutex> lk(s->sub_mu);
    int k = (int)(s->submitted % K);
    if (s->subNo[k]) {
        s->f->WaitForFences(s->dev, 1, &s->subFence[k], VK_TRUE, UINT64_MAX);
        if (s->qpool && s->subKind[k]) {
            uint64_t q[2] = {0, 0};
            if (s->f->GetQueryPoolResults(s->dev, s->qpool, (uint32_t)k * 2, 2, sizeof(q), q, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && q[1] > q[0]) {
                float ms = (float)((q[1] - q[0]) * s->ts_period_ns / 1e6);
                std::atomic<float> &acc = s->subKind[k] == 1 ? s->st.gpu_flow_ms : s->subKind[k] == 3 ? s->st.gpu_light_ms : s->st.gpu_gen_ms;
                float prev = acc.load();
                acc = prev == 0 ? ms : prev * 0.9f + ms * 0.1f;
            }
        }
    }
    s->f->ResetFences(s->dev, 1, &s->subFence[k]);
    s->f->ResetCommandBuffer(s->subCmd[k], 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    s->f->BeginCommandBuffer(s->subCmd[k], &bi);
    s->subKind[k] = s->qpool ? kind : 0;
    if (s->subKind[k]) {
        s->f->CmdResetQueryPool(s->subCmd[k], s->qpool, (uint32_t)k * 2, 2);
        s->f->CmdWriteTimestamp(s->subCmd[k], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s->qpool, (uint32_t)k * 2);
    }
    *out = s->subCmd[k];
    return k;
}

uint64_t sub_end(FgSwapchain *s, int k, uint32_t nwait, const VkSemaphore *waits, const VkPipelineStageFlags *stages,
                 uint32_t nsig, const VkSemaphore *sigs) {
    if (s->subKind[k])
        s->f->CmdWriteTimestamp(s->subCmd[k], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->qpool, (uint32_t)k * 2 + 1);
    s->f->EndCommandBuffer(s->subCmd[k]);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = nwait;
    si.pWaitSemaphores = waits;
    si.pWaitDstStageMask = stages;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &s->subCmd[k];
    si.signalSemaphoreCount = nsig;
    si.pSignalSemaphores = sigs;
    std::lock_guard<std::mutex> lk(s->sub_mu);
    uint64_t no = ++s->submitted;
    s->subNo[k] = no;
    if (!queue_submit(s, si, s->subFence[k])) {
        LOGE("private submit failed");
        s->result = VK_ERROR_DEVICE_LOST;
    }
    return no;
}

// Waits until private submission `no` has completed. Safe from any thread: the ring
// fences are only reset by sub_begin() under sub_mu, so the status is polled under the
// same lock (never blocking inside vkWaitForFences on a fence another thread may reset,
// which hangs the Adreno driver).
void sub_wait(FgSwapchain *s, uint64_t no) {
    if (!no) return;
    for (int spin = 0;; spin++) {
        {
            std::lock_guard<std::mutex> lk(s->sub_mu);
            int k = (int)((no - 1) % K);  // submission `no` was recorded at ring index (no-1)%K
            if (s->subNo[k] != no) return;  // ring reused => long completed
            VkResult st = s->f->GetFenceStatus(s->dev, s->subFence[k]);
            if (st != VK_NOT_READY) return;  // signalled (or device lost)
        }
        if (spin < 50) sched_yield();
        else usleep(spin < 200 ? 100 : 500);
    }
}

// ------------------------------------------------------------------ setup
bool setup(FgSwapchain *s) {
    auto &f = *s->f;
    DeviceData *dd = s->dd;
    VkDevice dev = s->dev;
    const FgConfig &cfg = s->cfg;

    // format support
    VkFormatProperties fp{};
    dd->inst->fn.GetPhysicalDeviceFormatProperties(dd->phys, s->fmt, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
        LOGW("fg: format %d not filterable, passthrough", s->fmt);
        return false;
    }
    if (!dd->storage_r8) {
        LOGW("fg: R8 storage images unsupported");
        return false;
    }

    uint32_t n = 0;
    f.GetSwapchainImagesKHR(dev, s->sc, &n, nullptr);
    s->scimg.resize(n);
    f.GetSwapchainImagesKHR(dev, s->sc, &n, s->scimg.data());

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    if (f.CreateSampler(dev, &sci, nullptr, &s->samp) != VK_SUCCESS) return false;

    // modules + pipelines
    s->modules[0] = make_module(s, k_luma_comp, sizeof(k_luma_comp));
    s->modules[1] = make_module(s, k_down_comp, sizeof(k_down_comp));
    s->modules[2] = make_module(s, k_me_comp, sizeof(k_me_comp));
    s->modules[3] = make_module(s, k_smooth_comp, sizeof(k_smooth_comp));
    s->modules[4] = make_module(s, k_pack_comp, sizeof(k_pack_comp));
    s->modules[5] = make_module(s, k_npudec_comp, sizeof(k_npudec_comp));
    s->modules[6] = make_module(s, k_fullscreen_vert, sizeof(k_fullscreen_vert));
    s->modules[7] = make_module(s, k_warp_frag, sizeof(k_warp_frag));
    if (!make_compute(s, s->pLuma, s->modules[0], "cs", sizeof(PcLuma)) ||
        !make_compute(s, s->pDown, s->modules[1], "cs", sizeof(PcDown)) ||
        !make_compute(s, s->pMe, s->modules[2], "ccccsbc", sizeof(PcMe)) ||
        !make_compute(s, s->pSmooth, s->modules[3], "cs", sizeof(PcSmooth)) ||
        !make_compute(s, s->pPack, s->modules[4], "ccbcb", sizeof(PcPack)) ||
        !make_compute(s, s->pDec, s->modules[5], "bsss", sizeof(PcDec)) ||
        !make_warp(s, s->modules[6], s->modules[7])) {
        LOGE("fg: pipeline creation failed");
        return false;
    }

    // swapchain views/framebuffers/semaphores
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    s->scview.resize(n);
    s->fb.resize(n);
    s->presentSem.resize(n);
    s->renderSem.resize(n);
    for (uint32_t i = 0; i < n; i++) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = s->scimg[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = s->fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (f.CreateImageView(dev, &vi, nullptr, &s->scview[i]) != VK_SUCCESS) return false;
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = s->rp;
        fci.attachmentCount = 1;
        fci.pAttachments = &s->scview[i];
        fci.width = s->ext.width;
        fci.height = s->ext.height;
        fci.layers = 1;
        if (f.CreateFramebuffer(dev, &fci, nullptr, &s->fb[i]) != VK_SUCCESS) return false;
        f.CreateSemaphore(dev, &semi, nullptr, &s->presentSem[i]);
        f.CreateSemaphore(dev, &semi, nullptr, &s->renderSem[i]);
    }

    // history + pyramid
    uint32_t W = s->ext.width, H = s->ext.height;
    uint32_t w = (W + 1) / 2, h = (H + 1) / 2;
    s->nlev = 0;
    while (s->nlev < MAXL && std::min(w, h) >= 12) {
        s->lw[s->nlev] = w;
        s->lh[s->nlev] = h;
        s->gw[s->nlev] = (w + 3) / 4;
        s->gh[s->nlev] = (h + 3) / 4;
        s->nlev++;
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }
    if (s->nlev < 3) {
        LOGW("fg: swapchain too small (%ux%u)", W, H);
        return false;
    }
    // Final motion grid: the finest level whose block count fits the budget. At 720p this
    // is L0 (8 px blocks); at 1440x3168 it is L1 (16 px blocks) -- same relative detail,
    // a quarter of the work.
    {
        const uint32_t budget = cfg.quality == FG_Q_PERFORMANCE ? 6000
                                : cfg.quality == FG_Q_BALANCED  ? 12000
                                : cfg.quality == FG_Q_QUALITY   ? 20000
                                                                : 40000;
        s->jf = 0;
        while (s->jf + 3 < s->nlev && s->gw[s->jf] * s->gh[s->jf] > budget) s->jf++;
    }
    const VkImageUsageFlags su = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (int i = 0; i < S; i++) {
        if (!make_img(s, s->hist[i], W, H, s->fmt, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        for (int j = 0; j < s->nlev; j++)
            if (!make_img(s, s->pyr[i][j], s->lw[j], s->lh[j], VK_FORMAT_R8_UNORM, su)) return false;
        if (!make_img(s, s->flowFinal[i], s->gw[s->jf], s->gh[s->jf], VK_FORMAT_R16G16B16A16_SFLOAT, su))
            return false;
    }
    for (int j = s->jf; j < s->nlev; j++) {
        if (!make_img(s, s->flowTmp[j], s->gw[j], s->gh[j], VK_FORMAT_R16G16B16A16_SFLOAT, su)) return false;
        if (!make_img(s, s->flowLvl[j], s->gw[j], s->gh[j], VK_FORMAT_R16G16B16A16_SFLOAT, su)) return false;
    }
    if (!make_img(s, s->dummyFlow, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, su) ||
        !make_img(s, s->dummyMask, 1, 1, VK_FORMAT_R8_UNORM, su))
        return false;
    if (!make_buf(s, s->stats, 32 * S, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
                  false))
        return false;

    // NPU resources (sized from the model; created only if the NPU is ready now —
    // otherwise they are created lazily on first availability by the pacer)
    s->transpose = H > W;

    // descriptor pool
    VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 512},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 256;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = ps;
    if (f.CreateDescriptorPool(dev, &dpi, nullptr, &s->dpool) != VK_SUCCESS) return false;

    for (int b = 0; b < S; b++) {
        int a = (b + S - 1) % S;
        s->sLuma[b] = alloc_set(s, s->pLuma);
        write_set(s, s->sLuma[b], {C(s->hist[b]), SI(s->pyr[b][0])});
        for (int j = 0; j + 1 < s->nlev; j++) {
            s->sDown[b][j] = alloc_set(s, s->pDown);
            write_set(s, s->sDown[b][j], {C(s->pyr[b][j]), SI(s->pyr[b][j + 1])});
        }
        for (int j = s->jf; j < s->nlev; j++) {
            const Img &coarse = (j + 1 < s->nlev) ? s->flowLvl[j + 1] : s->dummyFlow;
            s->sMe[b][j] = alloc_set(s, s->pMe);
            write_set(s, s->sMe[b][j],
                      {C(s->pyr[a][j]), C(s->pyr[b][j]), C(coarse), C(s->flowFinal[a]), SI(s->flowTmp[j]),
                       SB(s->stats), C(s->npuFb.img ? s->npuFb : s->dummyFlow)});
            s->sSmooth[b][j] = alloc_set(s, s->pSmooth);
            write_set(s, s->sSmooth[b][j], {C(s->flowTmp[j]), SI(j == s->jf ? s->flowFinal[b] : s->flowLvl[j])});
        }
        for (int p = 0; p < 2; p++) {
            s->sWarp[b][p] = alloc_set(s, s->pWarp);
            write_set(s, s->sWarp[b][p],
                      {C(s->hist[a]), C(s->hist[b]), C(s->flowFinal[b]), C(s->dummyFlow), C(s->dummyMask),
                       SB(s->stats), C(s->hist[(b + S - 2) % S]), C(s->dummyMask), C(s->dummyMask), C(s->dummyFlow),
                       C(s->dummyFlow), C(s->dummyMask), C(s->dummyMask), C(s->dummyFlow), C(s->dummyFlow),
                       C(s->dummyFlow), C(s->dummyFlow)});
        }
    }

    // command pools and buffers
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = dd->family;
    if (f.CreateCommandPool(dev, &cpi, nullptr, &s->capPool) != VK_SUCCESS) return false;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (f.CreateCommandPool(dev, &cpi, nullptr, &s->ourPool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = s->ourPool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = K;
    if (f.AllocateCommandBuffers(dev, &cai, s->subCmd) != VK_SUCCESS) return false;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (int k = 0; k < K; k++) f.CreateFence(dev, &fci, nullptr, &s->subFence[k]);
    {
        uint32_t nf = 0;
        dd->inst->fn.GetPhysicalDeviceQueueFamilyProperties(dd->phys, &nf, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nf);
        dd->inst->fn.GetPhysicalDeviceQueueFamilyProperties(dd->phys, &nf, qf.data());
        if (dd->family < nf && qf[dd->family].timestampValidBits && dd->props.limits.timestampPeriod > 0 &&
            f.CreateQueryPool && f.GetQueryPoolResults) {
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 2 * K;
            if (f.CreateQueryPool(dev, &qi, nullptr, &s->qpool) != VK_SUCCESS) s->qpool = VK_NULL_HANDLE;
            s->ts_period_ns = dd->props.limits.timestampPeriod;
        }
    }
    for (int k = 0; k < ACQ; k++) f.CreateSemaphore(dev, &semi, nullptr, &s->acqSem[k]);
    for (int i = 0; i < S; i++) {
        f.CreateFence(dev, &fci, nullptr, &s->capFence[i]);
        f.CreateSemaphore(dev, &semi, nullptr, &s->capSem[i]);
    }

    // one-time init: everything to GENERAL
    {
        VkCommandBuffer cb;
        int k = sub_begin(s, &cb);
        auto gen = [&](const Img &im) {
            if (im.img)
                img_barrier(s, cb, im.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        };
        for (int i = 0; i < S; i++) {
            gen(s->hist[i]);
            for (int j = 0; j < s->nlev; j++) gen(s->pyr[i][j]);
            gen(s->flowFinal[i]);
        }
        for (int j = 0; j < MAXL; j++) {
            gen(s->flowTmp[j]);
            gen(s->flowLvl[j]);
        }
        gen(s->dummyFlow);
        gen(s->dummyMask);
        f.CmdFillBuffer(cb, s->stats.buf, 0, VK_WHOLE_SIZE, 0);
        uint64_t no = sub_end(s, k, 0, nullptr, nullptr, 0, nullptr);
        sub_wait(s, no);
    }

    // pre-recorded capture command buffers: [image][slot]
    s->capCmd.resize((size_t)n * S);
    cai.commandPool = s->capPool;
    cai.commandBufferCount = n * S;
    if (f.AllocateCommandBuffers(dev, &cai, s->capCmd.data()) != VK_SUCCESS) return false;
    for (uint32_t i = 0; i < n; i++)
        for (int b = 0; b < S; b++) {
            VkCommandBuffer cb = s->capCmd[i * S + b];
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            f.BeginCommandBuffer(cb, &bi);
            img_barrier(s, cb, s->scimg[i], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0,
                        VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT);
            img_barrier(s, cb, s->hist[b].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                        VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkImageCopy cp{};
            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cp.dstSubresource = cp.srcSubresource;
            cp.extent = {W, H, 1};
            f.CmdCopyImage(cb, s->scimg[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s->hist[b].img,
                           VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
            img_barrier(s, cb, s->scimg[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                        VK_ACCESS_TRANSFER_READ_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            barrier_compute(s, cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            // luma L0
            f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pLuma.pipe);
            f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pLuma.layout, 0, 1, &s->sLuma[b], 0,
                                    nullptr);
            PcLuma pl{(int32_t)s->lw[0], (int32_t)s->lh[0], 1.0f / W, 1.0f / H, s->srgb ? 1 : 0, {0, 0, 0}};
            f.CmdPushConstants(cb, s->pLuma.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pl), &pl);
            f.CmdDispatch(cb, groups(s->lw[0], 16), groups(s->lh[0], 8), 1);
            f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDown.pipe);
            for (int j = 0; j + 1 < s->nlev; j++) {
                barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDown.layout, 0, 1, &s->sDown[b][j],
                                        0, nullptr);
                PcDown pd{(int32_t)s->lw[j + 1], (int32_t)s->lh[j + 1], 1.0f / s->lw[j], 1.0f / s->lh[j]};
                f.CmdPushConstants(cb, s->pDown.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pd), &pd);
                f.CmdDispatch(cb, groups(s->lw[j + 1], 16), groups(s->lh[j + 1], 8), 1);
            }
            barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            f.EndCommandBuffer(cb);
        }
    return true;
}

// NPU resources are created once the engine is ready (pacer thread).
bool setup_npu(FgSwapchain *s) {
    const NpuInfo &ni = s->npu->info();
    s->tw = ni.w;
    s->th = ni.h;
    s->tc = ni.cout;
    s->tow = ni.ow;
    s->toh = ni.oh;
    // flow images live at the OUTPUT tensor resolution, in game orientation
    uint32_t iw = s->transpose ? (uint32_t)s->toh : (uint32_t)s->tow;
    uint32_t ih = s->transpose ? (uint32_t)s->tow : (uint32_t)s->toh;
    const VkImageUsageFlags su = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (int p = 0; p < 2; p++) {
        if (!make_buf(s, s->pack[p], (ni.in_bytes + 3) & ~size_t(3), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true) ||
            !make_buf(s, s->nout[p], (ni.out_bytes + 3) & ~size_t(3), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                      false) ||
            !make_buf(s, s->prior[p], (ni.prior_bytes + 3) & ~size_t(3), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                      true) ||
            !make_img(s, s->npuFlow[p], iw, ih, VK_FORMAT_R16G16B16A16_SFLOAT, su) ||
            !make_img(s, s->npuMask[p], iw, ih, VK_FORMAT_R8_UNORM, su))
            return false;
    }
    if (!make_img(s, s->npuFb, iw, ih, VK_FORMAT_R16G16B16A16_SFLOAT, su)) return false;
    VkCommandBuffer cb;
    int k = sub_begin(s, &cb);
    for (int p = 0; p < 2; p++) {
        img_barrier(s, cb, s->npuFlow[p].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        img_barrier(s, cb, s->npuMask[p].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    img_barrier(s, cb, s->npuFb.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    uint64_t no = sub_end(s, k, 0, nullptr, nullptr, 0, nullptr);
    // `no` is the newest private submission and the queue executes in order, so every
    // command buffer that used the warp sets has finished: they may be rewritten now.
    sub_wait(s, no);
    for (int b = 0; b < S; b++) {
        int a = (b + S - 1) % S;
        for (int p = 0; p < 2; p++) {
            s->sPack[b][p] = alloc_set(s, s->pPack);
            write_set(s, s->sPack[b][p], {C(s->hist[a]), C(s->hist[b]), SB(s->pack[p]), C(s->flowFinal[b]), SB(s->prior[p])});
            write_set(s, s->sWarp[b][p],
                      {C(s->hist[a]), C(s->hist[b]), C(s->flowFinal[b]), C(s->npuFlow[p]), C(s->npuMask[p]),
                       SB(s->stats), C(s->hist[(b + S - 2) % S]), C(s->light ? s->aoImg[a] : s->dummyMask),
                       C(s->light ? s->aoImg[b] : s->dummyMask), C(s->light ? s->rfImg[a] : s->dummyFlow),
                       C(s->light ? s->rfImg[b] : s->dummyFlow), C(s->light ? s->shImg[a] : s->dummyMask),
                       C(s->light ? s->shImg[b] : s->dummyMask), C(s->light ? s->rfHi[a] : s->dummyFlow),
                       C(s->light ? s->rfHi[b] : s->dummyFlow), C(s->light ? s->giImg[a] : s->dummyFlow),
                       C(s->light ? s->giImg[b] : s->dummyFlow)});
        }
    }
    for (int p = 0; p < 2; p++) {
        s->sDec[p] = alloc_set(s, s->pDec);
        write_set(s, s->sDec[p], {SB(s->nout[p]), SI(s->npuFlow[p]), SI(s->npuMask[p]), SI(s->npuFb)});
    }
    // the GPU search now also samples the NPU feedback image
    for (int b = 0; b < S; b++) {
        int a = (b + S - 1) % S;
        for (int j = s->jf; j < s->nlev; j++) {
            const Img &coarse = (j + 1 < s->nlev) ? s->flowLvl[j + 1] : s->dummyFlow;
            write_set(s, s->sMe[b][j],
                      {C(s->pyr[a][j]), C(s->pyr[b][j]), C(coarse), C(s->flowFinal[a]), SI(s->flowTmp[j]),
                       SB(s->stats), C(s->npuFb)});
        }
    }
    LOGI("fg: NPU path enabled (%dx%d -> %dx%d%s)", s->tw, s->th, s->tow, s->toh, s->transpose ? ", transposed" : "");
    return true;
}

bool pair_stats(FgSwapchain *s, const Frame &b, double *raw, double *zero, double *motion);

// ------------------------------------------------------------------ neural lighting (experimental)
// Every captured real frame: GPU packs it (dpack) -> NPU infers normalised inverse depth
// (KDepthNet, light worker thread) -> GPU computes AO into the frame's history slot (pacer).
// A frame is shown only with its OWN AO (generated frames warp the AO of A and B with the
// same vectors as the colours); input latency grows by the pipeline time, display does not lag.
// light worker: the brightest distant region of this frame (god-ray source), from the depth
// model's own input colours and output depth; lightly smoothed over frames against flicker
// light direction from the game's own shading (game depth only: real normals). Surfaces facing
// the light are brighter: brightness = a + b.N over the picture, solved by least squares; b points
// to the light. Albedo differences average out over thousands of pixels. Kept smooth over time.
static void estimate_light(FgSwapchain *s, int slot, const _Float16 *rgb, const _Float16 *dep) {
    float *E = s->ldir_ema;
    if (s->gd_norm[slot][2] < 0.5f) {
        E[3] *= 0.9f;
        memcpy(s->ldir[slot], E, sizeof(float) * 4);
        return;
    }
    const int tw = s->ltw, th = s->lth, dw = s->ldw, dh = s->ldh;
    const float med = s->gd_norm[slot][0], mad = s->gd_norm[slot][1];
    const float ty = 0.577f, tx = ty * (float)dw / (float)dh;
    auto P = [&](int x, int y) {
        float inv = (float)dep[(size_t)y * dw + x] * mad + med;
        float z = 1.0f / std::max(inv, 1e-5f);
        float u = (x + 0.5f) / dw, v = (y + 0.5f) / dh;
        return std::array<float, 4>{(u * 2 - 1) * tx * z, (1 - v * 2) * ty * z, z, inv};
    };
    // normals on a coarse grid
    const int st = std::max(2, dw / 128);
    const int gw = dw / st, gh = dh / st;
    std::vector<std::array<float, 5>> G((size_t)gw * gh);  // n.xyz, z, lum (z<=0: invalid)
    for (int gy = 1; gy < gh - 1; gy++)
        for (int gx = 1; gx < gw - 1; gx++) {
            const int x = gx * st, y = gy * st;
            auto &o = G[(size_t)gy * gw + gx];
            o[3] = 0;
            auto p = P(x, y), a = P(x + 1, y), b = P(x, y + 1), a2 = P(x - 1, y), b2 = P(x, y - 1);
            if (p[3] <= 1e-5f) continue;  // sky
            float dx[3], dy[3];
            bool fx = std::fabs(a[2] - p[2]) < std::fabs(p[2] - a2[2]), fy = std::fabs(b[2] - p[2]) < std::fabs(p[2] - b2[2]);
            for (int k = 0; k < 3; k++) {
                dx[k] = fx ? a[k] - p[k] : p[k] - a2[k];
                dy[k] = fy ? b[k] - p[k] : p[k] - b2[k];
            }
            if (std::fabs(dx[2]) > 0.05f * p[2] || std::fabs(dy[2]) > 0.05f * p[2]) continue;  // an outline
            float n[3] = {dy[1] * dx[2] - dy[2] * dx[1], dy[2] * dx[0] - dy[0] * dx[2], dy[0] * dx[1] - dy[1] * dx[0]};
            float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (l < 1e-12f) continue;
            for (float &c : n) c /= l;
            if (n[0] * p[0] + n[1] * p[1] + n[2] * p[2] > 0) for (float &c : n) c = -c;  // toward the camera
            int rx = std::min(tw - 1, (int)((x + 0.5f) / dw * tw)), ry = std::min(th - 1, (int)((y + 0.5f) / dh * th));
            const _Float16 *c = rgb + ((size_t)ry * tw + rx) * 3;
            float lum = 0.2126f * (float)c[0] + 0.7152f * (float)c[1] + 0.0722f * (float)c[2];
            if (lum > 0.97f || lum < 0.02f) continue;  // clipped
            o = {n[0], n[1], n[2], p[2], lum};
        }
    // pairs across a crease of the SAME object (a crate's top and side, a pillar's two faces):
    // same material, different orientation -> the brightness ratio depends on the light only.
    struct Pair { float n1[3], n2[3], r; };
    std::vector<Pair> pairs;
    double yw = 0, tw_ = 0;  // how much the pairs differ in the vertical (elevation information)
    const int off = 3;
    for (int gy = 1; gy < gh - 1 - off; gy++)
        for (int gx = 1; gx < gw - 1 - off; gx++) {
            const auto &p = G[(size_t)gy * gw + gx];
            if (p[3] <= 0) continue;
            for (int d = 0; d < 2; d++) {
                const auto &q = G[(size_t)(gy + d * off) * gw + gx + (1 - d) * off];
                if (q[3] <= 0 || std::fabs(q[3] - p[3]) > 0.04f * p[3]) continue;  // not touching
                float dn = p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
                if (dn > 0.85f || dn < -0.2f) continue;  // flat (no crease) or unrelated
                Pair pr{{p[0], p[1], p[2]}, {q[0], q[1], q[2]}, std::log(p[4] / q[4])};
                pairs.push_back(pr);
                yw += (p[1] - q[1]) * (p[1] - q[1]);
                tw_ += (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
            }
        }
    const int cnt = (int)pairs.size();
    // search the light over the upper hemisphere with the game-like model
    // brightness = albedo * (ambient + max(N.L, 0)): the face turned away is not lit at all
    float L[4] = {0, 0, 0, 0};
    if (cnt > 40) {
        double e0 = 0;
        for (const Pair &p : pairs) e0 += std::fabs(p.r);
        e0 /= cnt;  // no light direction at all (every face equally bright)
        double best = 1e30;
        float bl[3] = {0, 0, 0};
        auto eval = [&](float el, float az, float amb) {
            const float Lv[3] = {std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az)};
            double e = 0;
            for (const Pair &p : pairs) {
                float a = std::max(p.n1[0] * Lv[0] + p.n1[1] * Lv[1] + p.n1[2] * Lv[2], 0.0f);
                float b = std::max(p.n2[0] * Lv[0] + p.n2[1] * Lv[1] + p.n2[2] * Lv[2], 0.0f);
                e += std::fabs(std::log((amb + a) / (amb + b)) - p.r);
            }
            if (e < best) { best = e; bl[0] = Lv[0]; bl[1] = Lv[1]; bl[2] = Lv[2]; }
        };
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 40; j++)
                for (float amb : {0.4f, 1.0f}) eval(0.05f + 1.35f * i / 11.0f, -3.14159f + 6.28318f * j / 40.0f, amb);
        best /= cnt;
        double el = std::asin(std::clamp((double)bl[1], -1.0, 1.0));
        double hl = std::sqrt(bl[0] * bl[0] + bl[2] * bl[2]);
        // creases between vertical faces (pillars, building corners) tell the horizontal
        // direction only: with little vertical information the elevation leans on a typical one
        const double yinfo = tw_ > 0 ? yw / tw_ : 0.0;
        const double ew = std::clamp(yinfo / 0.25, 0.0, 1.0);
        el = ew * el + (1.0 - ew) * 0.6;
        static int dbg_n = 0;
        if (s->cfg.light_debug && (dbg_n++ % 60) == 0)
            LOGI("fg: light estimate L=(%.2f %.2f %.2f) err=%.3f/%.3f yinfo=%.2f pairs=%d", bl[0], bl[1], bl[2], best, e0, yinfo, cnt);
        if (hl > 1e-3 && best < e0) {
            L[0] = (float)(bl[0] / hl * std::cos(el)); L[1] = (float)std::sin(el); L[2] = (float)(bl[2] / hl * std::cos(el));
            L[3] = std::clamp((float)((e0 - best) / std::max(e0, 1e-4) * 2.5), 0.0f, 1.0f) * std::min(1.0f, cnt / 150.0f);
        }
    }
    {
        static int dumped = 0;
        if (s->cfg.light_debug && ++dumped == 200) {  // colours and depth of one frame, offline checks
            FILE *f = fopen("/data/data/io.kamifg.app/cache/light_dump.bin", "wb");
            if (f) {
                int32_t hd[4] = {tw, th, dw, dh};
                fwrite(hd, 4, 4, f);
                fwrite(&med, 4, 1, f);
                fwrite(&mad, 4, 1, f);
                fwrite(rgb, 2, (size_t)tw * th * 3, f);
                fwrite(dep, 2, (size_t)dw * dh, f);
                fclose(f);
            }
        }
    }
    const float k = 0.15f;
    if (L[3] > 0.0f) {
        // clear fits move it, weak ones barely: the light of a scene does not jump around
        for (int i = 0; i < 3; i++) E[i] += k * L[3] * L[3] * (L[i] - E[i]);
        float n = std::sqrt(E[0] * E[0] + E[1] * E[1] + E[2] * E[2]);
        if (n > 1e-6f) for (int i = 0; i < 3; i++) E[i] /= n;
    }
    E[3] += 0.05f * (L[3] - E[3]);
    memcpy(s->ldir[slot], E, sizeof(float) * 4);
}

static void find_sun(FgSwapchain *s, int slot, const _Float16 *rgb, const _Float16 *dep) {
    const int tw = s->ltw, th = s->lth, dw = s->ldw, dh = s->ldh;
    const int GX = 48, GY = 20;
    double sx = 0, sy = 0, sw = 0, sxx = 0, syy = 0, lsum = 0;
    if (s->sunGrid.map && !s->sunGrid.coherent) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = s->sunGrid.mem;
        r.size = VK_WHOLE_SIZE;
        s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
    }
    // a light source is a COMPACT region clearly brighter than the picture: the sun, a lamp. A
    // bright hazy sky or a white wall spread over the frame is not (it washed everything out)
    float lum[48 * 20], far_[48 * 20], dgrid[48 * 20];
    double sd = 0;
    for (int gy = 0; gy < GY; gy++)
        for (int gx = 0; gx < GX; gx++) {
            float u = (gx + 0.5f) / GX, v = (gy + 0.5f) / GY;
            int x = (int)(u * tw), y = (int)(v * th);
            const _Float16 *c = rgb + ((size_t)y * tw + x) * 3;
            float l = 0.2126f * (float)c[0] + 0.7152f * (float)c[1] + 0.0722f * (float)c[2];
            float d = (float)dep[(size_t)(int)(v * dh) * dw + (int)(u * dw)];
            float hud = s->sunGrid.map ? ((const volatile float *)s->sunGrid.map)[gy * GX + gx] : 0.0f;
            lum[gy * GX + gx] = l;
            // a source may be far (sun, sky) or in the scene (a lamp: a point light for shadows)
            far_[gy * GX + gx] = 1.0f - hud;  // HUD is no source
            dgrid[gy * GX + gx] = d;
            lsum += l;
        }
    const float thr = std::max(0.82f, (float)(lsum / (GX * GY)) + 0.3f);
    for (int gy = 0; gy < GY; gy++)
        for (int gx = 0; gx < GX; gx++) {
            float u = (gx + 0.5f) / GX, v = (gy + 0.5f) / GY;
            float w = std::max(lum[gy * GX + gx] - thr, 0.0f) * far_[gy * GX + gx];
            sx += w * u; sy += w * v; sw += w;
            sxx += w * u * u; syy += w * v * v;
            sd += w * dgrid[gy * GX + gx];
        }
    float st = 0.0f;
    if (sw > 1e-6) {
        const double mx = sx / sw, my = sy / sw;
        const double spread = std::sqrt(std::max(sxx / sw - mx * mx, 0.0) + std::max(syy / sw - my * my, 0.0));
        const float x = std::clamp((float)((spread - 0.06) / 0.16), 0.0f, 1.0f);
        const float compact = 1.0f - x * x * (3.0f - 2.0f * x);
        st = std::min(1.0f, (float)(sw / (GX * GY * 0.004))) * compact;
    }
    float *e = s->sun_ema;
    if (sw > 1e-6) {
        float k = e[2] < 0.05f ? 1.0f : 0.35f;  // jump to a newly appearing source
        e[0] += k * ((float)(sx / sw) - e[0]);
        e[1] += k * ((float)(sy / sw) - e[1]);
    }
    e[2] += 0.35f * (st - e[2]);
    if (sw > 1e-6) e[3] += 0.35f * ((float)(sd / sw) - e[3]);
    s->sun[slot][0] = e[0]; s->sun[slot][1] = e[1]; s->sun[slot][2] = e[2]; s->sun[slot][3] = e[3];
    estimate_light(s, slot, rgb, dep);
}

// light worker: the game's raw depth (written by gdepth.comp) -> normalised inverse depth like
// the NPU output (median 0, mean absolute deviation 1). The first frames also decide the depth
// convention: reversed-Z leaves the sky at 0, conventional Z at 1.
static bool game_depth_normalize(FgSwapchain *s, Buf &out, int slot) {
    if (!out.coherent) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = out.mem;
        r.size = VK_WHOLE_SIZE;
        s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
    }
    const size_t n = (size_t)s->ldw * s->ldh;
    std::vector<_Float16> h(n);
    memcpy(h.data(), out.map, n * sizeof(_Float16));  // one read of uncached memory
    std::vector<float> v(n);
    size_t zeros = 0, ones = 0;
    for (size_t i = 0; i < n; i++) {
        v[i] = (float)h[i];
        zeros += v[i] < 5e-4f;
        ones += v[i] > 0.98f;
    }
    if (s->gd_conv < 0 && (zeros + ones) > n / 50) {
        s->gd_conv = ones > zeros ? 1 : 0;
        LOGI("fg: game depth convention: %s", s->gd_conv ? "conventional Z" : "reversed Z");
        if (s->gd_conv == 1)
            for (float &x : v) x = 1.0f - x;
    }
    std::vector<float> t(v);
    std::nth_element(t.begin(), t.begin() + n / 2, t.end());
    const float med = t[n / 2];
    double mad = 0;
    for (float x : v) mad += std::fabs(x - med);
    mad = std::max(mad / n, 1e-6);
    // inverse depth is very skewed (near objects grow without bound): compress the near tail so
    // the lighting thresholds tuned on the depth model's output keep their meaning
    for (size_t i = 0; i < n; i++) {
        // very near geometry grows without bound in inverse depth: clamp far out (a log
        // compression here flattened the floor's slope near the camera)
        h[i] = (_Float16)std::min((float)((v[i] - med) / mad), 200.0f);
    }
    {
        static int dumped = 0;
        if (s->cfg.light_debug && ++dumped == 200) {  // one frame of raw depth for offline checks
            FILE *f = fopen("/data/data/io.kamifg.app/cache/gd_dump.bin", "wb");
            if (f) {
                int32_t hd[2] = {s->ldw, s->ldh};
                fwrite(hd, 4, 2, f);
                fwrite(v.data(), 4, n, f);
                fclose(f);
            }
        }
    }
    s->gd_norm[slot][0] = med;
    s->gd_norm[slot][1] = (float)mad;
    s->gd_norm[slot][2] = 1.0f;
    memcpy(out.map, h.data(), n * sizeof(_Float16));
    return true;
}

void light_worker(FgSwapchain *s) {
    pthread_setname_np(pthread_self(), "kfg-light");
    for (;;) {
        FgSwapchain::LightJob j;
        {
            std::unique_lock<std::mutex> lk(s->light_mu);
            s->light_cv.wait(lk, [&] { return s->stop.load() || !s->light_jobs.empty(); });
            if (s->stop) return;
            j = s->light_jobs.front();
            s->light_jobs.pop_front();
        }
        sub_wait(s, j.sub);              // pack done
        sub_wait(s, s->ao_sub[j.slot]);  // the previous AO pass of this slot has read dout
        Buf &in = s->dpk[j.slot], &out = s->dout[j.slot];
        if (!in.coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            r.memory = in.mem;
            r.size = VK_WHOLE_SIZE;
            s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
        }
        float ms = 0;
        if (j.game) {
            if (!game_depth_normalize(s, out, j.slot)) continue;
            s->light_src = 1;
        } else {
            if (!s->npu->run_depth(in.map, out.map, &ms)) continue;
            s->light_src = 0;
            s->gd_norm[j.slot][2] = 0.0f;
        }
        if (!out.coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            r.memory = out.mem;
            r.size = VK_WHOLE_SIZE;
            s->f->FlushMappedMemoryRanges(s->dev, 1, &r);
        }
        find_sun(s, j.slot, (const _Float16 *)in.map, (const _Float16 *)out.map);
        s->depth_done[j.slot] = j.seq;
        float total = (float)((now_ns() - j.t) / 1e6);
        float prev = s->light_ms.load();
        s->light_ms = prev == 0 ? total : prev * 0.9f + total * 0.1f;
        {
            std::lock_guard<std::mutex> lk(s->in_mu);  // wake the pacer: an AO pass can go out
        }
        s->in_cv.notify_all();
        s->light_cv.notify_all();
    }
}

bool setup_light(FgSwapchain *s) {
    const NpuInfo &di = s->npu->depth_info();
    s->ltw = di.w; s->lth = di.h; s->ldw = di.ow; s->ldh = di.oh;
    // lighting image at the depth tensor's size (low-frequency effects); with the game's depth,
    // shadows and reflections come from their own fine passes
    s->aow = s->transpose ? (uint32_t)s->lth : (uint32_t)s->ltw;
    s->aoh = s->transpose ? (uint32_t)s->ltw : (uint32_t)s->lth;
    // fine game depth: half the swapchain, tensor orientation
    s->ghw = (s->transpose ? s->ext.height : s->ext.width) / 2;
    s->ghh = (s->transpose ? s->ext.width : s->ext.height) / 2;
    s->lmod[0] = make_module(s, k_dpack_comp, sizeof(k_dpack_comp));
    s->lmod[1] = make_module(s, k_ao_comp, sizeof(k_ao_comp));
    s->lmod[2] = make_module(s, k_gdepth_comp, sizeof(k_gdepth_comp));
    {
        VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
        sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (s->f->CreateSampler(s->dev, &sc, nullptr, &s->sampN) != VK_SUCCESS) return false;
    }
    if (!make_compute(s, s->pGd, s->lmod[2], "cbs", sizeof(PcGd)) ||
        !make_compute(s, s->pDpack, s->lmod[0], "cb", sizeof(PcDpack)) ||
        !make_compute(s, s->pAo, s->lmod[1], "bsbbssssbsccsssssc", sizeof(PcAo)))
        return false;
    const VkImageUsageFlags su = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < S; i++) {
        if (!make_buf(s, s->dpk[i], (di.in_bytes + 3) & ~size_t(3), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true) ||
            !make_buf(s, s->dout[i], (di.out_bytes + 3) & ~size_t(3), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false) ||
            !make_img(s, s->aoImg[i], s->aow, s->aoh, VK_FORMAT_R8G8B8A8_UNORM, su) ||
            !make_img(s, s->rfImg[i], s->aow, s->aoh, VK_FORMAT_R16G16B16A16_SFLOAT, su) ||
            !make_img(s, s->gdHi[i], s->ghw, s->ghh, VK_FORMAT_R32_SFLOAT, su) ||
            !make_img(s, s->shImg[i], s->ext.width / 2, s->ext.height / 2, VK_FORMAT_R8G8B8A8_UNORM, su) ||
            !make_img(s, s->rfHi[i], s->ext.width / 2, s->ext.height / 2, VK_FORMAT_R16G16B16A16_SFLOAT, su) ||
            !make_img(s, s->giImg[i], s->aow, s->aoh, VK_FORMAT_R16G16B16A16_SFLOAT, su))
            return false;
        s->sDpack[i] = alloc_set(s, s->pDpack);
        s->sGd[i] = alloc_set(s, s->pGd);
        write_set(s, s->sDpack[i], {C(s->hist[i]), SB(s->dpk[i])});
    }
    if (!make_img(s, s->hudImg, s->aow, s->aoh, VK_FORMAT_R8G8B8A8_UNORM, su) ||
        !make_img(s, s->depImg, (uint32_t)s->ldw, (uint32_t)s->ldh, VK_FORMAT_R32_SFLOAT, su) ||
        !make_buf(s, s->sunGrid, 48 * 20 * 4 + 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false))
        return false;
    memset(s->sunGrid.map, 0, 48 * 20 * 4 + 16);
    for (int i = 0; i < S; i++) {
        const int pv = (i + S - 1) % S;
        s->sAo[i] = alloc_set(s, s->pAo);
        write_set(s, s->sAo[i], {SB(s->dout[i]), SI(s->aoImg[i]), SB(s->dpk[i]), SB(s->dpk[pv]), SI(s->hudImg),
                                 SI(s->aoImg[pv]), SI(s->rfImg[i]), SI(s->rfImg[pv]), SB(s->sunGrid),
                                 SI(s->depImg), C(s->depImg), C(s->gdHi[i]), SI(s->shImg[i]), SI(s->shImg[pv]),
                                 SI(s->rfImg[i]), SI(s->rfHi[i]), SI(s->giImg[i]), C(s->shImg[i])});
    }
    VkCommandBuffer cb;
    int k = sub_begin(s, &cb);
    for (int i = 0; i <= 6 * S + 1; i++) {
        VkImage im = i < S ? s->aoImg[i].img : i < 2 * S ? s->rfImg[i - S].img : i == 2 * S ? s->hudImg.img
                   : i == 2 * S + 1 ? s->depImg.img : i < 3 * S + 2 ? s->gdHi[i - 2 * S - 2].img
                   : i < 4 * S + 2 ? s->shImg[i - 3 * S - 2].img : i < 5 * S + 2 ? s->rfHi[i - 4 * S - 2].img
                   : s->giImg[i - 5 * S - 2].img;
        img_barrier(s, cb, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue cv{};  // no lighting, no HUD known yet
        if (i < S || (i >= 3 * S + 2 && i < 4 * S + 2)) cv.float32[0] = cv.float32[1] = cv.float32[2] = cv.float32[3] = i < S ? 0.0f : 1.0f;
        if (i < S) cv.float32[3] = 1.0f;
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        s->f->CmdClearColorImage(cb, im, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &rr);
        img_barrier(s, cb, im, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    uint64_t no = sub_end(s, k, 0, nullptr, nullptr, 0, nullptr);
    sub_wait(s, no);  // every earlier user of the warp sets has finished: rewrite them
    s->light = true;
    for (int b = 0; b < S; b++) {
        int a = (b + S - 1) % S;
        for (int p = 0; p < 2; p++)
            write_set(s, s->sWarp[b][p],
                      {C(s->hist[a]), C(s->hist[b]), C(s->flowFinal[b]), C(s->tw ? s->npuFlow[p] : s->dummyFlow),
                       C(s->tw ? s->npuMask[p] : s->dummyMask), SB(s->stats), C(s->hist[(b + S - 2) % S]),
                       C(s->aoImg[a]), C(s->aoImg[b]), C(s->rfImg[a]), C(s->rfImg[b]), C(s->shImg[a]),
                       C(s->shImg[b]), C(s->rfHi[a]), C(s->rfHi[b]), C(s->giImg[a]),
                       C(s->giImg[b])});
    }
    s->light_thread = std::thread(light_worker, s);
    LOGI("fg: neural lighting on (depth %dx%d -> %dx%d, AO %ux%u)", s->ltw, s->lth, s->ldw, s->ldh, s->aow, s->aoh);
    return true;
}

// pacer: pack a freshly captured frame for the depth model
void light_pack(FgSwapchain *s, const Frame &fr) {
    VkCommandBuffer cb;
    int k = sub_begin(s, &cb);
    barrier_compute(s, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    PcDpack pc{s->ltw, s->lth, s->transpose ? 1 : 0, s->srgb ? 1 : 0, 1.0f / s->ext.width, 1.0f / s->ext.height};
    s->f->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDpack.pipe);
    s->f->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDpack.layout, 0, 1, &s->sDpack[fr.slot], 0,
                                nullptr);
    s->f->CmdPushConstants(cb, s->pDpack.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    s->f->CmdDispatch(cb, groups((uint32_t)s->ltw / 2, 16), groups((uint32_t)s->lth, 8), 1);
    // the game's own depth for this frame (copied inside its command buffers): exact geometry,
    // used instead of the NPU's estimate
    bool game = false;
    VkImageView gv;
    uint32_t gw, gh;
    uint64_t gs;
    // the latest copy is used even when the game did not draw a new frame since (no fallback to
    // the NPU's estimate: switching sources between frames made the lighting flicker)
    if (s->cfg.light_game_depth && gd_latest(&gv, &gw, &gh, &gs) && gs + 240 > s->gd_seq) {
        s->gd_seq = gs;
        VkDescriptorImageInfo ii{s->sampN, gv, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bi{s->dout[fr.slot].buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo hi{VK_NULL_HANDLE, s->gdHi[fr.slot].view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[3]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                  {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstSet = w[1].dstSet = w[2].dstSet = s->sGd[fr.slot];
        w[2].dstBinding = 2;
        w[2].descriptorCount = 1;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[2].pImageInfo = &hi;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &ii;
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &bi;
        s->f->UpdateDescriptorSets(s->dev, 3, w, 0, nullptr);
        PcGd gp{s->ldw, s->ldh, s->transpose ? 1 : 0, s->gd_conv == 1 ? 1 : 0, 0, (int32_t)s->ghw, (int32_t)s->ghh};
        s->f->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pGd.pipe);
        s->f->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pGd.layout, 0, 1, &s->sGd[fr.slot], 0, nullptr);
        s->f->CmdPushConstants(cb, s->pGd.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
        s->f->CmdDispatch(cb, groups((uint32_t)s->ldw / 2, 16), groups((uint32_t)s->ldh, 8), 1);
        gp.mode = 1;
        s->f->CmdPushConstants(cb, s->pGd.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
        s->f->CmdDispatch(cb, groups(s->ghw, 16), groups(s->ghh, 8), 1);
        game = true;
    }
    barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    uint64_t no = sub_end(s, k, 0, nullptr, nullptr, 0, nullptr);
    s->dpack_sub[fr.slot] = no;
    {
        std::lock_guard<std::mutex> lk(s->light_mu);
        s->light_jobs.push_back({fr.slot, fr.seq, no, now_ns(), game});
    }
    s->light_cv.notify_all();
}

// pacer: submit AO passes for every slot whose depth arrived
void light_service(FgSwapchain *s) {
    for (int i = 0; i < S; i++) {
        uint64_t d = s->depth_done[i].load();
        if (!d || d == s->ao_seq[i]) continue;
        {
            // rain streaks counted by the previous lighting pass: wet ground rises within about a
            // second of steady rain and dries slowly (~15 s) after it stops
            volatile uint32_t *cnt = (volatile uint32_t *)s->sunGrid.map + 960;
            if (!s->sunGrid.coherent) {
                VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                r.memory = s->sunGrid.mem;
                r.size = VK_WHOLE_SIZE;
                s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
            }
            const float share = (float)*cnt / (float)std::max<uint32_t>(s->aow * s->aoh, 1);
            *cnt = 0;
            s->rain += 0.1f * (share - s->rain);
            const float x = std::clamp((s->rain - 0.003f) / 0.012f, 0.0f, 1.0f);
            const float target = x * x * (3.0f - 2.0f * x);
            s->wet += target > s->wet ? 0.03f * (target - s->wet) : 0.002f * (target - s->wet);
            if (!s->sunGrid.coherent) {
                VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                r.memory = s->sunGrid.mem;
                r.size = VK_WHOLE_SIZE;
                s->f->FlushMappedMemoryRanges(s->dev, 1, &r);
            }
        }
        VkCommandBuffer cb;
        int k = sub_begin(s, &cb, 3);  // timed: the lighting pass's GPU time
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        // host-written depth in; the previous readers of this slot's AO (fragment) are done;
        // the previous lighting pass (HUD memory, previous lighting) has finished
        s->f->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        const FgConfig &c = s->cfg;
        PcAo pc{(int32_t)s->aow, (int32_t)s->aoh, s->transpose ? 1 : 0, s->ldw, s->ldh, s->ltw, s->lth, 0,
                0.022f, c.light_ao_on ? c.light_ao / 100.0f : 0.0f, c.light_bloom_on ? c.light_bloom / 100.0f : 0.0f,
                c.light_rays_on ? c.light_rays / 100.0f : 0.0f, c.light_refl_on ? c.light_refl / 100.0f : 0.0f,
                s->sun[i][0], s->sun[i][1], s->sun[i][2],
                s->last_zero > 0.008 ? 1.0f : 0.0f,  // the picture changes: camera / scene moving
                s->ao_seq[(i + S - 1) % S] + 1 == d ? 1 : 0, s->wet, c.light_debug,
                s->gd_norm[i][2] > 0.5f ? 1 : 0, s->gd_norm[i][0], s->gd_norm[i][1], s->sun[i][3],
                s->ldir[i][0], s->ldir[i][1], s->ldir[i][2], s->ldir[i][3],
                (int32_t)s->ghw, (int32_t)s->ghh, (int32_t)(d & 0x7fffffff),
                c.light_ao_on ? c.light_bounce / 100.0f : 0.0f};
        s->f->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pAo.pipe);
        s->f->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pAo.layout, 0, 1, &s->sAo[i], 0, nullptr);
        // HUD learning, its dilation, then the lighting (each pass sees the previous one's writes)
        for (int m : {3, 0, 2, 1, 4, 5, 6}) {
            pc.mode = m;
            s->f->CmdPushConstants(cb, s->pAo.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            if (m == 3) s->f->CmdDispatch(cb, groups((uint32_t)s->ldw, 16), groups((uint32_t)s->ldh, 8), 1);
            else if (m == 4 || m == 5) s->f->CmdDispatch(cb, groups(s->ext.width / 2, 16), groups(s->ext.height / 2, 8), 1);
            else s->f->CmdDispatch(cb, groups(s->aow, 16), groups(s->aoh, 8), 1);
            barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        s->ao_sub[i] = sub_end(s, k, 0, nullptr, nullptr, 0, nullptr);
        s->ao_seq[i] = d;
    }
}

// pacer: make sure fr's AO pass is submitted, waiting for the NPU up to `wait_ns`
bool light_ready(FgSwapchain *s, const Frame &fr, int64_t wait_ns) {
    if (!s->light || fr.slot < 0) return false;
    const int64_t end = now_ns() + wait_ns;
    for (;;) {
        light_service(s);
        if (s->ao_seq[fr.slot] == fr.seq) return true;
        if (now_ns() >= end) return false;
        std::unique_lock<std::mutex> lk(s->light_mu);
        s->light_cv.wait_for(lk, std::chrono::microseconds(500));
    }
}

// AO bits for rendering frame b (and a, for generated frames)
int light_flags(FgSwapchain *s, const Frame *a, const Frame &b, int64_t wait_ns) {
    if (!s->light || !s->cfg.light) return 0;
    int f = 4096;
    if (!light_ready(s, b, wait_ns)) {
        if (s->extra_margin < 8000000) s->extra_margin += 250000;  // schedule later next time
        // like the HDR conversion, the lighting must never drop out for a frame (a visible
        // blink): use the previous frame's (bound as A for this slot) when it is recent
        const int ps = b.slot >= 0 ? (b.slot + S - 1) % S : -1;
        if (ps < 0 || !s->ao_seq[ps] || s->ao_seq[ps] + 3 < b.seq) return 0;
        s->st.light_reuse++;
        f |= 32768;
        if (s->cfg.light_debug) f |= 8192;
        return f;
    }
    if (!a || a->slot < 0 || s->ao_seq[a->slot] != a->seq) f |= 16384;
    if (s->cfg.light_debug) f |= 8192;
    return f;
}

// ------------------------------------------------------------------ flow
void submit_flow(FgSwapchain *s, Frame &a, Frame &b) {
    auto &f = *s->f;
    const FgConfig &cfg = s->cfg;
    int sa = a.slot, sb = b.slot;
    VkCommandBuffer cb;
    int k = sub_begin(s, &cb, 1);
    f.CmdFillBuffer(cb, s->stats.buf, (VkDeviceSize)sb * 32, 32, 0);
    barrier_compute(s, cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    int refine = cfg.quality == FG_Q_PERFORMANCE ? 1 : (cfg.quality == FG_Q_BALANCED ? 2 : 3);
    // the learned NPU flow covers large/complex motion: the GPU search can be lighter
    if (cfg.engine == FG_ENGINE_HYBRID && s->npu_on && s->npu && s->npu->trusted() && refine > 1) refine--;
    if (s->thermal >= 3) refine = 1;
    const bool temporal = s->finalValid[sa];
    // NPU feedback is fresh when it describes the pair right before (a, b)
    const bool npu_fb = s->npuFb.img && s->npu_fb_seq && a.seq >= s->npu_fb_seq && a.seq - s->npu_fb_seq <= 1 &&
                        s->npu && s->npu->trusted();
    for (int j = s->nlev - 1; j >= s->jf; j--) {
        bool coarsest = j == s->nlev - 1;
        f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pMe.pipe);
        f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pMe.layout, 0, 1, &s->sMe[sb][j], 0, nullptr);
        PcMe pm{};
        pm.lw = (int32_t)s->lw[j];
        pm.lh = (int32_t)s->lh[j];
        pm.gw = (int32_t)s->gw[j];
        pm.gh = (int32_t)s->gh[j];
        pm.cw = coarsest ? 1 : (int32_t)s->gw[j + 1];
        pm.ch = coarsest ? 1 : (int32_t)s->gh[j + 1];
        pm.lscale = (float)(2u << j);
        pm.mode = coarsest ? 0 : 1;
        // coarsest search must cover fast pans: >= 30% of the frame width per source frame
        pm.radius = coarsest ? std::clamp((int)ceilf(0.30f * s->ext.width / pm.lscale), 6, 14) : 8;
        pm.refine = refine;
        pm.lambda = 0.15f;
        // stats per slot: [0..3] coarsest level (scene cut), [4..7] finest level (static / NPU gate)
        pm.flags = (temporal ? 1 : 0) | (cfg.quality >= FG_Q_BALANCED ? 2 : 0) | ((coarsest || j == s->jf) ? 4 : 0) |
                   (npu_fb ? 8 : 0);
        pm.stats_base = sb * 8 + (coarsest ? 0 : 4);
        f.CmdPushConstants(cb, s->pMe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pm), &pm);
        f.CmdDispatch(cb, groups(s->gw[j], 8), groups(s->gh[j], 8), 1);
        barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSmooth.pipe);
        f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pSmooth.layout, 0, 1, &s->sSmooth[sb][j], 0,
                                nullptr);
        PcSmooth ps{(int32_t)s->gw[j], (int32_t)s->gh[j]};
        f.CmdPushConstants(cb, s->pSmooth.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ps), &ps);
        f.CmdDispatch(cb, groups(s->gw[j], 8), groups(s->gh[j], 8), 1);
        barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }
    // NPU tensor
    bool npu_job = false;
    int par = (int)(b.seq & 1);
    // once the trust check rejected the NPU for this game it is not run at all (power)
    if (s->npu_on && s->npu && s->npu->ready() && !(s->npu->calibrated() && !s->npu->trusted()) && s->thermal < 3) {
        std::lock_guard<std::mutex> lk(s->npu_mu);
        npu_job = !s->npu_busy && !s->npu_job;
    }
    // confidence gate: when the GPU search explained the previous pair almost perfectly
    // there is nothing for the NPU to correct -- skip it (power), but keep every 4th pair
    // so the feedback loop and the trust statistics stay fresh
    if (npu_job && s->cfg.npu_auto && s->cfg.engine != FG_ENGINE_NPU && s->npu->calibrated() && (b.seq & 3) != 0) {
        double raw = 0, zero = 0;
        if (pair_stats(s, a, &raw, &zero, nullptr) && raw < 0.004 && raw < zero * 0.35) {
            npu_job = false;
            s->st.npu_gated++;
        }
    }
    if (npu_job) {
        f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPack.pipe);
        f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pPack.layout, 0, 1, &s->sPack[sb][par], 0,
                                nullptr);
        // GPU flow (full-res px, game orientation) -> prior in NPU output px (tensor orientation)
        float fx = s->transpose ? (float)s->tow / s->ext.height : (float)s->tow / s->ext.width;
        float fy = s->transpose ? (float)s->toh / s->ext.width : (float)s->toh / s->ext.height;
        PcPack pp{s->tw, s->th, s->transpose ? 1 : 0, s->srgb ? 1 : 0, 1.0f / s->ext.width, 1.0f / s->ext.height, fx, fy};
        f.CmdPushConstants(cb, s->pPack.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
        f.CmdDispatch(cb, groups((uint32_t)s->tw, 16), groups((uint32_t)s->th, 8), 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        f.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    uint64_t no = sub_end(s, k, 1, &s->capSem[sb], &ws, 0, nullptr);
    s->slotUse[sa] = no;
    s->slotUse[sb] = no;
    s->finalValid[sb] = true;
    b.flow = true;
    b.flow_sub = no;
    if (npu_job) {
        std::lock_guard<std::mutex> lk(s->npu_mu);
        s->npu_job = true;
        s->npu_job_seq = b.seq;
        s->npu_job_sub = no;
        s->npu_job_par = par;
        s->npu_cv.notify_one();
    }
}

// A captured frame without a predecessor still signalled capSem: wait on it so the
// binary semaphore is unsignalled before the slot is reused.
void consume_capture(FgSwapchain *s, Frame &b) {
    VkCommandBuffer cb;
    int k = sub_begin(s, &cb);
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    uint64_t no = sub_end(s, k, 1, &s->capSem[b.slot], &ws, 0, nullptr);
    s->slotUse[b.slot] = no;
    s->finalValid[b.slot] = false;
}

void npu_worker(FgSwapchain *s) {
    pthread_setname_np(pthread_self(), "kfg-npu");
    setpriority(PRIO_PROCESS, 0, -4);
    for (;;) {
        uint64_t seq, sub;
        int par;
        {
            std::unique_lock<std::mutex> lk(s->npu_mu);
            s->npu_cv.wait(lk, [&] { return s->stop.load() || s->npu_job; });
            if (s->stop) return;
            seq = s->npu_job_seq;
            sub = s->npu_job_sub;
            par = s->npu_job_par;
            s->npu_job = false;
            s->npu_busy = true;
        }
        sub_wait(s, sub);
        sub_wait(s, s->decodeSub[par].load());  // GPU done reading nout[par]
        Buf &in = s->pack[par];
        if (!in.coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            r.memory = in.mem;
            r.size = VK_WHOLE_SIZE;
            s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
        }
        float ms = 0;
        if (!s->prior[par].coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            r.memory = s->prior[par].mem;
            r.size = VK_WHOLE_SIZE;
            s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
        }
        bool ok = s->npu->run(in.map, s->prior[par].map, s->nout[par].map, &ms);
        if (ok) {
            if (!s->npu->calibrated()) s->npu->calibrate((const uint8_t *)in.map, (const uint8_t *)s->nout[par].map);
            s->npu_done_seq[par] = seq;
            float prev = s->st.npu_ms.load();
            s->st.npu_ms = prev == 0 ? ms : prev * 0.9f + ms * 0.1f;
        }
        std::lock_guard<std::mutex> lk(s->npu_mu);
        s->npu_busy = false;
    }
}

// True when the motion pass for b has finished and found the pair (practically)
// identical: generating in-between frames would only burn GPU time and power.
// Motion-pass statistics of pair (prev, b) once its submission has finished:
// mean residual after compensation (raw) and without motion (zero). false = not ready.
bool pair_stats(FgSwapchain *s, const Frame &b, double *raw, double *zero, double *motion) {
    if (!b.flow_sub || !s->stats.map) return false;
    {
        std::lock_guard<std::mutex> lk(s->sub_mu);
        int k = (int)((b.flow_sub - 1) % K);
        if (s->subNo[k] == b.flow_sub && s->f->GetFenceStatus(s->dev, s->subFence[k]) != VK_SUCCESS) return false;
    }
    if (!s->stats.coherent) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = s->stats.mem;
        r.size = VK_WHOLE_SIZE;
        s->f->InvalidateMappedMemoryRanges(s->dev, 1, &r);
    }
    // finest-level statistics (the coarsest level cannot see slow motion); a single-level
    // pyramid has only the coarsest set
    const uint32_t *st = (const uint32_t *)s->stats.map + b.slot * 8 + (s->nlev - 1 > s->jf ? 4 : 0);
    uint32_t n = std::max<uint32_t>(st[2], 1);
    *raw = st[0] / (4096.0 * n);
    *zero = st[1] / (4096.0 * n);
    if (motion) *motion = st[3] / (16.0 * n);  // mean |vector| in full-res px
    s->last_zero = *zero;                        // diagnostics in the stats file
    s->last_motion = st[3] / (16.0 * n);
    return true;
}


// Speed continuity across real frames. Interpolating each pair linearly keeps the motion
// speed constant inside a pair and changes it abruptly at every real frame whenever the
// game's camera speeds up or slows down -- a small kick every source frame. The previous
// pair's measured motion speed gives the acceleration; the in-between times follow
//   alpha' = alpha + c * alpha * (alpha - 1),  c = (v_cur - v_prev) / (2 v_cur)
// whose speed is (v_prev + v_cur) / 2 at a and keeps rising (or falling) to b, so under a
// constant acceleration consecutive pairs join without a speed jump. Both ends stay exact
// (alpha' = 0 at a, 1 at b) and the curve is monotonic; no extra GPU work.
float accel_curve(FgSwapchain *s, const Frame &a, const Frame &b) {
    if (b.seq == s->accel_seq) return s->accel_c;
    double ra, za, ma = 0, rb, zb, mb = 0;
    float c = 0.0f;
    const bool prev_ok = a.flow && a.dts > 0 && b.dts > 0 && pair_stats(s, a, &ra, &za, &ma);
    if (!pair_stats(s, b, &rb, &zb, &mb)) return 0.0f;  // not finished yet: linear meanwhile, retry next tick
    if (prev_ok && ma > 1.5 && mb > 1.5) {
        double vp = ma / (double)a.dts, vc = mb / (double)b.dts;
        double r = std::clamp(vp / vc, 0.5, 2.0);
        c = (float)std::clamp((1.0 - r) * 0.5, -0.35, 0.35);
        if (std::fabs(c) < 0.02f) c = 0.0f;  // measurement noise: stay linear
    }
    s->accel_seq = b.seq;
    s->accel_c = c;
    return c;
}

// A pair counts as static only when nothing differs in place AND the search found no
// motion (finest level); generation pauses only after several static pairs in a row.
bool pair_static(FgSwapchain *s, const Frame &b) {
    double raw = 0, zero = 0, motion = 0;
    if (!pair_stats(s, b, &raw, &zero, &motion)) return false;
    if (b.seq != s->static_seq) {
        s->static_seq = b.seq;
        bool still = zero < 0.0015 && motion < 0.15;
        s->static_run = still ? s->static_run + 1 : 0;
    }
    return s->static_run >= 3;
}

// ------------------------------------------------------------------ present helpers
VkResult present_image(FgSwapchain *s, uint32_t idx, VkSemaphore wait, int64_t desired) {
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = wait ? 1 : 0;
    pi.pWaitSemaphores = &wait;
    pi.swapchainCount = 1;
    pi.pSwapchains = &s->sc;
    pi.pImageIndices = &idx;
    VkPresentTimeGOOGLE pt{s->present_id++, desired > 0 ? (uint64_t)(desired - s->phase_bias) : 0};
    VkPresentTimesInfoGOOGLE pti{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE};
    pti.swapchainCount = 1;
    pti.pTimes = &pt;
    if (s->dd->display_timing && s->cfg.display_timing && desired > 0) pi.pNext = &pti;
    VkResult r;
    {
        std::lock_guard<std::mutex> lk(s->sc_mu);
        std::unique_lock<std::mutex> ql(s->dd->queue_mu, std::defer_lock);
        if (s->dd->shared_queue) ql.lock();
        r = s->f->QueuePresentKHR(s->dd->queue, &pi);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR || r == VK_ERROR_DEVICE_LOST) s->result = r;
    else if (r == VK_SUBOPTIMAL_KHR && s->result.load() == VK_SUCCESS) s->result = r;
    return r;
}

VkResult present_real(FgSwapchain *s, Frame &fr, int64_t desired) {
    VkResult r;
    if (g_kfg_present_observer) g_kfg_present_observer(0, fr.seq, fr.seq, 1.0f, fr.idx, s->present_id);
    if (fr.slot >= 0) {
        r = present_image(s, fr.idx, s->presentSem[fr.idx], desired);
    } else {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = (uint32_t)fr.waits.size();
        pi.pWaitSemaphores = fr.waits.data();
        pi.swapchainCount = 1;
        pi.pSwapchains = &s->sc;
        pi.pImageIndices = &fr.idx;
        std::lock_guard<std::mutex> lk(s->sc_mu);
        std::unique_lock<std::mutex> ql(s->dd->queue_mu, std::defer_lock);
        if (s->dd->shared_queue) ql.lock();
        r = s->f->QueuePresentKHR(s->dd->queue, &pi);
        if (r < 0) s->result = r;
        else if (r == VK_SUBOPTIMAL_KHR && s->result.load() == VK_SUCCESS) s->result = r;
    }
    fr.presented = true;
    s->st.real++;
    return r;
}

// Draws the frame at time t between real frames a and b and presents it. The target is
// `canvas` (an application image we still hold: its content already lives in history)
// or, when none is pending, a freshly acquired image.
bool render_generated(FgSwapchain *s, Frame &a, Frame &b, float t, int64_t desired, Frame *canvas, bool copy = false) {
    auto &f = *s->f;
    const FgConfig &cfg = s->cfg;
    uint32_t idx = 0;
    VkSemaphore acq;
    if (canvas) {
        idx = canvas->idx;
        acq = s->presentSem[idx];  // signalled by the capture of that frame
    } else {
        acq = s->acqSem[s->acqNext];
        VkResult r;
        {
            std::lock_guard<std::mutex> lk(s->sc_mu);
            r = f.AcquireNextImageKHR(s->dev, s->sc, KFG_ACQUIRE_SLICE_NS, acq, VK_NULL_HANDLE, &idx);
        }
        if (r == VK_TIMEOUT || r == VK_NOT_READY) {
            s->st.dropped++;
            return false;
        }
        if (r < 0) {
            s->result = r;
            return false;
        }
        s->acqNext = (s->acqNext + 1) % ACQ;
    }

    VkCommandBuffer cb;
    int k = sub_begin(s, &cb, 2);
    int par = (int)(b.seq & 1);
    bool npu_valid = false;
    bool decoded_now = false;
    if (!copy && s->npu_on && s->npu && s->npu->calibrated() && s->npu->trusted() && cfg.engine != FG_ENGINE_GPU &&
        s->npu_done_seq[par].load() == b.seq) {
        npu_valid = true;
        if (s->npu_decoded_seq[par] != b.seq) {
            NpuLayout L = s->npu->layout();
            const NpuInfo &ni = s->npu->info();
            PcDec pd{};
            pd.tw = s->tow;
            pd.th = s->toh;
            pd.channels = s->tc;
            pd.transpose = s->transpose ? 1 : 0;
            pd.qscale = ni.out_scale;
            pd.qoffset = ni.out_offset;
            // tensor px -> full px, in game orientation
            pd.fx = s->transpose ? (float)s->ext.width / s->toh : (float)s->ext.width / s->tow;
            pd.fy = s->transpose ? (float)s->ext.height / s->tow : (float)s->ext.height / s->toh;
            for (int i = 0; i < 4; i++) {
                pd.ch[i] = L.ch[i];
                pd.sgn[i] = L.sgn[i];
            }
            pd.kind = L.kind;
            pd.mask_ch = L.mask_ch;
            pd.mask_pol = L.mask_pol;
            pd.bias = L.bias;
            // previous frames may still sample npuFlow[par] / the search npuFb (write-after-read)
            barrier_compute(s, cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDec.pipe);
            f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pDec.layout, 0, 1, &s->sDec[par], 0,
                                    nullptr);
            f.CmdPushConstants(cb, s->pDec.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pd), &pd);
            f.CmdDispatch(cb, groups((uint32_t)s->tow, 16), groups((uint32_t)s->toh, 8), 1);
            s->npu_decoded_seq[par] = b.seq;
            s->npu_fb_seq = b.seq;
            decoded_now = true;
            s->st.npu_used++;
        }
    } else if (!copy && s->npu_on && s->npu && s->npu->trusted()) {
        s->st.npu_late++;
    }
    barrier_compute(s, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rbi.renderPass = s->rp;
    rbi.framebuffer = s->fb[idx];
    rbi.renderArea = {{0, 0}, s->ext};
    f.CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0, 0, (float)s->ext.width, (float)s->ext.height, 0, 1};
    VkRect2D sc{{0, 0}, s->ext};
    f.CmdSetViewport(cb, 0, 1, &vp);
    f.CmdSetScissor(cb, 0, 1, &sc);
    f.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pWarp.pipe);
    f.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pWarp.layout, 0, 1, &s->sWarp[b.slot][par], 0,
                            nullptr);
    PcWarp pw{};
    pw.isx = 1.0f / s->ext.width;
    pw.isy = 1.0f / s->ext.height;
    pw.t = t;
    int flags = 0;
    bool gpu = !(cfg.engine == FG_ENGINE_NPU && npu_valid);
    if (gpu) flags |= 1;
    if (npu_valid) flags |= 2;
    if (cfg.hud_protect) flags |= 4;
    if (cfg.scene_cut) flags |= 8;
    if (cfg.quality >= FG_Q_BALANCED && s->thermal < 3) flags |= 16;
    if (cfg.hud_protect) flags |= 512;  // three-frame static overlay lock
    if (cfg.stable_select && cfg.quality >= FG_Q_BALANCED) flags |= 1024;  // temporally stable selection
#ifdef KAMIFG_HOST_TEST
    static const bool no_stable = getenv("KAMIFG_TEST_NOSTABLE") != nullptr;
    if (no_stable) flags &= ~1024;
#endif
    if (cfg.quality >= FG_Q_QUALITY && s->thermal < 2) flags |= 32;
    if (cfg.quality >= FG_Q_ULTRA && s->thermal < 2) flags |= 64;
    if (cfg.hdr && s->hdr_on == 1) {
        flags |= 128;
        double lw = cfg.hdr_panel > 100 ? cfg.hdr_panel : 1000.0;
        pw.hdr_lw = (float)lw;
        pw.hdr_white = (float)std::clamp((double)cfg.hdr_white, 50.0, lw);
        // screen recording: the system's recorder turns HDR into SDR with a fixed curve that puts
        // SDR white at the format's nominal peak (1000 nits for HLG) -- whatever the game says. While
        // it records, SDR white moves up toward that peak so the video keeps the game's colours
        // (the screen is brighter meanwhile).
        if (g_kfg_recording.load() && cfg.hdr_rec > 0) {
            const double target = std::min(1000.0, lw);
            pw.hdr_white = (float)(pw.hdr_white + (target - pw.hdr_white) * std::clamp(cfg.hdr_rec / 100.0, 0.0, 1.0));
        }
        pw.hdr_peak = (float)std::clamp((double)cfg.hdr_peak, (double)pw.hdr_white, lw);
        pw.hdr_boost = (float)std::clamp(cfg.hdr_boost / 100.0, 0.0, 1.0);
        pw.hdr_gamma = cfg.hdr_gamma <= 0 ? 0.0f : (float)std::clamp(cfg.hdr_gamma / 100.0, 1.5, 3.0);
        pw.hdr_contrast = (float)std::clamp(cfg.hdr_contrast / 100.0, 0.5, 1.5);
        pw.hdr_sat = (float)std::clamp(cfg.hdr_sat / 100.0, 0.5, 1.5);
        pw.hdr_tf = cfg.hdr_tf ? 1 : 0;
    }
    if (s->srgb) flags |= 256;
    flags |= s->ao_flags;
    if (copy) flags = 2048 | (flags & (128 | 256 | 4096 | 8192 | 16384));
    pw.flags = flags;
    pw.gw = (int32_t)s->gw[s->jf];
    pw.gh = (int32_t)s->gh[s->jf];
    pw.stats_base = b.slot * 8;
    pw.occl = cfg.quality >= FG_Q_QUALITY ? 3.0f : 2.0f;
    f.CmdPushConstants(cb, s->pWarp.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pw), &pw);
    f.CmdDraw(cb, 3, 1, 0, 0);
    f.CmdEndRenderPass(cb);
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    uint64_t no = sub_end(s, k, 1, &acq, &ws, 1, &s->renderSem[idx]);
    if (canvas) canvas->presented = true;  // the application image is released by this present
    s->slotUse[a.slot] = std::max(s->slotUse[a.slot].load(), no);
    s->slotUse[b.slot] = std::max(s->slotUse[b.slot].load(), no);
    if (decoded_now) s->decodeSub[par] = no;
    if (g_kfg_present_observer) g_kfg_present_observer(t >= 0.9999f ? 0 : 1, t >= 0.9999f ? b.seq : a.seq, b.seq, t, idx, s->present_id);
    present_image(s, idx, s->renderSem[idx], desired);
    // one display frame: it shows real content (t = 1) or a generated one, never both
    if (t >= 0.9999f) s->st.real++;
    else s->st.gen++;
    return true;
}

// ------------------------------------------------------------------ stats / ADPF
void write_stats(FgSwapchain *s, int64_t now) {
    if (!s->cfg.stats || s->stats_path.empty()) return;
    if (now - s->stats_t < 500000000LL) return;
    double dt = (now - s->stats_t) / 1e9;
    uint32_t real = s->st.real.load(), gen = s->st.gen.load();
    float out_fps = (float)((real - s->stats_real + gen - s->stats_gen) / dt);
    s->st.out_fps = out_fps;
    s->stats_real = real;
    s->stats_gen = gen;
    s->stats_t = now;
    char buf[512];
    int n = snprintf(buf, sizeof(buf),
                     "state=%d\nsrc_fps=%.1f\nout_fps=%.1f\nreal=%u\ngen=%u\ndropped=%u\nstarved=%u\nnpu=%s\n"
                     "npu_ms=%.2f\nnpu_used=%u\nnpu_late=%u\nengine=%d\nmode=%d\nsize=%ux%u\nrefresh=%.1f\n"
                     "gpu_flow_ms=%.2f\ngpu_gen_ms=%.2f\nthermal=%d\nstatic_skips=%u\nnpu_gated=%u\npair_zero=%.5f\npair_motion=%.3f\nreleased=%u\nhistory=%zu\npresent_paths=%u/%u/%u/%u/%u\nlight_ms=%.2f\nlight_reuse=%u\nlight_sun=%.2f\nlight_rain=%.4f\nlight_wet=%.2f\nlight_src=%s\nlight_dir=%.2f,%.2f,%.2f@%.2f\ngpu_light_ms=%.2f\n",
                     s->st.state.load(), s->st.src_fps.load(), out_fps, real, gen, s->st.dropped.load(),
                     s->st.starved.load(),
                     !s->npu_on                                    ? "off"
                     : !s->npu || s->npu->failed()                 ? "failed"
                     : !s->npu->ready()                            ? "loading"
                     : !s->npu->calibrated()                       ? "calibrating"
                     : s->npu->trusted()                           ? "active"
                                                                   : "untrusted",
                     s->st.npu_ms.load(), s->st.npu_used.load(), s->st.npu_late.load(), s->cfg.engine, s->cfg.mode,
                     s->ext.width, s->ext.height, s->refresh ? 1e9 / s->refresh : 0.0,
                     s->st.gpu_flow_ms.load(), s->st.gpu_gen_ms.load(), s->thermal, s->st.static_skips.load(), s->st.npu_gated.load(), s->last_zero, s->last_motion, s->st.released.load(), s->frames.size(), g_kfg_present_paths[0].load(),
                     g_kfg_present_paths[1].load(), g_kfg_present_paths[2].load(), g_kfg_present_paths[3].load(),
                     g_kfg_present_paths[4].load(), s->light_ms.load(), s->st.light_reuse.load(), s->sun_ema[2], s->rain, s->wet, s->light_src.load() ? "game" : "npu",
                     s->ldir_ema[0], s->ldir_ema[1], s->ldir_ema[2], s->ldir_ema[3], s->st.gpu_light_ms.load());
    std::string tmp = s->stats_path + ".tmp";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd >= 0) {
        if (write(fd, buf, (size_t)n) == n) rename(tmp.c_str(), s->stats_path.c_str());
        close(fd);
    }
}

typedef void *(*PFN_getManager)();
typedef void *(*PFN_createSession)(void *, const int32_t *, size_t, int64_t);
typedef int (*PFN_updateTarget)(void *, int64_t);
typedef int (*PFN_report)(void *, int64_t);
PFN_getManager p_getManager;
PFN_createSession p_createSession;
PFN_updateTarget p_updateTarget;
PFN_report p_report;

void adpf_init(FgSwapchain *s, int64_t target) {
    void *h = dlopen("libandroid.so", RTLD_NOW);
    if (!h) return;
    p_getManager = (PFN_getManager)dlsym(h, "APerformanceHint_getManager");
    p_createSession = (PFN_createSession)dlsym(h, "APerformanceHint_createSession");
    p_updateTarget = (PFN_updateTarget)dlsym(h, "APerformanceHint_updateTargetWorkDuration");
    p_report = (PFN_report)dlsym(h, "APerformanceHint_reportActualWorkDuration");
    if (!p_getManager || !p_createSession) return;
    void *m = p_getManager();
    if (!m) return;
    int32_t tid = gettid();
    s->hint = p_createSession(m, &tid, 1, target);
}

// ------------------------------------------------------------------ pacer
// Ask the compositor for the output rate. ALWAYS change strategy: switch the panel even
// when that is not seamless (otherwise LTPO / idle policies may keep it at 60 Hz).
// HDR mode: the output pass encodes HLG (BT.2020) and the window is tagged with that
// dataspace, so the panel switches to HDR and its headroom lights up the highlights.
// libandroid handle for optional platform APIs (dlsym(RTLD_DEFAULT) does not see it from
// our linker namespace inside some game processes)
void *libandroid() {
    static void *h = [] {
        void *x = dlopen("libandroid.so", RTLD_NOW | RTLD_NOLOAD);
        return x ? x : dlopen("libandroid.so", RTLD_NOW);
    }();
    return h ? h : RTLD_DEFAULT;
}

// The swapchain that currently owns each window's dataspace. A game that recreates its
// swapchain destroys the old one after creating the new: the old one must neither switch the
// window back to SDR nor hand its HDR dataspace to the new one as the "original" value.
static std::mutex g_win_mu;
static std::vector<std::pair<ANativeWindow *, FgSwapchain *>> g_win_owner;

// HDR metadata (mastering display + content light levels) on the window, the way the platform's
// Vulkan loader implements vkSetHdrMetadataEXT: ANativeWindow::perform with
// NATIVE_WINDOW_SET_BUFFERS_SMPTE2086_METADATA (32) / _CTA861_3_METADATA (33). Without it the
// compositor assumes a 1000-nit master when it converts the picture to SDR (screen recording),
// and the recording came out far darker than the game looks. The window layout below is the
// platform's (system/window.h); it is checked first by setting the dataspace the same way and
// reading it back through the public API.
namespace {
struct NwBase { int magic, version; void *reserved[4]; void (*incRef)(void *); void (*decRef)(void *); };
struct NwWindow {
    NwBase common;
    const uint32_t flags;
    const int minSwapInterval, maxSwapInterval;
    const float xdpi, ydpi;
    intptr_t oem[4];
    int (*setSwapInterval)(NwWindow *, int);
    void *dequeueBuffer_DEPRECATED, *lockBuffer_DEPRECATED, *queueBuffer_DEPRECATED;
    int (*query)(const NwWindow *, int, int *);
    int (*perform)(NwWindow *, int, ...);
};
struct XyColor { float x, y; };
struct Smpte2086 { XyColor r, g, b, white; float maxLum, minLum; };
struct Cta8613 { float maxCll, maxFall; };
}  // namespace

static void hdr_metadata(FgSwapchain *s, bool on) {
    NwWindow *w = (NwWindow *)s->win;
    if (!w || w->common.magic != (('_' << 24) | ('w' << 16) | ('n' << 8) | 'd') || !w->perform) {
        LOGW("fg: HDR metadata: unknown window layout");
        return;
    }
    static int verified = -1;  // the op numbering, checked once
    if (verified < 0) {
        const int32_t was = ANativeWindow_getBuffersDataSpace(s->win);
        const int32_t probe = (6 << 16) | (8 << 22);  // BT2020 HLG
        int rc = w->perform(w, 19 /* SET_BUFFERS_DATASPACE */, probe);
        verified = rc == 0 && ANativeWindow_getBuffersDataSpace(s->win) == probe ? 1 : 0;
        ANativeWindow_setBuffersDataSpace(s->win, was);
        LOGI("fg: HDR metadata path %s", verified ? "verified" : "not available");
    }
    if (!verified) return;
    Smpte2086 m{{0.708f, 0.292f}, {0.170f, 0.797f}, {0.131f, 0.046f}, {0.3127f, 0.3290f},
                (float)std::max(s->cfg.hdr_peak, 400), 0.0005f};
    // content light: the brightest highlight is the peak; the frame average sits near SDR white
    Cta8613 c{(float)std::max(s->cfg.hdr_peak, s->cfg.hdr_white), (float)s->cfg.hdr_white};
    int r1 = 0, r2 = 0;
    if (on) {
        r1 = w->perform(w, 32 /* SET_BUFFERS_SMPTE2086_METADATA */, &m);
        r2 = w->perform(w, 33 /* SET_BUFFERS_CTA861_3_METADATA */, &c);
    } else {
        r1 = w->perform(w, 32, (const Smpte2086 *)nullptr);
        r2 = w->perform(w, 33, (const Cta8613 *)nullptr);
    }
    LOGI("fg: HDR metadata %s (max %.0f nits, CLL %.0f FALL %.0f, rc %d/%d)", on ? "set" : "cleared", m.maxLum, c.maxCll,
         c.maxFall, r1, r2);
}

void hdr_set(FgSwapchain *s, bool on) {
    if ((int)on == s->hdr_on) return;
    if (!s->win) {
        if (on) LOGW("fg: HDR requested but the game's window is unknown");
        s->hdr_on = on ? -2 : 0;  // -2: failed, do not retry or convert
        return;
    }
    // called directly (libnativewindow, API 28+): a dlsym(RTLD_DEFAULT) lookup fails in game
    // processes where our library sits in a separate linker namespace, and HDR then silently
    // did nothing
    if (s->ds_orig < 0) s->ds_orig = std::max(ANativeWindow_getBuffersDataSpace(s->win), 0);
    auto setDs = ANativeWindow_setBuffersDataSpace;
    // STANDARD_BT2020 | TRANSFER_HLG (8) or TRANSFER_ST2084 (7), range unspecified. With
    // RANGE_FULL the panel is right, but the compositor's GPU path (screenshots, screen
    // recording) decodes the buffer with swapped/shifted colours; without it both are right.
    const int32_t ds = s->cfg.hdr_ds ? s->cfg.hdr_ds : (6 << 16) | ((s->cfg.hdr_tf ? 7 : 8) << 22);
    int32_t r = setDs(s->win, on ? ds : s->ds_orig);
    if (s->cfg.hdr_meta) hdr_metadata(s, on && r == 0);
    LOGI("fg: HDR output %s (%s, dataspace 0x%x, rc %d)", on ? "on" : "off", s->cfg.hdr_tf ? "PQ" : "HLG",
         on ? ds : s->ds_orig, r);
    s->hdr_on = on ? (r == 0 ? 1 : -2) : 0;  // a refused dataspace must not get converted pixels
}

// Live HDR tuning from the in-game panel: the app (root) writes
//   debug.kamifg.hdr_pkg = <package>,  debug.kamifg.hdr = "on peak white boost gamma contrast sat"
// and every running game polls the property serial (cheap, no IPC). A value present before
// this swapchain started is ignored: the saved per-app settings stay authoritative.
// screen recording running (debug.kamifg.rec = 1, set by the app while a virtual display exists)
std::atomic<bool> g_kfg_recording{false};
void rec_live() {
    static const prop_info *pi = nullptr;
    static int64_t next_find = 0;
    static uint32_t last = 0;
    if (!pi) {
        const int64_t t = now_ns();
        if (t < next_find) return;
        next_find = t + 1000000000LL;
        pi = __system_property_find("debug.kamifg.rec");
        if (!pi) return;
    }
    uint32_t serial = __system_property_serial(pi);
    if (serial == last) return;
    last = serial;
    char val[PROP_VALUE_MAX] = {};
    __system_property_read_callback(pi, [](void *c, const char *, const char *v, uint32_t) {
        strncpy((char *)c, v, PROP_VALUE_MAX - 1); }, val);
    const bool on = val[0] == '1';
    if (on != g_kfg_recording.load()) LOGI("fg: screen recording %s", on ? "started (HDR recording compensation)" : "stopped");
    g_kfg_recording = on;
}

void hdr_live(FgSwapchain *s) {
    static const prop_info *pi = nullptr;
    static const prop_info *pk = nullptr;
    static int64_t next_find = 0;
    if (!pi) {
        const int64_t t = now_ns();
        if (t < next_find) return;
        next_find = t + 1000000000LL;
        pi = __system_property_find("debug.kamifg.hdr");
    }
    if (!pi) {
        s->hdr_live_seen = true;  // created later = new value
        return;
    }
    uint32_t serial = __system_property_serial(pi);
    if (!s->hdr_live_seen) {
        s->hdr_live_seen = true;
        s->hdr_live_serial = serial;
        return;
    }
    if (serial == s->hdr_live_serial) return;
    s->hdr_live_serial = serial;
    if (!pk) pk = __system_property_find("debug.kamifg.hdr_pkg");
    char pkg[PROP_VALUE_MAX] = {}, val[PROP_VALUE_MAX] = {};
    if (!pk) return;
    __system_property_read_callback(pk, [](void *c, const char *, const char *v, uint32_t) {
        strncpy((char *)c, v, PROP_VALUE_MAX - 1); }, pkg);
    if (strcmp(pkg, s->cfg.package) != 0) return;
    __system_property_read_callback(pi, [](void *c, const char *, const char *v, uint32_t) {
        strncpy((char *)c, v, PROP_VALUE_MAX - 1); }, val);
    int on, peak, white, boost, gamma, contrast, sat;
    if (sscanf(val, "%d %d %d %d %d %d %d", &on, &peak, &white, &boost, &gamma, &contrast, &sat) != 7) return;
    FgConfig &c = s->cfg;
    c.hdr = on ? 1 : 0;
    c.hdr_peak = std::clamp(peak, 100, 10000);
    c.hdr_white = std::clamp(white, 50, 2000);
    c.hdr_boost = std::clamp(boost, 0, 100);
    c.hdr_gamma = gamma <= 0 ? 0 : std::clamp(gamma, 150, 300);
    c.hdr_contrast = std::clamp(contrast, 50, 150);
    c.hdr_sat = std::clamp(sat, 50, 150);
    LOGI("fg: HDR live %s peak %d white %d boost %d gamma %d contrast %d sat %d", c.hdr ? "on" : "off", c.hdr_peak,
         c.hdr_white, c.hdr_boost, c.hdr_gamma, c.hdr_contrast, c.hdr_sat);
}

// in-game lighting switches (HUD panel): debug.kamifg.light = "<pkg> on ao refl bloom rays"
void light_live(FgSwapchain *s) {
    static const prop_info *pi = nullptr;
    static int64_t next_find = 0;
    if (!pi) {
        const int64_t t = now_ns();
        if (t < next_find) return;
        next_find = t + 1000000000LL;
        pi = __system_property_find("debug.kamifg.light");
        if (!pi) { s->light_live_seen = true; return; }
    }
    uint32_t serial = __system_property_serial(pi);
    if (!s->light_live_seen) { s->light_live_seen = true; s->light_live_serial = serial; return; }
    if (serial == s->light_live_serial) return;
    s->light_live_serial = serial;
    char val[PROP_VALUE_MAX] = {}, pkg[PROP_VALUE_MAX] = {};
    __system_property_read_callback(pi, [](void *c, const char *, const char *v, uint32_t) {
        strncpy((char *)c, v, PROP_VALUE_MAX - 1); }, val);
    int on, ao, refl, bloom, rays, sa = -1, sr = -1, sb = -1, sg = -1, sx = -1;
    if (sscanf(val, "%91s %d %d %d %d %d %d %d %d %d %d", pkg, &on, &ao, &refl, &bloom, &rays, &sa, &sr, &sb, &sg, &sx) < 6) return;
    if (strcmp(pkg, s->cfg.package) != 0) return;
    FgConfig &c = s->cfg;
    c.light = on != 0; c.light_ao_on = ao != 0; c.light_refl_on = refl != 0; c.light_bloom_on = bloom != 0;
    c.light_rays_on = rays != 0;
    if (sa >= 0) c.light_ao = std::clamp(sa, 0, 200);  // strengths (%), live from the HUD panel
    if (sr >= 0) c.light_refl = std::clamp(sr, 0, 200);
    if (sb >= 0) c.light_bloom = std::clamp(sb, 0, 200);
    if (sg >= 0) c.light_rays = std::clamp(sg, 0, 200);
    if (sx >= 0) c.light_bounce = std::clamp(sx, 0, 200);
    LOGI("fg: lighting live %s (ao %d refl %d bloom %d rays %d)", c.light ? "on" : "off", ao, refl, bloom, rays);
}

void vote_frame_rate(FgSwapchain *s) {
    if (!s->win || !s->cfg.frame_rate_vote) return;
    float rate = s->cfg.mode == FG_MODE_TARGET ? (float)s->cfg.target_fps : 0.0f;
    if (s->cfg.mode == FG_MODE_AUTO || s->cfg.mode == FG_MODE_MULTIPLIER) rate = 0.0f;  // panel max
    if (rate <= 0) return;
    // direct call (API 31), same reason as hdr_set
    int32_t r = ANativeWindow_setFrameRateWithChangeStrategy(s->win, rate, 1 /* FIXED_SOURCE */, 1 /* ALWAYS */);
    if (r) r = ANativeWindow_setFrameRate(s->win, rate, 1);
    static bool logged = false;
    if (!logged || r) LOGI("fg: frame rate vote %.0f Hz (rc %d)", rate, r);
    logged = true;
}

// The panel rate can change at any time (LTPO, a loading screen at 60 Hz, our own vote
// taking effect): re-read it instead of trusting the value seen at swapchain creation.
void refresh_update(FgSwapchain *s) {
    if (!s->dd->display_timing || !s->f->GetRefreshCycleDurationGOOGLE) return;
    VkRefreshCycleDurationGOOGLE rc{};
    VkResult r;
    {
        std::lock_guard<std::mutex> lk(s->sc_mu);
        r = s->f->GetRefreshCycleDurationGOOGLE(s->dev, s->sc, &rc);
    }
    // measured periods jitter by a few microseconds: only a real mode change counts
    if (r == VK_SUCCESS && rc.refreshDuration > 2000000 &&
        std::llabs((int64_t)rc.refreshDuration - s->refresh) * 200 > std::max<int64_t>(s->refresh, 1)) {
        LOGI("fg: display refresh %.1f -> %.1f Hz", s->refresh ? 1e9 / s->refresh : 0.0, 1e9 / rc.refreshDuration);
        s->refresh = (int64_t)rc.refreshDuration;
    }
}

// Thermal adaptation (AThermal, API 30): back off before the SoC throttles the game.
//   0-1 normal   2 (MODERATE) NPU efficient profile   >=3 (SEVERE) NPU off, light GPU
int thermal_status() {
    typedef void *(*PFN_acq)();
    typedef int (*PFN_get)(void *);
    static PFN_acq acq = (PFN_acq)dlsym(libandroid(), "AThermal_acquireManager");
    static PFN_get get = (PFN_get)dlsym(libandroid(), "AThermal_getCurrentThermalStatus");
    static void *mgr = acq ? acq() : nullptr;
    return (mgr && get) ? get(mgr) : 0;
}

void thermal_update(FgSwapchain *s) {
    int t = thermal_status();
    if (t == s->thermal) return;
    LOGI("fg: thermal status %d -> %d", s->thermal, t);
    s->thermal = t;
    if (s->npu && s->npu->ready()) s->npu->set_perf(t >= 2 ? FG_NPU_EFFICIENT : s->cfg.npu_perf);
}

// How long before its display time a frame is rendered and queued. With explicit
// presentation times the compositor holds it until then, so rendering one vsync ahead
// absorbs GPU contention with the game's own (much heavier) frames; without them the
// frame is shown at the next vsync, so it is submitted just in time.
int64_t submit_lead(FgSwapchain *s) {
    if (s->dd->display_timing && s->cfg.display_timing && s->refresh)
        return std::clamp<int64_t>(s->refresh, 4000000, 12000000);
    return 1500000;
}

int64_t output_period(FgSwapchain *s) {
    const FgConfig &c = s->cfg;
    int64_t O;
    if (c.mode == FG_MODE_AUTO) O = s->refresh ? s->refresh : 1000000000LL / std::max(c.target_fps, 30);
    else if (c.mode == FG_MODE_MULTIPLIER) O = s->D > 0 ? s->D / std::max(c.multiplier, 2) : 1000000000LL / 120;
    else O = 1000000000LL / std::max(c.target_fps, 30);
    if (s->refresh) {
        // only integer multiples of the refresh period are displayed evenly: pick the
        // closest one (ties -> the faster rate), e.g. 90 fps on a 120 Hz panel -> 120
        if (O < s->refresh) O = s->refresh;
        double m = (double)O / s->refresh;
        double r = std::max(1.0, floor(m + 0.5 - 1e-9));
        O = (int64_t)(r * s->refresh);
    }
    if (s->D > 0) {
        int64_t minO = s->D / (c.max_gen + 1);
        if (O < minO) O = minO;
    }
    return O;
}

void ingest(FgSwapchain *s, Frame &fr) {
    if (s->last_t_app) {
        int64_t dt = fr.t_app - s->last_t_app;
        if (dt > 250000000LL) {
            // long stall (loading screen etc.): restart the timeline
            s->D = 0;
            s->last_t_s = 0;
        } else if (dt > 500000) {
            if (!s->D) s->D = dt;
            else s->D = s->D + (std::min(dt, s->D * 2) - s->D) * 15 / 100;
        }
    }
    s->last_t_app = fr.t_app;
    if (!s->last_t_s || !s->D) {
        fr.t_s = fr.t_app;
    } else {
        int64_t pred = s->last_t_s + s->D;
        // games sample their simulation clock once per frame, so the present time tracks
        // the content time closely: follow it, only damping CPU timing noise
        const int gain = s->cfg.ts_gain;
        int64_t ts = pred + (fr.t_app - pred) * gain / 100;
        ts = std::max(ts, fr.t_app - s->D / 2);
        ts = std::min<int64_t>(ts, fr.t_app + 2000000LL);
        ts = std::max(ts, s->last_t_s + s->D / 4);
        fr.t_s = ts;
    }
    fr.dts = s->last_t_s && fr.t_s > s->last_t_s ? fr.t_s - s->last_t_s : 0;
    s->last_t_s = fr.t_s;
    if (s->D) s->st.src_fps = (float)(1e9 / (double)s->D);
}

void pacer_main(FgSwapchain *s) {
    pthread_setname_np(pthread_self(), "kfg-pacer");
    setpriority(PRIO_PROCESS, 0, -10);
    const FgConfig &cfg = s->cfg;
    int64_t T = 0;  // next output tick
    int64_t O = 1000000000LL / 120;
    int phase_n = 0;
    adpf_init(s, O);
    s->stats_t = now_ns();

    while (!s->stop) {
        // ---- wait for input or the next tick
        {
            std::unique_lock<std::mutex> lk(s->in_mu);
            if (s->fg_mode && T) {
                int64_t wake = T - submit_lead(s);
                while (!s->stop && s->incoming.empty() && now_ns() < wake) {
                    int64_t rem = wake - now_ns();
                    s->in_cv.wait_for(lk, std::chrono::nanoseconds(std::max<int64_t>(rem, 0)));
                }
            } else {
                s->in_cv.wait_for(lk, std::chrono::milliseconds(50),
                                  [&] { return s->stop.load() || !s->incoming.empty(); });
            }
            while (!s->incoming.empty()) {
                s->frames.push_back(std::move(s->incoming.front()));
                s->incoming.pop_front();
                Frame &fr = s->frames.back();
                ingest(s, fr);
                // flow for (previous captured, this)
                if (fr.slot >= 0) {
                    lk.unlock();
                    Frame *pv = s->frames.size() >= 2 ? &s->frames[s->frames.size() - 2] : nullptr;
                    // HDR without generation: only the conversion runs, no motion search
                    const bool flow_needed = s->fg_mode || s->want_since || !(s->cfg.hdr || (s->light && s->cfg.light));
                    if (flow_needed && pv && pv->slot >= 0 && pv->seq + 1 == fr.seq) submit_flow(s, *pv, fr);
                    else consume_capture(s, fr);
                    if (s->light && s->cfg.light) light_pack(s, fr);
                    lk.lock();
                }
            }
        }
        if (s->stop) break;
        s->oldest_needed = s->frames.empty() ? 0 : s->frames.front().seq;
        int64_t now = now_ns();
        int64_t t0 = now;

        // lazy NPU resource creation
        if (s->npu_on && s->npu && s->npu->ready() && !s->pack[0].buf) {
            if (!setup_npu(s)) {
                LOGW("fg: NPU resources failed, GPU only");
                s->npu_on = false;
            }
        }
        if (s->npu_on && s->npu && s->npu->failed()) s->npu_on = false;
        if (cfg.light && !s->light && s->npu) s->npu->request_depth();
        if (cfg.light && !s->light && !s->light_failed && s->npu && s->npu->depth_ready()) {
            if (!setup_light(s)) {
                LOGW("fg: neural lighting resources failed");
                s->light_failed = true;
            }
        }

        // ---- display rate: re-read twice a second, re-vote when generation starts
        if (now - s->refresh_t > 500000000LL) {
            s->refresh_t = now;
            refresh_update(s);
            if ((s->refresh_t / 500000000LL) % 4 == 0) thermal_update(s);
        }

        hdr_live(s);  // in-game HDR panel (one atomic read per loop when unchanged)
        rec_live();
        light_live(s);
        if (s->npu) s->npu->maybe_recheck();

        // ---- mode decision (hysteresis)
        O = output_period(s);
        double src = s->D ? 1e9 / s->D : 0;
        double out = 1e9 / O;
        bool want;
        const bool hard_off = s->result.load() < 0 || !s->D || now - s->last_t_app > 250000000LL;
        if (hard_off) want = false;
        else if (cfg.min_source_fps && src < cfg.min_source_fps) want = false;
        else if (cfg.passthrough_above) want = s->fg_mode ? src < out * 0.97 : src < out * 0.9;
        else want = src < out * 0.995;
        if (cfg.mode == FG_MODE_MULTIPLIER && s->D && now - s->last_t_app <= 250000000LL) want = s->result.load() >= 0;
        if (!cfg.interp) want = false;  // interpolation off: HDR / lighting still apply to every real frame
        // HDR is independent of generation: switched on once and kept for the swapchain's
        // life; while nothing is generated every real frame passes the conversion alone
        if (cfg.hdr && (s->hdr_on == -1 || s->hdr_on == 0) && s->result.load() >= 0) hdr_set(s, true);
        else if (!cfg.hdr && s->hdr_on == 1) hdr_set(s, false);  // switched off live
        const bool hdr_conv = cfg.hdr && s->hdr_on == 1;
        const bool lit = s->light && cfg.light;
        s->capture_on = want || s->fg_mode || hdr_conv || lit;
        // time hysteresis: a source rate hovering around the target must not flip the mode
        // every frame (each flip is a visible hitch); only a stalled/failed game switches at once
        if (want != s->fg_mode && !hard_off) {
            if (!s->want_since) s->want_since = now;
            const int64_t hold = want ? 250000000LL : 400000000LL;
            if (now - s->want_since < hold) want = s->fg_mode;
        } else {
            s->want_since = 0;
        }
        if (want != s->fg_mode) {
            s->want_since = 0;
            s->fg_mode = want;
            s->lag = 0;
            T = 0;
            LOGI("fg: %s (src %.1f fps -> out %.1f fps)", want ? "generating" : "passthrough", src, out);
            if (want) vote_frame_rate(s);
        }
        s->st.state = s->fg_mode ? 2 : 1;

        if (!s->fg_mode) {
            // passthrough: present everything immediately, keep only the last frame
            // (HDR: converted on its own application image first)
            for (Frame &fr : s->frames)
                if (!fr.presented) {
                    // neural lighting: the frame waits for its own AO (input latency, no display lag)
                    s->ao_flags = s->light ? light_flags(s, nullptr, fr, 40000000LL) : 0;
                    if (!((hdr_conv || s->ao_flags) && fr.slot >= 0 &&
                          render_generated(s, fr, fr, 1.0f, 0, &fr, true)))
                        present_real(s, fr, 0);
                }
            while (s->frames.size() > 1) s->frames.pop_front();
            s->oldest_needed = s->frames.empty() ? 0 : s->frames.front().seq;
            write_stats(s, now);
            continue;
        }

        // ---- generation tick
        if (!T) T = now + submit_lead(s) + O / 2;
        const int64_t lead = submit_lead(s);
        if (now < T - lead) continue;  // woke up for new input; tick not due yet
        // tau must not pass a frame before it has been captured, and the frame for tick T
        // is rendered `lead` ahead of T
        int64_t L = s->D + cfg.latency_margin_us * 1000LL + s->extra_margin + lead + 500000LL;
        // elastic timeline: after a source hitch the content clock does not jump to catch up;
        // it runs slightly fast (1 + 1/4) until the lag is gone, so a hitch looks like a short
        // ease instead of a freeze followed by a skip
        if (s->lag > 0) s->lag -= std::min<int64_t>(s->lag, s->cfg.elastic ? O / 4 : s->lag);
        int64_t tau = T - L - s->lag;

        // Every tick shows the content at time tau, whatever the source cadence. Real
        // frames are not shown "as is" at the tick after they arrive (that would display
        // stale content and judder whenever src/target is not an integer ratio); their
        // pixels come from the history copy (t == 1 reproduces b exactly) and the
        // application images serve as canvases, which releases them in order.
        for (Frame &fr : s->frames)
            if (!fr.presented && fr.slot < 0) present_real(s, fr, T);  // uncaptured: as is
        size_t ib = 0;
        while (ib < s->frames.size() && s->frames[ib].t_s <= tau) ib++;
        uint64_t newest = s->frames.empty() ? 0 : s->frames.back().seq;
        Frame *a = ib > 0 ? &s->frames[ib - 1] : nullptr;
        Frame *b = ib < s->frames.size() ? &s->frames[ib] : nullptr;
        if (a && !b && ib >= 2) {
            // tau passed the newest frame: the next one is late. Show the newest real
            // content once (t = 1 of the last pair), then hold and widen the margin.
            Frame *p = &s->frames[ib - 2];
            if (!a->shown && p->slot >= 0 && a->slot >= 0 && a->flow && p->seq + 1 == a->seq) {
                b = a;
                a = p;
            } else {
                s->st.starved++;
                s->stable_ticks = 0;
                if (s->extra_margin < 8000000) s->extra_margin += 500000;
                // hold the content clock at the newest frame: resume from here, not ahead of it
                if (s->cfg.elastic && tau > a->t_s) s->lag = std::min<int64_t>(s->lag + (tau - a->t_s), std::min<int64_t>(2 * s->D, 100000000LL));
                a = b = nullptr;
            }
        }
        if (a && b && a->slot >= 0 && b->slot >= 0 && b->flow && a->seq + 1 == b->seq && b->t_s > a->t_s &&
            newest - a->seq <= (uint64_t)(S - 2)) {
            float alpha = (float)std::clamp((double)(tau - a->t_s) / (double)(b->t_s - a->t_s), 0.0, 1.0);
            if (cfg.accel && alpha > 0.0f && alpha < 1.0f) {
                const float c = accel_curve(s, *a, *b);
                alpha = std::clamp(alpha + c * alpha * (alpha - 1.0f), 0.0f, 1.0f);
            }
            bool older_pending = false;  // keep presentation order: canvases go first
            for (Frame &fr : s->frames) {
                if (&fr == b) break;
                if (!fr.presented) older_pending = true;
            }
            if (!older_pending && !cfg.hdr && !lit && pair_static(s, *b)) {
                // nothing moves: show the real frame when its time comes, render nothing between
                if (alpha >= 0.97f && !b->presented) {
                    present_real(s, *b, T);
                    b->shown = true;
                }
                s->st.static_skips++;
                goto tick_done;
            }
            Frame *canvas = nullptr;
            for (Frame &fr : s->frames)
                if (!fr.presented && fr.slot >= 0) {
                    canvas = &fr;
                    break;
                }
            s->ao_flags = s->light ? light_flags(s, a, *b, 12000000LL) : 0;
            if (render_generated(s, *a, *b, alpha, T, canvas) && alpha >= 0.9999f) b->shown = true;
            if (s->stable_ticks++ > 240 && s->extra_margin > 0) {
                s->extra_margin -= 250000;
                s->stable_ticks = 0;
            }
        }
    tick_done:
        // drop history older than 'a'. A frame that never became a canvas (a capture gap
        // after a menu, a stall or a scene cut broke the pair chain) is released now: left
        // unpresented it would hold its swapchain image and history slot forever and block
        // every later capture -- "FG on" but only real frames passed through.
        while (s->frames.size() > 2 && s->frames[1].t_s <= tau) {
            if (!s->frames[0].presented) {
#ifdef KAMIFG_HOST_TEST
                static const bool old_behaviour = getenv("KAMIFG_TEST_NORELEASE") != nullptr;
                if (old_behaviour) break;
#endif
                s->ao_flags = s->light ? light_flags(s, nullptr, s->frames[0], 0) : 0;
                if (!((s->ao_flags || (cfg.hdr && s->hdr_on == 1)) && s->frames[0].slot >= 0 &&
                      render_generated(s, s->frames[0], s->frames[0], 1.0f, T, &s->frames[0], true)))
                    present_real(s, s->frames[0], T);
                s->st.released++;
            }
            s->frames.pop_front();
        }
        s->oldest_needed = s->frames.empty() ? 0 : s->frames.front().seq;

        // ---- phase correction from presentation feedback
        if (s->dd->display_timing && cfg.display_timing && s->f->GetPastPresentationTimingGOOGLE &&
            ++phase_n >= 4) {  // the loader keeps only ~10 timing records: drain often
            phase_n = 0;
            VkPastPresentationTimingGOOGLE pt[64];
            uint32_t cnt = 64;
            std::lock_guard<std::mutex> lk(s->sc_mu);
            if (s->f->GetPastPresentationTimingGOOGLE(s->dev, s->sc, &cnt, pt) >= 0 && g_kfg_timing_observer)
                for (uint32_t i = 0; i < cnt; i++)
                    g_kfg_timing_observer(pt[i].presentID, pt[i].desiredPresentTime, pt[i].actualPresentTime);
            if (cnt > 4 && s->refresh) {
                int64_t sum = 0;
                for (uint32_t i = 0; i < cnt; i++)
                    sum += (int64_t)pt[i].actualPresentTime - ((int64_t)pt[i].desiredPresentTime + s->phase_bias);
                int64_t late = sum / cnt;  // how much later than our tick frames appear
                int64_t err = late - s->refresh / 4;
                s->phase_bias += err / 4;
                s->phase_bias = std::clamp<int64_t>(s->phase_bias, -s->refresh, s->refresh);
            }
        }

        if (s->hint && p_report) {
            p_report(s->hint, std::max<int64_t>(now_ns() - t0, 100000));
            if (p_updateTarget) p_updateTarget(s->hint, O);
        }
        T += O;
        int64_t n2 = now_ns();
        if (n2 > T) T = n2 + std::max<int64_t>(submit_lead(s), O / 4);  // fell behind: resync instead of bursting
        write_stats(s, n2);
    }
}

} // namespace

// ------------------------------------------------------------------ public API
void fg_adjust_swapchain_info(DeviceData *dd, VkSwapchainCreateInfoKHR *ci) {
    VkSurfaceCapabilitiesKHR caps{};
    if (dd->inst->fn.GetPhysicalDeviceSurfaceCapabilitiesKHR &&
        dd->inst->fn.GetPhysicalDeviceSurfaceCapabilitiesKHR(dd->phys, ci->surface, &caps) == VK_SUCCESS) {
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ci->imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ci->imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        uint32_t want = ci->minImageCount + (uint32_t)g_cfg.extra_images;
        if (caps.maxImageCount && want > caps.maxImageCount) want = caps.maxImageCount;
        if (want > ci->minImageCount) ci->minImageCount = want;
    } else {
        ci->imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    // VK_EXT_swapchain_maintenance1: the app may list the present modes it will switch between;
    // forcing a mode outside that list is invalid (some drivers crash on it)
    bool fifo_allowed = true;
    for (auto *p = (const VkBaseInStructure *)ci->pNext; p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT) {
            auto *pm = (const VkSwapchainPresentModesCreateInfoEXT *)p;
            fifo_allowed = false;
            for (uint32_t i = 0; i < pm->presentModeCount; i++)
                if (pm->pPresentModes[i] == VK_PRESENT_MODE_FIFO_KHR) fifo_allowed = true;
            LOGI("fg: app lists %u present modes%s", pm->presentModeCount, fifo_allowed ? "" : " (no FIFO: not forced)");
        }
    if (g_cfg.force_fifo && fifo_allowed) ci->presentMode = VK_PRESENT_MODE_FIFO_KHR;
}

FgSwapchain *fg_swapchain_create(DeviceData *dd, VkSwapchainKHR sc, const VkSwapchainCreateInfoKHR *ci,
                                 ANativeWindow *win) {
    auto *s = new FgSwapchain();
    s->dd = dd;
    s->f = &dd->fn;
    s->dev = dd->device;
    s->sc = sc;
    s->fmt = ci->imageFormat;
    s->ext = ci->imageExtent;
    s->win = win;
    s->srgb = is_srgb(ci->imageFormat);
    s->cfg = g_cfg;
    if (!(ci->imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || ci->imageArrayLayers != 1 ||
        (ci->flags & VK_SWAPCHAIN_CREATE_PROTECTED_BIT_KHR)) {
        LOGW("fg: swapchain without TRANSFER_SRC, passthrough");
        delete s;
        return nullptr;
    }
    if (!setup(s)) {
        fg_swapchain_destroy(s);
        return nullptr;
    }
    if (dd->fn.GetRefreshCycleDurationGOOGLE && dd->display_timing) {
        VkRefreshCycleDurationGOOGLE rc{};
        if (dd->fn.GetRefreshCycleDurationGOOGLE(dd->device, sc, &rc) == VK_SUCCESS) s->refresh = (int64_t)rc.refreshDuration;
    }
    vote_frame_rate(s);
    if (s->cfg.data_dir[0]) s->stats_path = std::string(s->cfg.data_dir) + "/cache/kamifg_stats";
    s->npu_on = s->cfg.engine != FG_ENGINE_GPU;
    if (s->npu_on) {
        // only the 576x256 flow network was verified on the HTP to produce usable motion
        // (test/npu/sceneval.c); the larger variants output near-zero flow for this input
        int model = 1;
        std::string cache = s->cfg.data_dir[0] ? std::string(s->cfg.data_dir) + "/cache" : std::string();
        s->npu = NpuFlow::get(model, s->cfg.npu_perf, cache.c_str());
        s->npu_thread = std::thread(npu_worker, s);
    }
    s->ok = true;
    if (s->win) {
        std::lock_guard<std::mutex> lk(g_win_mu);
        bool found = false;
        for (auto &o : g_win_owner)
            if (o.first == s->win) {
                // inherit the window's real original dataspace from the swapchain it replaces
                if (o.second->ds_orig >= 0) s->ds_orig = o.second->ds_orig;
                o.second = s;
                found = true;
            }
        if (!found) g_win_owner.push_back({s->win, s});
        // HDR at once, before the first present: waiting for the pacer showed the first
        // frames of every recreated swapchain in SDR
        if (s->cfg.hdr) {
            hdr_set(s, true);
            if (s->hdr_on == 1) s->capture_on = true;
        }
    }
    s->pacer = std::thread(pacer_main, s);
    LOGI("fg: swapchain %ux%u fmt=%d images=%zu levels=%d final=L%d refresh=%.1fHz engine=%d mode=%d target=%d",
         s->ext.width, s->ext.height, s->fmt, s->scimg.size(), s->nlev, s->jf, s->refresh ? 1e9 / s->refresh : 0.0,
         s->cfg.engine, s->cfg.mode, s->cfg.target_fps);
    return s;
}

void fg_swapchain_destroy(FgSwapchain *s) {
    if (!s) return;
    s->stop = true;
    s->in_cv.notify_all();
    s->npu_cv.notify_all();
    if (s->pacer.joinable()) s->pacer.join();
    if (s->npu_thread.joinable()) s->npu_thread.join();
    s->light_cv.notify_all();
    if (s->light_thread.joinable()) s->light_thread.join();
    {
        // a later SDR swapchain on this window must not stay tagged HDR -- unless a newer
        // swapchain of ours already took the window over (recreation: no SDR flash)
        std::lock_guard<std::mutex> lk(g_win_mu);
        bool owner = false;
        for (size_t i = 0; i < g_win_owner.size(); i++)
            if (g_win_owner[i].second == s) {
                owner = true;
                g_win_owner.erase(g_win_owner.begin() + i);
                break;
            }
        if (s->hdr_on == 1 && owner) hdr_set(s, false);
    }
    auto &f = *s->f;
    VkDevice dev = s->dev;
    {
        std::unique_lock<std::mutex> ql(s->dd->queue_mu, std::defer_lock);
        if (s->dd->shared_queue) ql.lock();
        if (s->dd->queue) f.QueueWaitIdle(s->dd->queue);
    }
    for (int i = 0; i < S; i++)
        if (s->capPending[i]) f.WaitForFences(dev, 1, &s->capFence[i], VK_TRUE, 1000000000ull);
    for (int k = 0; k < K; k++)
        if (s->subFence[k]) {
            if (s->subNo[k]) f.WaitForFences(dev, 1, &s->subFence[k], VK_TRUE, 1000000000ull);
            f.DestroyFence(dev, s->subFence[k], nullptr);
        }
    for (int i = 0; i < S; i++) {
        if (s->capFence[i]) f.DestroyFence(dev, s->capFence[i], nullptr);
        if (s->capSem[i]) f.DestroySemaphore(dev, s->capSem[i], nullptr);
        free_img(s, s->hist[i]);
        for (int j = 0; j < MAXL; j++) free_img(s, s->pyr[i][j]);
        free_img(s, s->flowFinal[i]);
    }
    for (int j = 0; j < MAXL; j++) {
        free_img(s, s->flowTmp[j]);
        free_img(s, s->flowLvl[j]);
    }
    free_img(s, s->dummyFlow);
    free_img(s, s->dummyMask);
    free_buf(s, s->stats);
    for (int p = 0; p < 2; p++) {
        free_buf(s, s->pack[p]);
        free_buf(s, s->nout[p]);
        free_buf(s, s->prior[p]);
        free_img(s, s->npuFlow[p]);
        if (p == 0) free_img(s, s->npuFb);
        free_img(s, s->npuMask[p]);
    }
    for (int i = 0; i < S; i++) {
        free_buf(s, s->dpk[i]);
        free_buf(s, s->dout[i]);
        free_img(s, s->aoImg[i]);
        free_img(s, s->rfImg[i]);
        if (i == 0) {
            free_img(s, s->hudImg);
            free_img(s, s->depImg);
            for (int i = 0; i < S; i++) { free_img(s, s->gdHi[i]); free_img(s, s->shImg[i]); free_img(s, s->rfHi[i]); free_img(s, s->giImg[i]); }
            free_buf(s, s->sunGrid);
        }
    }
    if (s->sampN) s->f->DestroySampler(s->dev, s->sampN, nullptr);
    for (VkShaderModule m : s->lmod)
        if (m) f.DestroyShaderModule(dev, m, nullptr);
    for (int k = 0; k < ACQ; k++)
        if (s->acqSem[k]) f.DestroySemaphore(dev, s->acqSem[k], nullptr);
    for (VkSemaphore x : s->presentSem) f.DestroySemaphore(dev, x, nullptr);
    for (VkSemaphore x : s->renderSem) f.DestroySemaphore(dev, x, nullptr);
    for (VkFramebuffer x : s->fb)
        if (x) f.DestroyFramebuffer(dev, x, nullptr);
    for (VkImageView x : s->scview)
        if (x) f.DestroyImageView(dev, x, nullptr);
    if (s->capPool) f.DestroyCommandPool(dev, s->capPool, nullptr);
    if (s->ourPool) f.DestroyCommandPool(dev, s->ourPool, nullptr);
    if (s->dpool) f.DestroyDescriptorPool(dev, s->dpool, nullptr);
    Pipe *pipes[] = {&s->pLuma, &s->pDown, &s->pMe, &s->pSmooth, &s->pPack, &s->pDec, &s->pWarp, &s->pDpack, &s->pAo, &s->pGd};
    for (Pipe *p : pipes) {
        if (p->pipe) f.DestroyPipeline(dev, p->pipe, nullptr);
        if (p->layout) f.DestroyPipelineLayout(dev, p->layout, nullptr);
        if (p->dsl) f.DestroyDescriptorSetLayout(dev, p->dsl, nullptr);
    }
    if (s->rp) f.DestroyRenderPass(dev, s->rp, nullptr);
    for (VkShaderModule m : s->modules)
        if (m) f.DestroyShaderModule(dev, m, nullptr);
    if (s->samp) f.DestroySampler(dev, s->samp, nullptr);
    if (s->qpool) f.DestroyQueryPool(dev, s->qpool, nullptr);
    if (s->hint) {
        typedef void (*PFN_close)(void *);
        static auto closeS = (PFN_close)dlsym(libandroid(), "APerformanceHint_closeSession");
        if (closeS) closeS(s->hint);
    }
    delete s;
}

std::mutex &fg_swapchain_lock(FgSwapchain *s) { return s->sc_mu; }
void fg_note_acquire(FgSwapchain *s, uint32_t idx, int64_t t) {
    if (idx < 16) __atomic_store_n(&s->acq_t[idx], t, __ATOMIC_RELAXED);
}

void fg_swapchain_debug_dump(FgSwapchain *s) {
    if (!s) return;
    auto &f = *s->f;
    LOGE("dump: fg_mode=%d capture_on=%d result=%d submitted=%llu D=%.2fms extra=%.2fms", s->fg_mode,
         s->capture_on.load(), s->result.load(), (unsigned long long)s->submitted, s->D / 1e6, s->extra_margin / 1e6);
    for (int k = 0; k < K; k++)
        LOGE("dump: sub[%d] no=%llu kind=%d fence=%d", k, (unsigned long long)s->subNo[k], s->subKind[k],
             f.GetFenceStatus(s->dev, s->subFence[k]));
    for (int i = 0; i < S; i++)
        LOGE("dump: slot %d capPending=%d capFence=%d slotUse=%llu", i, s->capPending[i],
             f.GetFenceStatus(s->dev, s->capFence[i]), (unsigned long long)s->slotUse[i].load());
    std::lock_guard<std::mutex> lk(s->in_mu);
    LOGE("dump: incoming=%zu frames=%zu", s->incoming.size(), s->frames.size());
    for (const Frame &fr : s->frames)
        LOGE("dump:   seq=%llu idx=%u slot=%d presented=%d shown=%d flow=%d waits=%zu t_s=%.2f", (unsigned long long)fr.seq,
             fr.idx, fr.slot, fr.presented, fr.shown, fr.flow, fr.waits.size(), fr.t_s / 1e6);
}
bool fg_swapchain_active(FgSwapchain *s) { return s && s->ok; }

VkResult fg_swapchain_present(FgSwapchain *s, VkQueue app_queue, uint32_t family, uint32_t image_index,
                              uint32_t wait_count, const VkSemaphore *waits) {
    auto &f = *s->f;
    VkResult res = s->result.load();
    if (res < 0) {
        // the swapchain is dead: forward so the app gets the authoritative error
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = wait_count;
        pi.pWaitSemaphores = waits;
        pi.swapchainCount = 1;
        pi.pSwapchains = &s->sc;
        pi.pImageIndices = &image_index;
        std::lock_guard<std::mutex> lk(s->sc_mu);
        return f.QueuePresentKHR(app_queue, &pi);
    }
    Frame fr;
    fr.seq = ++s->seq;
    fr.t_app = now_ns();
    const int64_t pts = kfg_tls_get(KFG_TLS_PRESENT_TS);
    if (pts > 0 && pts <= fr.t_app && fr.t_app - pts < 200000000LL) fr.t_app = pts;
    if (pts) kfg_tls_set(KFG_TLS_PRESENT_TS, 0);
    // content clock: games sample their simulation time when a frame starts, not when it is
    // handed over; the present call also carries the variable GPU-fence and acquire waits.
    // The start of the acquire that returned this image is much closer to the content time.
    if (s->cfg.acq_clock && !pts && image_index < 16) {
        int64_t ta = __atomic_exchange_n(&s->acq_t[image_index], (int64_t)0, __ATOMIC_RELAXED);
        if (ta > 0 && ta <= fr.t_app && fr.t_app - ta < 100000000LL) fr.t_app = ta;
    }
    fr.idx = image_index;
    bool capture = s->capture_on.load() && family == s->dd->family && image_index < s->scimg.size();
#ifdef KAMIFG_HOST_TEST
    // test hook: KAMIFG_TEST_GAP=N skips the capture of every Nth frame (menu/stall gaps)
    static const int test_gap = getenv("KAMIFG_TEST_GAP") ? atoi(getenv("KAMIFG_TEST_GAP")) : 0;
    if (test_gap > 0 && fr.seq % (uint64_t)test_gap == 0) capture = false;
#endif
    // never overwrite a history slot whose frame the pacer may still read (it can lag a
    // few frames behind under load): present this one frame as is instead
    if (capture && fr.seq > (uint64_t)S) {
        uint64_t prev_occupant = fr.seq - S, need = s->oldest_needed.load();
        // HDR: an uncaptured frame would reach the HDR-tagged window with unconverted SDR
        // pixels (a visible brightness flash); wait briefly for the pacer to free the slot
        if (need && prev_occupant >= need && (s->hdr_on == 1 || (s->light && s->cfg.light)))
            for (int i = 0; i < 30 && (need = s->oldest_needed.load()) && prev_occupant >= need; i++) usleep(500);
        if (need && prev_occupant >= need) {
            capture = false;
            s->st.dropped++;
        }
    }
    if (capture) {
        int slot = (int)(fr.seq % S);
        // the slot is free once our GPU work reading it has finished
        sub_wait(s, s->slotUse[slot]);
        if (s->capPending[slot]) f.WaitForFences(s->dev, 1, &s->capFence[slot], VK_TRUE, UINT64_MAX);
        f.ResetFences(s->dev, 1, &s->capFence[slot]);
        std::vector<VkPipelineStageFlags> stages(wait_count, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSemaphore sig[2] = {s->presentSem[image_index], s->capSem[slot]};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = wait_count;
        si.pWaitSemaphores = waits;
        si.pWaitDstStageMask = stages.data();
        si.commandBufferCount = 1;
        si.pCommandBuffers = &s->capCmd[image_index * S + slot];
        si.signalSemaphoreCount = 2;
        si.pSignalSemaphores = sig;
        VkResult r;
        {
            std::unique_lock<std::mutex> ql(s->dd->queue_mu, std::defer_lock);
            if (s->dd->shared_queue && app_queue == s->dd->queue) ql.lock();
            r = f.QueueSubmit(app_queue, 1, &si, s->capFence[slot]);
        }
        if (r == VK_SUCCESS) {
            s->capPending[slot] = true;
            fr.slot = slot;
            s->finalValid[slot] = false;
        } else {
            LOGW("fg: capture submit failed %d", r);
            fr.waits.assign(waits, waits + wait_count);
        }
    } else {
        fr.waits.assign(waits, waits + wait_count);
    }
    {
        std::lock_guard<std::mutex> lk(s->in_mu);
        s->incoming.push_back(std::move(fr));
    }
    s->in_cv.notify_one();
    res = s->result.load();
    return res == VK_SUBOPTIMAL_KHR ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;
}
