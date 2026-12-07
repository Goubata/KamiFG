// On-device self test (runs inside the KamiFG app, SelfTestActivity).
//
// Installs the real inline hooks into libvulkan, then behaves like a game: renders an
// animated scene on the GPU at a jittery, hitching frame rate and presents through the
// normal Vulkan API (so every call goes through the hooks and the engine). Reports the
// frame-generation statistics measured on the real display, GPU and NPU.
#include <android/native_window_jni.h>
#include <jni.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <thread>
#include <atomic>
#include <random>
#include <string>
#include <vector>

#include "../fg.h"
#include "../log.h"
#include "../npu.h"
#include "selftest_spv.h"
#include "shaders_spv.h"

bool kfg_install_vulkan_hooks();
FgConfig g_cfg;           // this library replaces main.cpp (no zygisk entry)
int g_kamifg_verbose = 0;

namespace {

int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

struct Pres {
    int kind;
    uint64_t a, b;
    float t;
    uint32_t id;
    int64_t cpu;
};
std::mutex g_mu;
std::vector<Pres> g_pres;
bool g_scene3d = false, g_rain = false;  // self-test scene options (selftest_extra.conf: test_scene=3d, test_rain=1)
std::map<uint32_t, uint64_t> g_actual;

void on_present(int kind, uint64_t a, uint64_t b, float t, uint32_t, uint32_t id) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_pres.push_back({kind, a, b, t, id, now_ns()});
}
void on_timing(uint32_t id, uint64_t, uint64_t actual) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_actual[id] = actual;
}

double cpu_seconds() {
    FILE *f = fopen("/proc/self/stat", "re");
    if (!f) return 0;
    char buf[1024];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = 0;
    char *p = strrchr(buf, ')');
    if (!p) return 0;
    unsigned long ut = 0, st = 0;
    // fields after ')': state(3) ... utime(14) stime(15)
    int field = 2;
    for (char *q = p + 1; *q && field < 15; q++)
        if (*q == ' ') {
            field++;
            if (field == 14) ut = strtoul(q + 1, nullptr, 10);
            if (field == 15) st = strtoul(q + 1, nullptr, 10);
        }
    return (double)(ut + st) / sysconf(_SC_CLK_TCK);
}

} // namespace

std::string st_read_stats(const char *data_dir) {
    std::string stats;
    std::string p = std::string(data_dir) + "/cache/kamifg_stats";
    FILE *f = fopen(p.c_str(), "re");
    if (f) {
        char b[2048];
        size_t k = fread(b, 1, sizeof(b) - 1, f);
        b[k] = 0;
        stats = b;
        fclose(f);
    }
    return stats;
}

void st_begin() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_pres.clear();
    g_actual.clear();
    g_kfg_present_observer = on_present;
    g_kfg_timing_observer = on_timing;
}

double st_cpu_seconds() { return cpu_seconds(); }

std::string st_analyze(const std::string &header, std::map<uint64_t, double> &content, int64_t start, double wall,
                       double cpu, const char *data_dir, const std::string &stats) {
    g_kfg_present_observer = nullptr;
    g_kfg_timing_observer = nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    int nreal = 0, ngen = 0, order_err = 0;
    uint64_t last_real = 0;
    std::vector<double> disp, cont;
    for (const Pres &p : g_pres) {
        if (p.kind == 0) {
            nreal++;
            if (p.a < last_real) order_err++;
            last_real = p.a;
        } else {
            ngen++;
        }
        auto it = g_actual.find(p.id);
        if (it == g_actual.end() || !content.count(p.a) || !content.count(p.b)) continue;
        double ta = content[p.a], tb = content[p.b];
        disp.push_back(it->second / 1e9);
        cont.push_back(p.kind == 0 ? tb : ta + p.t * (tb - ta));
    }
    {
        std::string tp = std::string(data_dir) + "/files/selftest_timeline.txt";
        FILE *tf = fopen(tp.c_str(), "we");
        if (tf) {
            for (const Pres &p : g_pres) {
                auto it = g_actual.find(p.id);
                double ta = content.count(p.a) ? content[p.a] : -1, tb = content.count(p.b) ? content[p.b] : -1;
                fprintf(tf, "%d %llu %llu %.4f %u %.3f %.3f %.3f\n", p.kind, (unsigned long long)p.a,
                        (unsigned long long)p.b, p.t, p.id, (p.cpu - start) / 1e6,
                        it == g_actual.end() ? -1.0 : (double)((int64_t)it->second - start) / 1e6,
                        1e3 * (p.kind == 0 ? tb : ta + p.t * (tb - ta)));
            }
            fclose(tf);
        }
    }
    double jitter = 0, mean = 0, cv = 0, disp_med = 0, disp_p99 = 0;
    int backwards = 0, repeats = 0;
    if (disp.size() > 10) {
        std::vector<double> d;
        for (size_t i = 0; i < disp.size(); i++) d.push_back(disp[i] - cont[i]);
        for (double x : d) mean += x;
        mean /= d.size();
        for (double x : d) jitter += (x - mean) * (x - mean);
        jitter = sqrt(jitter / d.size());
        std::vector<double> step, iv;
        for (size_t i = 1; i < cont.size(); i++) {
            step.push_back(cont[i] - cont[i - 1]);
            iv.push_back(disp[i] - disp[i - 1]);
            if (cont[i] < cont[i - 1] - 1e-6) backwards++;
            if (disp[i] - disp[i - 1] < 1e-4) repeats++;
        }
        double sm = 0, sv = 0;
        for (double x : step) sm += x;
        sm /= step.size();
        for (double x : step) sv += (x - sm) * (x - sm);
        cv = sqrt(sv / step.size()) / sm;
        std::sort(iv.begin(), iv.end());
        disp_med = iv[iv.size() / 2];
        disp_p99 = iv[iv.size() * 99 / 100];
    }
    char out[2048];
    snprintf(out, sizeof(out),
             "%s"
             "presents real=%d gen=%d out_fps=%.1f order_errors=%d\n"
             "display(actual) samples=%zu interval median=%.2fms p99=%.2fms same-vsync=%d\n"
             "display-content jitter=%.2fms latency=%.1fms content-step CV=%.3f backwards=%d\n"
             "process cpu=%.1f%% of one core\n--- engine stats\n%s",
             header.c_str(), nreal, ngen, (nreal + ngen) / wall, order_err, disp.size(), disp_med * 1e3,
             disp_p99 * 1e3, repeats, jitter * 1e3, mean * 1e3, cv, backwards, 100.0 * cpu / wall, stats.c_str());
    return out;
}

namespace {
#define VK(x)                                                              \
    do {                                                                   \
        VkResult r_ = (x);                                                 \
        if (r_ < 0) {                                                      \
            snprintf(err, sizeof(err), "%s -> %d (line %d)", #x, r_, __LINE__); \
            return std::string("ERROR ") + err;                            \
        }                                                                  \
    } while (0)

std::string run(ANativeWindow *win, int src_fps, int target, int seconds, int engine, int quality, int mode,
                float speed, const char *data_dir) {
    char err[256];
    fg_config_defaults(&g_cfg);
    g_cfg.targeted = engine >= 0;  // engine < 0: baseline run, hooks pass everything through
    g_cfg.engine = engine < 0 ? 0 : engine;
    g_cfg.quality = quality;
    g_cfg.mode = mode;
    g_cfg.target_fps = target;
    g_cfg.min_source_fps = 0;
    g_cfg.stats = 1;
    snprintf(g_cfg.package, sizeof(g_cfg.package), "io.kamifg.app");
    snprintf(g_cfg.data_dir, sizeof(g_cfg.data_dir), "%s", data_dir);
    // optional extra keys for experiments (e.g. hdr=1): /data/local/tmp/kamifg/selftest_extra.conf
    if (FILE *xf = fopen("/data/local/tmp/kamifg/selftest_extra.conf", "r")) {
        char xb[2048];
        size_t xn = fread(xb, 1, sizeof(xb), xf);
        fclose(xf);
        fg_config_parse(&g_cfg, xb, xn);
        std::string x(xb, xn);  // self-test scene options (not engine keys)
        g_scene3d = x.find("test_scene=3d") != std::string::npos;
        g_rain = x.find("test_rain=1") != std::string::npos;
    } else {
        g_scene3d = g_rain = false;
    }
    g_kamifg_verbose = 1;
    static bool hooked = false;
    if (!hooked) {
        if (!kfg_install_vulkan_hooks()) return "ERROR hooks not installed";
        hooked = true;
    }
    g_pres.clear();
    g_actual.clear();
    g_kfg_present_observer = on_present;
    g_kfg_timing_observer = on_timing;

    const char *iext[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "kamifg-selftest";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = iext;
    VkInstance inst;
    VK(vkCreateInstance(&ici, nullptr, &inst));
    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = win;
    VkSurfaceKHR surf;
    VK(vkCreateAndroidSurfaceKHR(inst, &sci, nullptr, &surf));
    uint32_t n = 1;
    VkPhysicalDevice phys;
    vkEnumeratePhysicalDevices(inst, &n, &phys);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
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
    VkQueue q;
    vkGetDeviceQueue(dev, 0, 0, &q);

    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surf, &caps);
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surf, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(nf);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surf, &nf, fmts.data());
    VkSurfaceFormatKHR fmt = fmts[0];
    for (auto &f : fmts)
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM) fmt = f;
    VkExtent2D ext = caps.currentExtent;
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surf;
    ci.minImageCount = std::max(3u, caps.minImageCount);
    ci.imageFormat = fmt.format;
    ci.imageColorSpace = fmt.colorSpace;
    ci.imageExtent = ext;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & ci.compositeAlpha)) ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;
    VkSwapchainKHR sc;
    VK(vkCreateSwapchainKHR(dev, &ci, nullptr, &sc));
    vkGetSwapchainImagesKHR(dev, sc, &n, nullptr);
    std::vector<VkImage> imgs(n);
    vkGetSwapchainImagesKHR(dev, sc, &n, imgs.data());

    // scene pipeline. The 3D scene also renders a reversed-Z depth buffer the way mobile games do
    // (cleared, written, discarded at the end of the pass: never stored to memory)
    VkImage dimg = VK_NULL_HANDLE;
    VkDeviceMemory dmem = VK_NULL_HANDLE;
    VkImageView dview = VK_NULL_HANDLE;
    if (g_scene3d) {
        VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ic.imageType = VK_IMAGE_TYPE_2D;
        ic.format = VK_FORMAT_D32_SFLOAT;
        ic.extent = {ext.width, ext.height, 1};
        ic.mipLevels = 1;
        ic.arrayLayers = 1;
        ic.samples = VK_SAMPLE_COUNT_1_BIT;
        ic.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VK(vkCreateImage(dev, &ic, nullptr, &dimg));
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, dimg, &mr);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        uint32_t mt = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                mt = i;
                break;
            }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        VK(vkAllocateMemory(dev, &mai, nullptr, &dmem));
        VK(vkBindImageMemory(dev, dimg, dmem, 0));
        VkImageViewCreateInfo dvi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        dvi.image = dimg;
        dvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        dvi.format = VK_FORMAT_D32_SFLOAT;
        dvi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        VK(vkCreateImageView(dev, &dvi, nullptr, &dview));
    }
    VkAttachmentDescription atts[2]{};
    VkAttachmentDescription &att = atts[0];
    att.format = fmt.format;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    atts[1].format = VK_FORMAT_D32_SFLOAT;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    if (g_scene3d) sub.pDepthStencilAttachment = &dref;
    VkSubpassDependency dep{VK_SUBPASS_EXTERNAL, 0,
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                            0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0};
    VkRenderPassCreateInfo rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rci.attachmentCount = g_scene3d ? 2 : 1;
    rci.pAttachments = atts;
    rci.subpassCount = 1;
    rci.pSubpasses = &sub;
    rci.dependencyCount = 1;
    rci.pDependencies = &dep;
    VkRenderPass rp;
    VK(vkCreateRenderPass(dev, &rci, nullptr, &rp));
    std::vector<VkImageView> views(n);
    std::vector<VkFramebuffer> fbs(n);
    for (uint32_t i = 0; i < n; i++) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = imgs[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK(vkCreateImageView(dev, &vi, nullptr, &views[i]));
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = rp;
        VkImageView fv[2] = {views[i], dview};
        fci.attachmentCount = g_scene3d ? 2 : 1;
        fci.pAttachments = fv;
        fci.width = ext.width;
        fci.height = ext.height;
        fci.layers = 1;
        VK(vkCreateFramebuffer(dev, &fci, nullptr, &fbs[i]));
    }
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_fullscreen_vert);
    smi.pCode = k_fullscreen_vert;
    VkShaderModule vs, fs;
    VK(vkCreateShaderModule(dev, &smi, nullptr, &vs));
    smi.codeSize = g_scene3d ? sizeof(k_scene3d_frag) : sizeof(k_scene_frag);
    smi.pCode = g_scene3d ? k_scene3d_frag : k_scene_frag;
    VK(vkCreateShaderModule(dev, &smi, nullptr, &fs));
    VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, (float)ext.width, (float)ext.height, 0, 1};
    VkRect2D scis{{0, 0}, ext};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &scis;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gci.stageCount = 2;
    gci.pStages = st;
    gci.pVertexInputState = &vin;
    gci.pInputAssemblyState = &ia;
    gci.pViewportState = &vps;
    gci.pRasterizationState = &rs;
    gci.pMultisampleState = &ms;
    gci.pColorBlendState = &cb;
    VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    dss.depthTestEnable = VK_TRUE;
    dss.depthWriteEnable = VK_TRUE;
    dss.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    if (g_scene3d) gci.pDepthStencilState = &dss;
    gci.layout = pl;
    gci.renderPass = rp;
    VkPipeline pipe;
    VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci, nullptr, &pipe));

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    std::vector<VkCommandBuffer> cbs(n);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = n;
    VK(vkAllocateCommandBuffers(dev, &cai, cbs.data()));
    std::vector<VkFence> fences(n);
    std::vector<VkSemaphore> done(n), acq(n + 2);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto &f : fences) vkCreateFence(dev, &fci, nullptr, &f);
    for (auto &s : done) vkCreateSemaphore(dev, &semi, nullptr, &s);
    for (auto &s : acq) vkCreateSemaphore(dev, &semi, nullptr, &s);

    // ---- watchdog: dump state if the game loop stops making progress
    static std::atomic<int> step{0};
    static std::atomic<int64_t> beat{0};
    static std::atomic<bool> running{true};
    running = true;
    beat = now_ns();
    std::thread wd([&] {
        bool dumped = false;
        while (running) {
            usleep(200000);
            if (!dumped && now_ns() - beat.load() > 1500000000LL) {
                dumped = true;
                LOGE("WATCHDOG: game stuck at step %d", step.load());
                fg_swapchain_debug_dump(kfg_fg_of_swapchain(sc));
            }
        }
    });
    // ---- game loop
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> jit(0.75, 1.25);
    std::map<uint64_t, double> content;
    const int64_t start = now_ns();
    const double cpu0 = cpu_seconds();
    double t = 0;
    uint64_t seq = 0;
    int ai = 0;
    VkResult last = VK_SUCCESS;
    while (t < seconds) {
        double dt = 1.0 / src_fps * jit(rng);
        if (seq % 60 == 59) dt *= 2.2;
        t += dt;
        int64_t due = start + (int64_t)(t * 1e9);
        while (now_ns() < due) usleep(300);
        uint32_t idx;
        VkSemaphore as = acq[ai];
        ai = (ai + 1) % (int)acq.size();
        step = 1;
        VkResult r = vkAcquireNextImageKHR(dev, sc, UINT64_MAX, as, VK_NULL_HANDLE, &idx);
        step = 2;
        if (r < 0) {
            last = r;
            break;
        }
        step = 3;
        vkWaitForFences(dev, 1, &fences[idx], VK_TRUE, UINT64_MAX);
        step = 4;
        vkResetFences(dev, 1, &fences[idx]);
        VkCommandBuffer c = cbs[idx];
        vkResetCommandBuffer(c, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(c, &bi);
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = rp;
        rbi.framebuffer = fbs[idx];
        rbi.renderArea = {{0, 0}, ext};
        VkClearValue cvs[2]{};
        rbi.clearValueCount = g_scene3d ? 2 : 0;
        rbi.pClearValues = cvs;
        vkCmdBeginRenderPass(c, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        // speed < 0: accelerating camera test, scene time g(t) = t + 0.6 sin(2 pi t) / (2 pi)
        // (the scene speed swings +-60 % once a second); content times are then in g units
        const double g = speed < 0 ? t + 0.6 * sin(6.283185307 * t) / 6.283185307 : t;
        float pcv[8] = {(float)g, std::fabs(speed), (float)ext.width, (float)ext.height, g_rain ? 1.0f : 0.0f, 1.0f, 0, 0};
        vkCmdPushConstants(c, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pcv);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRenderPass(c);
        vkEndCommandBuffer(c);
        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &as;
        si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &done[idx];
        step = 5;
        VK(vkQueueSubmit(q, 1, &si, fences[idx]));
        step = 6;
        seq++;
        content[seq] = speed < 0 ? t + 0.6 * sin(6.283185307 * t) / 6.283185307 : t;
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &done[idx];
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc;
        pi.pImageIndices = &idx;
        step = 7;
        r = vkQueuePresentKHR(q, &pi);
        step = 8;
        beat = now_ns();
        if (r < 0) {
            last = r;
            break;
        }
    }
    running = false;
    wd.join();
    usleep(500000);
    const double wall = (now_ns() - start) / 1e9;
    const double cpu = cpu_seconds() - cpu0;
    // read the stats the engine wrote before tearing it down
    std::string stats;
    {
        std::string p = std::string(data_dir) + "/cache/kamifg_stats";
        FILE *f = fopen(p.c_str(), "re");
        if (f) {
            char b[2048];
            size_t k = fread(b, 1, sizeof(b) - 1, f);
            b[k] = 0;
            stats = b;
            fclose(f);
        }
    }
    LOGI("selftest: teardown: wait idle");
    vkDeviceWaitIdle(dev);
    LOGI("selftest: teardown: destroy swapchain");
    vkDestroySwapchainKHR(dev, sc, nullptr);  // through the hook: tears FG down
    LOGI("selftest: teardown: swapchain destroyed");
    for (auto f : fences) vkDestroyFence(dev, f, nullptr);
    for (auto s : done) vkDestroySemaphore(dev, s, nullptr);
    for (auto s : acq) vkDestroySemaphore(dev, s, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyShaderModule(dev, vs, nullptr);
    vkDestroyShaderModule(dev, fs, nullptr);
    for (auto f : fbs) vkDestroyFramebuffer(dev, f, nullptr);
    for (auto v : views) vkDestroyImageView(dev, v, nullptr);
    vkDestroyRenderPass(dev, rp, nullptr);
    if (dview) vkDestroyImageView(dev, dview, nullptr);
    if (dimg) vkDestroyImage(dev, dimg, nullptr);
    if (dmem) vkFreeMemory(dev, dmem, nullptr);
    LOGI("selftest: teardown: destroy device");
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surf, nullptr);
    vkDestroyInstance(inst, nullptr);
    g_kfg_present_observer = nullptr;
    g_kfg_timing_observer = nullptr;

    char hdr[512];
    snprintf(hdr, sizeof(hdr),
             "device=%s size=%ux%u fmt=%d images=%u result=%d\n"
             "src_fps=%d target=%d engine=%d quality=%d mode=%d speed=%.1f seconds=%d\n",
             props.deviceName, ext.width, ext.height, fmt.format, n, last, src_fps, target, engine, quality, mode,
             speed, seconds);
    std::string out = st_analyze(hdr, content, start, wall, cpu, data_dir, stats);
    LOGI("SELFTEST\n%s", out.c_str());
    return out;
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL Java_io_kamifg_app_SelfTest_nativeRun(JNIEnv *env, jclass, jobject surface,
                                                                          jint src, jint target, jint secs,
                                                                          jint engine, jint quality, jint mode,
                                                                          jfloat speed, jstring dataDir) {
    ANativeWindow *win = ANativeWindow_fromSurface(env, surface);
    const char *dd = env->GetStringUTFChars(dataDir, nullptr);
    std::string r = win ? run(win, src, target, secs, engine, quality, mode, speed, dd) : "ERROR no window";
    env->ReleaseStringUTFChars(dataDir, dd);
    if (win) ANativeWindow_release(win);
    return env->NewStringUTF(r.c_str());
}
