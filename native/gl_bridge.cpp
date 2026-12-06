// OpenGL ES support: the GL -> Vulkan bridge.
//
// When a target game creates its window surface, the EGL surface is created on an
// AImageReader (a GPU AHardwareBuffer queue) instead of the real window. Every frame the
// game swaps lands in an AHardwareBuffer that is imported into Vulkan (no copy on the GL
// side) and presented through a Vulkan swapchain on the real window -- which our
// Vulkan hooks turn into a frame-generated swapchain. GL games thus get exactly the same
// engine (pacing, GPU+NPU flow, synthesis) as Vulkan games, and the game thread never
// blocks on display vsync.
#include <android/hardware_buffer.h>
#include <android/native_window.h>
#include <dlfcn.h>
#include <pthread.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "a64hook.h"
#include "fg.h"
#include "log.h"

// ---- minimal AImageReader ABI (resolved at runtime from libmediandk.so)
typedef struct AImageReader AImageReader;
typedef struct AImage AImage;
typedef int32_t media_status_t;
typedef void (*AImageReader_ImageCallback)(void *context, AImageReader *reader);
struct AImageReader_ImageListener {
    void *context;
    AImageReader_ImageCallback onImageAvailable;
};
enum { AIMAGE_FORMAT_RGBA_8888 = 0x1, AIMAGE_FORMAT_RGBX_8888 = 0x2, AIMAGE_FORMAT_RGB_565 = 0x4,
       AIMAGE_FORMAT_RGBA_1010102 = 0x2b };

namespace {

struct MediaNdk {
    media_status_t (*newWithUsage)(int32_t, int32_t, int32_t, uint64_t, int32_t, AImageReader **);
    void (*del)(AImageReader *);
    media_status_t (*getWindow)(AImageReader *, ANativeWindow **);
    media_status_t (*setListener)(AImageReader *, AImageReader_ImageListener *);
    media_status_t (*acquireNextAsync)(AImageReader *, AImage **, int *);
    media_status_t (*acquireLatestAsync)(AImageReader *, AImage **, int *);
    media_status_t (*getTimestamp)(const AImage *, int64_t *);
    media_status_t (*getHardwareBuffer)(const AImage *, AHardwareBuffer **);
    void (*imageDelete)(AImage *);
    bool ok = false;
} g_m;

bool load_mediandk() {
    static std::once_flag once;
    std::call_once(once, [] {
        void *h = dlopen("libmediandk.so", RTLD_NOW);
        if (!h) return;
        g_m.newWithUsage = (decltype(g_m.newWithUsage))dlsym(h, "AImageReader_newWithUsage");
        g_m.del = (decltype(g_m.del))dlsym(h, "AImageReader_delete");
        g_m.getWindow = (decltype(g_m.getWindow))dlsym(h, "AImageReader_getWindow");
        g_m.setListener = (decltype(g_m.setListener))dlsym(h, "AImageReader_setImageListener");
        g_m.acquireNextAsync = (decltype(g_m.acquireNextAsync))dlsym(h, "AImageReader_acquireNextImageAsync");
        g_m.getHardwareBuffer = (decltype(g_m.getHardwareBuffer))dlsym(h, "AImage_getHardwareBuffer");
        g_m.acquireLatestAsync = (decltype(g_m.acquireLatestAsync))dlsym(h, "AImageReader_acquireLatestImageAsync");
        g_m.getTimestamp = (decltype(g_m.getTimestamp))dlsym(h, "AImage_getTimestamp");
        g_m.imageDelete = (decltype(g_m.imageDelete))dlsym(h, "AImage_delete");
        g_m.ok = g_m.newWithUsage && g_m.del && g_m.getWindow && g_m.acquireNextAsync &&
                 g_m.getHardwareBuffer && g_m.imageDelete;
    });
    return g_m.ok;
}

int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

#define VKF(n) PFN_vk##n n = nullptr;
struct BridgeVk {
    VKF(CreateInstance) VKF(DestroyInstance) VKF(EnumeratePhysicalDevices) VKF(GetPhysicalDeviceQueueFamilyProperties)
    VKF(GetPhysicalDeviceMemoryProperties) VKF(CreateAndroidSurfaceKHR) VKF(DestroySurfaceKHR)
    VKF(GetPhysicalDeviceSurfaceCapabilitiesKHR) VKF(GetPhysicalDeviceSurfaceFormatsKHR) VKF(CreateDevice)
    VKF(DestroyDevice) VKF(GetDeviceQueue) VKF(CreateSwapchainKHR) VKF(DestroySwapchainKHR) VKF(GetSwapchainImagesKHR)
    VKF(AcquireNextImageKHR) VKF(QueuePresentKHR) VKF(QueueSubmit) VKF(DeviceWaitIdle) VKF(CreateCommandPool)
    VKF(DestroyCommandPool) VKF(AllocateCommandBuffers) VKF(BeginCommandBuffer) VKF(EndCommandBuffer)
    VKF(ResetCommandBuffer) VKF(CmdPipelineBarrier) VKF(CmdBlitImage) VKF(CmdCopyImage) VKF(CreateSemaphore)
    VKF(DestroySemaphore) VKF(CreateFence) VKF(DestroyFence) VKF(WaitForFences) VKF(ResetFences) VKF(GetFenceStatus)
    VKF(CreateImage) VKF(DestroyImage) VKF(AllocateMemory) VKF(FreeMemory) VKF(BindImageMemory)
    VKF(GetAndroidHardwareBufferPropertiesANDROID) VKF(ImportSemaphoreFdKHR) VKF(GetRefreshCycleDurationGOOGLE)
};
#undef VKF

struct Imported {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
    bool rgba8 = true;  // plain copy possible (else blit converts the format)
};

constexpr int RING = 6;

struct Bridge {
    EGLSurface surface = EGL_NO_SURFACE;
    ANativeWindow *win = nullptr;   // the game's real window (Vulkan presents here)
    AImageReader *reader = nullptr;
    ANativeWindow *rwin = nullptr;  // what EGL renders into
    int32_t w = 0, h = 0;
    int interval = 1;               // eglSwapInterval of the game
    bool tiny = false;              // window still a placeholder (e.g. 8x8): no Vulkan device yet
    int64_t next_swap = 0;          // vsync emulation for the game thread
    int64_t refresh = 1000000000LL / 60;

    BridgeVk vk;
    VkInstance inst = VK_NULL_HANDLE;
    VkSurfaceKHR vsurf = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkPhysicalDeviceMemoryProperties memp{};
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VkExtent2D ext{};
    std::vector<VkImage> scimg;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb[RING]{};
    VkFence fence[RING]{};
    VkSemaphore acq[RING]{}, gl[RING]{}, done[RING]{};
    AImage *held[RING]{};
    int ring = 0;
    std::unordered_map<AHardwareBuffer *, Imported> imports;

    std::mutex mu;
    std::condition_variable cv;
    int pending = 0;
    std::atomic<bool> stop{false};
    std::atomic<bool> yield{false};  // the game takes the window with its own Vulkan swapchain
    bool yielded = false;            // our Vulkan side is gone (guarded by mu)
    std::thread thread;
    bool ok = false;
};

std::mutex g_mu;
std::unordered_map<EGLSurface, Bridge *> g_bridges;

typedef EGLSurface (*PFN_createWindowSurface)(EGLDisplay, EGLConfig, EGLNativeWindowType, const EGLint *);
typedef EGLSurface (*PFN_createPlatformWindowSurface)(EGLDisplay, EGLConfig, void *, const EGLAttrib *);
typedef EGLBoolean (*PFN_destroySurface)(EGLDisplay, EGLSurface);
typedef EGLBoolean (*PFN_swapBuffers)(EGLDisplay, EGLSurface);
typedef EGLBoolean (*PFN_swapBuffersDamage)(EGLDisplay, EGLSurface, EGLint *, EGLint);
typedef EGLBoolean (*PFN_swapInterval)(EGLDisplay, EGLint);
typedef void (*(*PFN_getProcAddress)(const char *))();
typedef EGLSurface (*PFN_createPlatformWindowSurfaceEXT)(EGLDisplay, EGLConfig, void *, const EGLint *);
PFN_getProcAddress o_getProcAddress;
PFN_createPlatformWindowSurfaceEXT o_createPlatformWindowSurfaceEXT;
PFN_createWindowSurface o_createWindowSurface;
PFN_createPlatformWindowSurface o_createPlatformWindowSurface;
PFN_destroySurface o_destroySurface;
PFN_swapBuffers o_swapBuffers;
PFN_swapBuffersDamage o_swapBuffersDamage;
PFN_swapInterval o_swapInterval;
PFN_vkGetInstanceProcAddr p_gipa;

uint32_t find_mem(Bridge *b, uint32_t bits) {
    for (uint32_t i = 0; i < b->memp.memoryTypeCount; i++)
        if (bits & (1u << i)) return i;
    return 0;
}

// ------------------------------------------------------------------ Vulkan side
bool vk_init(Bridge *b) {
    void *h = dlopen("libvulkan.so", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libvulkan.so", RTLD_NOW);
    if (!h) return false;
    // through the exported (hooked) entry points: the bridge is an ordinary Vulkan app
    // to our own hook layer, which adds frame generation to its swapchain
    p_gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
    if (!p_gipa) return false;
    auto &v = b->vk;
    v.CreateInstance = (PFN_vkCreateInstance)p_gipa(nullptr, "vkCreateInstance");
    const char *iext[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "kamifg-glbridge";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = iext;
    if (!v.CreateInstance || v.CreateInstance(&ici, nullptr, &b->inst) != VK_SUCCESS) return false;
#define LI(n) v.n = (PFN_vk##n)p_gipa(b->inst, "vk" #n);
    LI(DestroyInstance) LI(EnumeratePhysicalDevices) LI(GetPhysicalDeviceQueueFamilyProperties)
    LI(GetPhysicalDeviceMemoryProperties) LI(CreateAndroidSurfaceKHR) LI(DestroySurfaceKHR)
    LI(GetPhysicalDeviceSurfaceCapabilitiesKHR) LI(GetPhysicalDeviceSurfaceFormatsKHR) LI(CreateDevice)
#undef LI
    uint32_t n = 1;
    v.EnumeratePhysicalDevices(b->inst, &n, &b->phys);
    if (!n) return false;
    v.GetPhysicalDeviceMemoryProperties(b->phys, &b->memp);
    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = b->win;
    if (v.CreateAndroidSurfaceKHR(b->inst, &sci, nullptr, &b->vsurf) != VK_SUCCESS) return false;
    {
        // a placeholder window (UE starts at 8x8): creating and soon destroying a device for it
        // races other Vulkan layers' deferred work; wait until the window has its real size
        VkSurfaceCapabilitiesKHR c0{};
        v.GetPhysicalDeviceSurfaceCapabilitiesKHR(b->phys, b->vsurf, &c0);
        b->tiny = c0.currentExtent.width != 0xFFFFFFFFu &&
                  (c0.currentExtent.width < 64 || c0.currentExtent.height < 64);
        if (b->tiny) return false;
    }

    uint32_t nf = 0;
    v.GetPhysicalDeviceQueueFamilyProperties(b->phys, &nf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nf);
    v.GetPhysicalDeviceQueueFamilyProperties(b->phys, &nf, qf.data());
    for (uint32_t i = 0; i < nf; i++)
        if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            b->family = i;
            break;
        }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = b->family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char *dext[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME,
                          VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
                          VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
                          VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 5;
    dci.ppEnabledExtensionNames = dext;
    if (v.CreateDevice(b->phys, &dci, nullptr, &b->dev) != VK_SUCCESS) {
        LOGW("gl: bridge device creation failed");
        return false;
    }
    PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)p_gipa(b->inst, "vkGetDeviceProcAddr");
#define LD(n) v.n = (PFN_vk##n)gdpa(b->dev, "vk" #n);
    LD(DestroyDevice) LD(GetDeviceQueue) LD(CreateSwapchainKHR) LD(DestroySwapchainKHR) LD(GetSwapchainImagesKHR)
    LD(AcquireNextImageKHR) LD(QueuePresentKHR) LD(QueueSubmit) LD(DeviceWaitIdle) LD(CreateCommandPool)
    LD(DestroyCommandPool) LD(AllocateCommandBuffers) LD(BeginCommandBuffer) LD(EndCommandBuffer) LD(ResetCommandBuffer)
    LD(CmdPipelineBarrier) LD(CmdBlitImage) LD(CmdCopyImage) LD(CreateSemaphore) LD(DestroySemaphore) LD(CreateFence)
    LD(DestroyFence) LD(WaitForFences) LD(ResetFences) LD(GetFenceStatus) LD(CreateImage) LD(DestroyImage)
    LD(AllocateMemory) LD(FreeMemory) LD(BindImageMemory) LD(GetAndroidHardwareBufferPropertiesANDROID)
    LD(ImportSemaphoreFdKHR) LD(GetRefreshCycleDurationGOOGLE)
#undef LD
    v.GetDeviceQueue(b->dev, b->family, 0, &b->queue);
    if (!v.GetAndroidHardwareBufferPropertiesANDROID) return false;

    // swapchain on the real window, in the buffers' own orientation
    VkSurfaceCapabilitiesKHR caps{};
    v.GetPhysicalDeviceSurfaceCapabilitiesKHR(b->phys, b->vsurf, &caps);
    VkExtent2D ext = caps.currentExtent;
    if (caps.currentTransform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR))
        std::swap(ext.width, ext.height);
    if (ext.width == 0xFFFFFFFFu || !ext.width) ext = {(uint32_t)b->w, (uint32_t)b->h};
    b->ext = ext;
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = b->vsurf;
    ci.minImageCount = std::max(3u, caps.minImageCount);
    ci.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
    ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    ci.imageExtent = ext;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR)
                            ? VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
                            : VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;
    if (v.CreateSwapchainKHR(b->dev, &ci, nullptr, &b->sc) != VK_SUCCESS) {
        LOGW("gl: bridge swapchain creation failed");
        return false;
    }
    uint32_t ni = 0;
    v.GetSwapchainImagesKHR(b->dev, b->sc, &ni, nullptr);
    b->scimg.resize(ni);
    v.GetSwapchainImagesKHR(b->dev, b->sc, &ni, b->scimg.data());
    if (v.GetRefreshCycleDurationGOOGLE) {
        VkRefreshCycleDurationGOOGLE rc{};
        if (v.GetRefreshCycleDurationGOOGLE(b->dev, b->sc, &rc) == VK_SUCCESS && rc.refreshDuration)
            b->refresh = (int64_t)rc.refreshDuration;
    }

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = b->family;
    v.CreateCommandPool(b->dev, &pci, nullptr, &b->pool);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = b->pool;
    cai.commandBufferCount = RING;
    v.AllocateCommandBuffers(b->dev, &cai, b->cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (int i = 0; i < RING; i++) {
        v.CreateFence(b->dev, &fci, nullptr, &b->fence[i]);
        v.CreateSemaphore(b->dev, &semi, nullptr, &b->acq[i]);
        v.CreateSemaphore(b->dev, &semi, nullptr, &b->gl[i]);
        v.CreateSemaphore(b->dev, &semi, nullptr, &b->done[i]);
    }
    LOGI("gl: bridge %dx%d -> Vulkan swapchain %ux%u (%u images, %.1f Hz)", b->w, b->h, ext.width, ext.height, ni,
         1e9 / b->refresh);
    return true;
}

Imported *import_ahb(Bridge *b, AHardwareBuffer *ahb) {
    auto it = b->imports.find(ahb);
    if (it != b->imports.end()) return &it->second;
    auto &v = b->vk;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(ahb, &desc);
    VkAndroidHardwareBufferFormatPropertiesANDROID fp{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID};
    VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
    props.pNext = &fp;
    if (v.GetAndroidHardwareBufferPropertiesANDROID(b->dev, ahb, &props) != VK_SUCCESS) return nullptr;
    VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.pNext = &emi;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fp.format != VK_FORMAT_UNDEFINED ? fp.format : VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {desc.width, desc.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (fp.format == VK_FORMAT_UNDEFINED) return nullptr;  // external (YUV) formats are not ours
    Imported im;
    if (v.CreateImage(b->dev, &ici, nullptr, &im.img) != VK_SUCCESS) return nullptr;
    VkImportAndroidHardwareBufferInfoANDROID imp{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
    imp.buffer = ahb;
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.pNext = &imp;
    ded.image = im.img;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &ded;
    mai.allocationSize = props.allocationSize;
    mai.memoryTypeIndex = find_mem(b, props.memoryTypeBits);
    if (v.AllocateMemory(b->dev, &mai, nullptr, &im.mem) != VK_SUCCESS) {
        v.DestroyImage(b->dev, im.img, nullptr);
        return nullptr;
    }
    v.BindImageMemory(b->dev, im.img, im.mem, 0);
    im.w = desc.width;
    im.h = desc.height;
    im.rgba8 = ici.format == VK_FORMAT_R8G8B8A8_UNORM;
    AHardwareBuffer_acquire(ahb);  // keep the key alive while cached
    return &(b->imports[ahb] = im);
}

void release_slot(Bridge *b, int k, bool wait) {
    if (!b->held[k]) return;
    if (wait || b->vk.GetFenceStatus(b->dev, b->fence[k]) == VK_SUCCESS) {
        if (wait) b->vk.WaitForFences(b->dev, 1, &b->fence[k], VK_TRUE, UINT64_MAX);
        g_m.imageDelete(b->held[k]);
        b->held[k] = nullptr;
    }
}

void present_frame(Bridge *b, AImage *img, int fd) {
    auto &v = b->vk;
    AHardwareBuffer *ahb = nullptr;
    if (g_m.getHardwareBuffer(img, &ahb) != 0 || !ahb) {
        if (fd >= 0) close(fd);
        g_m.imageDelete(img);
        return;
    }
    Imported *im = import_ahb(b, ahb);
    if (!im) {
        if (fd >= 0) close(fd);
        g_m.imageDelete(img);
        return;
    }
    int k = b->ring;
    b->ring = (b->ring + 1) % RING;
    release_slot(b, k, true);
    v.ResetFences(b->dev, 1, &b->fence[k]);

    uint32_t idx = 0;
    // through the hooked entry point: serialised with the FG pacer
    if (v.AcquireNextImageKHR(b->dev, b->sc, UINT64_MAX, b->acq[k], VK_NULL_HANDLE, &idx) < 0) {
        if (fd >= 0) close(fd);
        g_m.imageDelete(img);
        return;
    }
    VkSemaphore waits[2] = {b->acq[k], VK_NULL_HANDLE};
    VkPipelineStageFlags stages[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
    uint32_t nw = 1;
    if (fd >= 0) {
        VkImportSemaphoreFdInfoKHR isi{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        isi.semaphore = b->gl[k];
        isi.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        isi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        isi.fd = fd;  // ownership moves to Vulkan on success
        if (v.ImportSemaphoreFdKHR && v.ImportSemaphoreFdKHR(b->dev, &isi) == VK_SUCCESS) waits[nw++] = b->gl[k];
        else {
            close(fd);
            LOGD("gl: fence import failed, ordering by queue only");
        }
    }

    VkCommandBuffer c = b->cb[k];
    v.ResetCommandBuffer(c, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    v.BeginCommandBuffer(c, &bi);
    VkImageMemoryBarrier bar[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    bar[0].srcAccessMask = 0;
    bar[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bar[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;  // produced by GL (foreign queue)
    bar[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    bar[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    bar[0].dstQueueFamilyIndex = b->family;
    bar[0].image = im->img;
    bar[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    bar[1] = bar[0];
    bar[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    bar[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar[1].srcQueueFamilyIndex = bar[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar[1].image = b->scimg[idx];
    v.CmdPipelineBarrier(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         2, bar);
    if (im->w == b->ext.width && im->h == b->ext.height && im->rgba8) {
        VkImageCopy cp{};
        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstSubresource = cp.srcSubresource;
        cp.extent = {im->w, im->h, 1};
        v.CmdCopyImage(c, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b->scimg[idx],
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
    } else {
        VkImageBlit bl{};
        bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bl.dstSubresource = bl.srcSubresource;
        bl.srcOffsets[1] = {(int32_t)im->w, (int32_t)im->h, 1};
        bl.dstOffsets[1] = {(int32_t)b->ext.width, (int32_t)b->ext.height, 1};
        v.CmdBlitImage(c, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b->scimg[idx],
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
    }
    bar[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bar[0].dstAccessMask = 0;
    bar[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    bar[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    bar[0].srcQueueFamilyIndex = b->family;
    bar[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    bar[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar[1].dstAccessMask = 0;
    bar[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    v.CmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0,
                         nullptr, 2, bar);
    v.EndCommandBuffer(c);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = nw;
    si.pWaitSemaphores = waits;
    si.pWaitDstStageMask = stages;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &b->done[k];
    if (v.QueueSubmit(b->queue, 1, &si, b->fence[k]) != VK_SUCCESS) {
        g_m.imageDelete(img);
        return;
    }
    b->held[k] = img;  // returned to the game's buffer queue once the copy finished
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &b->done[k];
    pi.swapchainCount = 1;
    pi.pSwapchains = &b->sc;
    pi.pImageIndices = &idx;
    int64_t ts = 0;
    if (g_m.getTimestamp && g_m.getTimestamp(img, &ts) == 0 && ts > 0) kfg_tls_set(KFG_TLS_PRESENT_TS, ts);
    v.QueuePresentKHR(b->queue, &pi);  // hooked: frame generation happens here
    for (int j = 0; j < RING; j++) release_slot(b, j, false);
}

void on_image(void *ctx, AImageReader *) {
    Bridge *b = (Bridge *)ctx;
    {
        std::lock_guard<std::mutex> lk(b->mu);
        b->pending++;
    }
    b->cv.notify_one();
}

// Destroys everything Vulkan of a bridge (its swapchain disconnects from the window).
void vk_teardown(Bridge *b) {
    if (b->dev) {
        auto &v = b->vk;
        v.DeviceWaitIdle(b->dev);
        for (int k = 0; k < RING; k++) release_slot(b, k, true);
        if (b->sc) v.DestroySwapchainKHR(b->dev, b->sc, nullptr);  // hooked: FG torn down
        for (auto &kv : b->imports) {
            v.DestroyImage(b->dev, kv.second.img, nullptr);
            v.FreeMemory(b->dev, kv.second.mem, nullptr);
            AHardwareBuffer_release(kv.first);
        }
        for (int k = 0; k < RING; k++) {
            v.DestroyFence(b->dev, b->fence[k], nullptr);
            v.DestroySemaphore(b->dev, b->acq[k], nullptr);
            v.DestroySemaphore(b->dev, b->gl[k], nullptr);
            v.DestroySemaphore(b->dev, b->done[k], nullptr);
        }
        if (b->pool) v.DestroyCommandPool(b->dev, b->pool, nullptr);
        v.DestroyDevice(b->dev, nullptr);
    }
    if (b->vsurf) b->vk.DestroySurfaceKHR(b->inst, b->vsurf, nullptr);
    if (b->inst) b->vk.DestroyInstance(b->inst, nullptr);
    b->dev = VK_NULL_HANDLE;
    b->sc = VK_NULL_HANDLE;
    b->vsurf = VK_NULL_HANDLE;
    b->inst = VK_NULL_HANDLE;
    b->imports.clear();
    b->pool = VK_NULL_HANDLE;
}

void bridge_main(Bridge *b) {
    prctl(PR_SET_NAME, "kfg-glbridge");
    b->ok = vk_init(b);
    if (!b->ok && b->tiny) LOGI("gl: window is a placeholder, bridge waits for its real size");
    else if (!b->ok) LOGW("gl: bridge unavailable, frames are dropped until the surface is recreated");
    int64_t retry_t = 0;
    while (!b->stop) {
        bool latest = false;
        if (!b->ok && b->tiny && !b->yielded && !b->yield) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            int64_t now = (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
            if (now - retry_t > 250000000LL) {
                retry_t = now;
                vk_teardown(b);  // surface + instance of the failed attempt
                b->ok = vk_init(b);
                if (b->ok) LOGI("gl: window reached its real size, bridge up");
            }
        }
        {
            std::unique_lock<std::mutex> lk(b->mu);
            b->cv.wait_for(lk, std::chrono::milliseconds(20),
                           [&] { return b->stop.load() || b->pending > 0 || (b->yield.load() && !b->yielded); });
            if (b->stop) break;
            if (b->yield && !b->yielded) {
                lk.unlock();
                vk_teardown(b);  // frees the window for the game's own swapchain
                lk.lock();
                b->ok = false;   // from now on frames are only drained (never blocks the game)
                b->yielded = true;
                b->cv.notify_all();
                LOGI("gl: bridge yielded the window to the game's Vulkan swapchain");
                continue;
            }
            if (!b->pending) {
                for (int j = 0; b->ok && j < RING; j++) release_slot(b, j, false);
                // fallback for swap paths we do not see: pick up whatever is queued
                lk.unlock();
                AImage *img = nullptr;
                int fd = -1;
                if (g_m.acquireLatestAsync && g_m.acquireLatestAsync(b->reader, &img, &fd) == 0 && img) {
                    if (b->ok) present_frame(b, img, fd);
                    else {
                        if (fd >= 0) close(fd);
                        g_m.imageDelete(img);
                    }
                }
                lk.lock();
                continue;
            }
            // a backlog (bridge start-up, a stall) is skipped: only the newest frame matters
            latest = b->pending > 1 && g_m.acquireLatestAsync;
            b->pending = latest ? 0 : b->pending - 1;
        }
        AImage *img = nullptr;
        int fd = -1;
        media_status_t st = latest ? g_m.acquireLatestAsync(b->reader, &img, &fd)
                                   : g_m.acquireNextAsync(b->reader, &img, &fd);
        if (st != 0 || !img) continue;
        if (!b->ok) {
            if (fd >= 0) close(fd);
            g_m.imageDelete(img);
            continue;
        }
        present_frame(b, img, fd);
    }
    vk_teardown(b);
}

// ------------------------------------------------------------------ EGL hooks
EGLSurface hk_createWindowSurface(EGLDisplay, EGLConfig, EGLNativeWindowType, const EGLint *);
EGLSurface hk_createPlatformWindowSurface(EGLDisplay, EGLConfig, void *, const EGLAttrib *);
EGLBoolean hk_swapBuffers(EGLDisplay, EGLSurface);
EGLBoolean hk_destroySurface(EGLDisplay, EGLSurface);

bool should_bridge(EGLDisplay dpy, EGLConfig cfg, ANativeWindow *win) {
    if (!g_cfg.targeted || !g_cfg.gl || !win) return false;
    // a Vulkan game (e.g. Unreal) may also make a short-lived EGL surface on its window:
    // never bridge once the game itself uses Vulkan -- its swapchain gets frame generation
    if (g_kfg_app_vk_instances.load() > 0) {
        LOGI("gl: process renders with Vulkan, EGL surface left alone");
        return false;
    }
    char name[32] = {0};
    pthread_getname_np(pthread_self(), name, sizeof(name));
    if (!strncmp(name, "RenderThread", 12) || !strncmp(name, "hwui", 4)) return false;  // app UI (HWUI)
    EGLint r = 0, g = 0, bl = 0;
    eglGetConfigAttrib(dpy, cfg, EGL_RED_SIZE, &r);
    eglGetConfigAttrib(dpy, cfg, EGL_GREEN_SIZE, &g);
    eglGetConfigAttrib(dpy, cfg, EGL_BLUE_SIZE, &bl);
    bool ok = (r == 8 && g == 8 && bl == 8) || (r == 5 && g == 6 && bl == 5) || (r == 10 && g == 10 && bl == 10);
    return ok && load_mediandk();
}

Bridge *make_bridge(ANativeWindow *win, EGLDisplay dpy, EGLConfig cfg) {
    auto *b = new Bridge();
    b->win = win;
    ANativeWindow_acquire(win);
    b->w = ANativeWindow_getWidth(win);
    b->h = ANativeWindow_getHeight(win);
    EGLint a = 0, r = 8;
    eglGetConfigAttrib(dpy, cfg, EGL_ALPHA_SIZE, &a);
    eglGetConfigAttrib(dpy, cfg, EGL_RED_SIZE, &r);
    int32_t fmt = r == 5 ? AIMAGE_FORMAT_RGB_565 : r == 10 ? AIMAGE_FORMAT_RGBA_1010102
                         : a ? AIMAGE_FORMAT_RGBA_8888 : AIMAGE_FORMAT_RGBX_8888;
    const uint64_t usage = AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT | AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;
    if (b->w <= 0 || b->h <= 0 ||
        g_m.newWithUsage(b->w, b->h, fmt, usage, RING + 2,
                         &b->reader) != 0 ||
        g_m.getWindow(b->reader, &b->rwin) != 0) {
        if (b->reader) g_m.del(b->reader);
        ANativeWindow_release(win);
        delete b;
        return nullptr;
    }
    // No AImageReader listener: the system library would call into this module through a
    // CFI check, and a module loaded outside the dynamic linker (some Zygisk loaders) is not
    // in the CFI shadow -> SEGV_ACCERR in __cfi_slowpath. Frames are announced by our own
    // eglSwapBuffers hook instead (after_swap), with a short polling fallback.
    b->thread = std::thread(bridge_main, b);
    return b;
}

void destroy_bridge(Bridge *b) {
    b->stop = true;
    b->cv.notify_all();
    if (b->thread.joinable()) b->thread.join();
    g_m.del(b->reader);
    ANativeWindow_release(b->win);
    delete b;
}

EGLSurface hk_createWindowSurface(EGLDisplay dpy, EGLConfig cfg, EGLNativeWindowType win, const EGLint *attr) {
    ANativeWindow *w = (ANativeWindow *)win;
    if (!should_bridge(dpy, cfg, w)) return o_createWindowSurface(dpy, cfg, win, attr);
    Bridge *b = make_bridge(w, dpy, cfg);
    if (!b) return o_createWindowSurface(dpy, cfg, win, attr);
    EGLSurface s = o_createWindowSurface(dpy, cfg, (EGLNativeWindowType)b->rwin, attr);
    if (s == EGL_NO_SURFACE) {
        destroy_bridge(b);
        return o_createWindowSurface(dpy, cfg, win, attr);
    }
    b->surface = s;
    std::lock_guard<std::mutex> lk(g_mu);
    g_bridges[s] = b;
    LOGI("gl: game surface %p bridged (%dx%d)", s, b->w, b->h);
    return s;
}

EGLSurface hk_createPlatformWindowSurface(EGLDisplay dpy, EGLConfig cfg, void *win, const EGLAttrib *attr) {
    ANativeWindow *w = (ANativeWindow *)win;
    if (!should_bridge(dpy, cfg, w)) return o_createPlatformWindowSurface(dpy, cfg, win, attr);
    Bridge *b = make_bridge(w, dpy, cfg);
    if (!b) return o_createPlatformWindowSurface(dpy, cfg, win, attr);
    EGLSurface s = o_createPlatformWindowSurface(dpy, cfg, b->rwin, attr);
    if (s == EGL_NO_SURFACE) {
        destroy_bridge(b);
        return o_createPlatformWindowSurface(dpy, cfg, win, attr);
    }
    b->surface = s;
    std::lock_guard<std::mutex> lk(g_mu);
    g_bridges[s] = b;
    LOGI("gl: game surface %p bridged (%dx%d)", s, b->w, b->h);
    return s;
}

EGLSurface hk_createPlatformWindowSurfaceEXT(EGLDisplay dpy, EGLConfig cfg, void *win, const EGLint *attr) {
    ANativeWindow *w = (ANativeWindow *)win;
    if (!o_createPlatformWindowSurfaceEXT) return EGL_NO_SURFACE;
    if (!should_bridge(dpy, cfg, w)) return o_createPlatformWindowSurfaceEXT(dpy, cfg, win, attr);
    Bridge *b = make_bridge(w, dpy, cfg);
    if (!b) return o_createPlatformWindowSurfaceEXT(dpy, cfg, win, attr);
    EGLSurface s = o_createPlatformWindowSurfaceEXT(dpy, cfg, b->rwin, attr);
    if (s == EGL_NO_SURFACE) {
        destroy_bridge(b);
        return o_createPlatformWindowSurfaceEXT(dpy, cfg, win, attr);
    }
    b->surface = s;
    std::lock_guard<std::mutex> lk(g_mu);
    g_bridges[s] = b;
    LOGI("gl: game surface %p bridged via EXT (%dx%d)", s, b->w, b->h);
    return s;
}

EGLBoolean hk_swapBuffersDamage(EGLDisplay dpy, EGLSurface s, EGLint *rects, EGLint n);

// Extension entry points are reached through eglGetProcAddress: hand out our wrappers.
void (*hk_getProcAddress(const char *name))() {
    void (*r)() = o_getProcAddress(name);
    if (!r || !name) return r;
    // the app's own UI renderer (HWUI) never gets our wrappers: system code may call function
    // pointers through a CFI check, which does not know this module
    {
        char tn[32] = {0};
        pthread_getname_np(pthread_self(), tn, sizeof(tn));
        if (!strncmp(tn, "RenderThread", 12) || !strncmp(tn, "hwui", 4)) return r;
    }
    if (!strcmp(name, "eglCreatePlatformWindowSurfaceEXT")) {
        o_createPlatformWindowSurfaceEXT = (PFN_createPlatformWindowSurfaceEXT)r;
        return (void (*)())hk_createPlatformWindowSurfaceEXT;
    }
    if (!strcmp(name, "eglSwapBuffersWithDamageKHR") || !strcmp(name, "eglSwapBuffersWithDamageEXT")) {
        if (!o_swapBuffersDamage) o_swapBuffersDamage = (PFN_swapBuffersDamage)r;
        return (void (*)())hk_swapBuffersDamage;
    }
    if (!strcmp(name, "eglCreatePlatformWindowSurface")) return (void (*)())hk_createPlatformWindowSurface;
    if (!strcmp(name, "eglCreateWindowSurface")) return (void (*)())hk_createWindowSurface;
    if (!strcmp(name, "eglSwapBuffers")) return (void (*)())hk_swapBuffers;
    if (!strcmp(name, "eglDestroySurface")) return (void (*)())hk_destroySurface;
    return r;
}

EGLBoolean hk_destroySurface(EGLDisplay dpy, EGLSurface s) {
    Bridge *b = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_bridges.find(s);
        if (it != g_bridges.end()) {
            b = it->second;
            g_bridges.erase(it);
        }
    }
    EGLBoolean r = o_destroySurface(dpy, s);
    if (b) destroy_bridge(b);
    return r;
}

// swap interval of the calling thread (default 1 when never set)
int swap_interval() {
    int64_t v = kfg_tls_get(KFG_TLS_SWAP_INTERVAL);
    return v == 0 ? 1 : (int)(v - 1000);
}

EGLBoolean hk_swapInterval(EGLDisplay dpy, EGLint i) {
    kfg_tls_set(KFG_TLS_SWAP_INTERVAL, (int64_t)i + 1000);  // offset: 0 means "never set"
    return o_swapInterval(dpy, i);
}

// The image reader never blocks the game like a vsync'd window would, so swap interval
// >= 1 is emulated: the game is paced to the display refresh (or a fraction of it).
void after_swap(EGLSurface s) {
    Bridge *b;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_bridges.find(s);
        if (it == g_bridges.end()) return;
        b = it->second;
    }
    on_image(b, nullptr);  // the game just queued a frame into the reader
    const int t_interval = swap_interval();
    if (t_interval <= 0) return;
    int64_t period = b->refresh * t_interval;
    int64_t now = now_ns();
    if (b->next_swap > now) {
        timespec ts{(time_t)(b->next_swap / 1000000000LL), (long)(b->next_swap % 1000000000LL)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        b->next_swap += period;
    } else {
        b->next_swap = now + period;
    }
}

EGLBoolean hk_swapBuffers(EGLDisplay dpy, EGLSurface s) {
    EGLBoolean r = o_swapBuffers(dpy, s);
    after_swap(s);
    return r;
}

EGLBoolean hk_swapBuffersDamage(EGLDisplay dpy, EGLSurface s, EGLint *rects, EGLint n) {
    EGLBoolean r = o_swapBuffersDamage(dpy, s, rects, n);
    after_swap(s);
    return r;
}

} // namespace

bool kfg_install_gl_hooks() {
    void *h = dlopen("libEGL.so", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libEGL.so", RTLD_NOW);
    if (!h) return false;
    int ok = 0;
    auto hook = [&](const char *sym, void *rep, void **orig) {
        void *p = dlsym(h, sym);
        if (!p) return;
        if (a64_hook(p, rep, orig)) ok++;
        else {
            *orig = p;
            LOGW("gl: hook %s failed", sym);
        }
    };
    hook("eglCreateWindowSurface", (void *)hk_createWindowSurface, (void **)&o_createWindowSurface);
    hook("eglCreatePlatformWindowSurface", (void *)hk_createPlatformWindowSurface,
         (void **)&o_createPlatformWindowSurface);
    hook("eglDestroySurface", (void *)hk_destroySurface, (void **)&o_destroySurface);
    hook("eglSwapBuffers", (void *)hk_swapBuffers, (void **)&o_swapBuffers);
    hook("eglSwapBuffersWithDamageKHR", (void *)hk_swapBuffersDamage, (void **)&o_swapBuffersDamage);
    hook("eglSwapInterval", (void *)hk_swapInterval, (void **)&o_swapInterval);
    hook("eglGetProcAddress", (void *)hk_getProcAddress, (void **)&o_getProcAddress);
    LOGI("gl hooks: %d installed", ok);
    return o_createWindowSurface && o_swapBuffers && o_destroySurface;
}


// Called before the game creates a Vulkan surface: a bridge on the same window steps aside
// (synchronously -- only one producer may be connected to a window).
void kfg_gl_yield_window(ANativeWindow *) {
    std::vector<Bridge *> hit;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        // the game renders with its own Vulkan swapchain from now on: every bridge steps
        // aside (an Unreal title's start-up EGL surface may sit on another window)
        for (auto &kv : g_bridges)
            hit.push_back(kv.second);
    }
    for (Bridge *b : hit) {
        std::unique_lock<std::mutex> lk(b->mu);
        b->yield = true;
        b->cv.notify_all();
        b->cv.wait_for(lk, std::chrono::milliseconds(1500), [&] { return b->yielded || b->stop.load(); });
    }
}
