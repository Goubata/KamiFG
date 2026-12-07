// Vulkan interception without a loader layer: libvulkan's exported entry points are
// inline-hooked, and every function handed out by vkGet{Instance,Device}ProcAddr for
// the calls we care about is replaced by our wrapper. Real driver functions are always
// obtained through the original vkGet*ProcAddr.
#include <android/native_window.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/uio.h>
#include <unistd.h>
#include <time.h>
#include <algorithm>
#include <shared_mutex>
#include <string.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "a64hook.h"
#include "fg.h"
#include "log.h"

// Vulkan instances created by the application itself (see fg.h)
std::atomic<int> g_kfg_app_vk_instances{0};
// present paths: total, unknown queue, unknown swapchain / no FG, FG inactive, several swapchains
std::atomic<uint32_t> g_kfg_present_paths[5];

namespace {

std::shared_mutex g_mu;
std::unordered_map<VkInstance, InstanceData *> g_inst;
std::unordered_map<VkPhysicalDevice, InstanceData *> g_phys;
std::unordered_map<VkDevice, DeviceData *> g_dev;
struct QueueInfo {
    DeviceData *dd;
    uint32_t family;
};
std::unordered_map<VkQueue, QueueInfo> g_queue;
struct ScInfo {
    DeviceData *dd;
    FgSwapchain *fs;
};
std::unordered_map<VkSwapchainKHR, ScInfo> g_sc;
std::unordered_map<VkSurfaceKHR, ANativeWindow *> g_surf;

#define ORIG(n) PFN_vk##n o_##n = nullptr;
ORIG(GetInstanceProcAddr)
ORIG(GetDeviceProcAddr)
ORIG(CreateInstance)
ORIG(DestroyInstance)
ORIG(EnumeratePhysicalDevices)
ORIG(CreateDevice)
ORIG(DestroyDevice)
ORIG(GetDeviceQueue)
ORIG(GetDeviceQueue2)
ORIG(CreateAndroidSurfaceKHR)
ORIG(DestroySurfaceKHR)
ORIG(CreateSwapchainKHR)
ORIG(DestroySwapchainKHR)
ORIG(QueuePresentKHR)
ORIG(AcquireNextImageKHR)
ORIG(AcquireNextImage2KHR)
ORIG(QueueSubmit)
ORIG(QueueSubmit2)
ORIG(QueueWaitIdle)
ORIG(QueueBindSparse)
ORIG(CreateImage)
ORIG(DestroyImage)
ORIG(CreateImageView)
ORIG(DestroyImageView)
ORIG(CreateFramebuffer)
ORIG(DestroyFramebuffer)
ORIG(CreateRenderPass)
ORIG(CreateRenderPass2)
ORIG(CmdBeginRenderPass)
ORIG(CmdBeginRenderPass2)
ORIG(CmdEndRenderPass)
ORIG(CmdEndRenderPass2)
ORIG(CmdBeginRendering)
ORIG(CmdEndRendering)
#undef ORIG

template <class M, class K> auto find_in(M &m, const K &k) -> decltype(m.begin()->second) {
    std::shared_lock<std::shared_mutex> lk(g_mu);
    auto it = m.find(k);
    return it == m.end() ? nullptr : it->second;
}

InstanceData *inst_of_phys(VkPhysicalDevice p) { return find_in(g_phys, p); }
DeviceData *dev_of(VkDevice d) { return find_in(g_dev, d); }

bool queue_info(VkQueue q, QueueInfo *out) {
    std::shared_lock<std::shared_mutex> lk(g_mu);
    auto it = g_queue.find(q);
    if (it == g_queue.end()) return false;
    *out = it->second;
    return true;
}

bool sc_info(VkSwapchainKHR s, ScInfo *out) {
    std::shared_lock<std::shared_mutex> lk(g_mu);
    auto it = g_sc.find(s);
    if (it == g_sc.end()) return false;
    *out = it->second;
    return true;
}

PFN_vkVoidFunction intercept(const char *name);

// ------------------------------------------------------------------ hooks
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hk_GetInstanceProcAddr(VkInstance inst, const char *name) {
    PFN_vkVoidFunction r = o_GetInstanceProcAddr(inst, name);
    if (!r || !name) return r;
    PFN_vkVoidFunction mine = intercept(name);
    return mine ? mine : r;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hk_GetDeviceProcAddr(VkDevice dev, const char *name) {
    PFN_vkVoidFunction r = o_GetDeviceProcAddr(dev, name);
    if (!r || !name) return r;
    PFN_vkVoidFunction mine = intercept(name);
    return mine ? mine : r;
}

void load_instance_fns(InstanceData *id) {
#define L(n) id->fn.n = (PFN_vk##n)o_GetInstanceProcAddr(id->instance, "vk" #n);
    KFG_INSTANCE_FUNCS(L)
#undef L
}

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateInstance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a,
                                                 VkInstance *out) {
    VkResult r = o_CreateInstance(ci, a, out);
    if (r != VK_SUCCESS) return r;
    auto *id = new InstanceData();
    id->instance = *out;
    if (ci->pApplicationInfo) {
        const char *n = ci->pApplicationInfo->pApplicationName;
        id->framework = n && strcmp(n, "android framework") == 0;
        id->bridge = n && strcmp(n, "kamifg-glbridge") == 0;
        id->api_version = ci->pApplicationInfo->apiVersion;
    }
    load_instance_fns(id);
    if (!id->framework && !id->bridge) g_kfg_app_vk_instances++;
    std::unique_lock<std::shared_mutex> lk(g_mu);
    g_inst[*out] = id;
    LOGD("vk: instance %p%s", (void *)*out, id->framework ? " (framework)" : "");
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_DestroyInstance(VkInstance inst, const VkAllocationCallbacks *a) {
    InstanceData *id = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        auto it = g_inst.find(inst);
        if (it != g_inst.end()) {
            id = it->second;
            g_inst.erase(it);
            for (auto p = g_phys.begin(); p != g_phys.end();)
                p = p->second == id ? g_phys.erase(p) : std::next(p);
        }
    }
    if (id && id->fn.DestroyInstance) id->fn.DestroyInstance(inst, a);
    else o_DestroyInstance(inst, a);
    delete id;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_EnumeratePhysicalDevices(VkInstance inst, uint32_t *count, VkPhysicalDevice *out) {
    InstanceData *id = find_in(g_inst, inst);
    VkResult r = id && id->fn.EnumeratePhysicalDevices ? id->fn.EnumeratePhysicalDevices(inst, count, out)
                                                        : o_EnumeratePhysicalDevices(inst, count, out);
    if (id && out && r >= 0) {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        for (uint32_t i = 0; i < *count; i++) g_phys[out[i]] = id;
    }
    return r;
}

bool has_ext(const std::vector<VkExtensionProperties> &v, const char *name) {
    for (auto &e : v)
        if (!strcmp(e.extensionName, name)) return true;
    return false;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci,
                                               const VkAllocationCallbacks *a, VkDevice *out) {
    InstanceData *id = inst_of_phys(phys);
    if (!id || id->framework || !g_cfg.targeted) return o_CreateDevice(phys, ci, a, out);
    auto &fi = id->fn;

    uint32_t nf = 0;
    fi.GetPhysicalDeviceQueueFamilyProperties(phys, &nf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nf);
    fi.GetPhysicalDeviceQueueFamilyProperties(phys, &nf, qf.data());
    uint32_t fam = UINT32_MAX;
    for (uint32_t i = 0; i < nf; i++)
        if ((qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            fam = i;
            break;
        }
    if (fam == UINT32_MAX) return o_CreateDevice(phys, ci, a, out);

    // queues: request one extra queue in the graphics family when possible
    std::vector<VkDeviceQueueCreateInfo> qci(ci->pQueueCreateInfos, ci->pQueueCreateInfos + ci->queueCreateInfoCount);
    std::vector<float> prios;
    uint32_t our_index = 0;
    bool shared = false;
    bool found = false;
    for (auto &q : qci) {
        if (q.queueFamilyIndex != fam || q.flags) continue;
        found = true;
        if (q.queueCount < qf[fam].queueCount) {
            prios.assign(q.pQueuePriorities, q.pQueuePriorities + q.queueCount);
            prios.push_back(1.0f);
            our_index = q.queueCount;
            q.queueCount += 1;
            q.pQueuePriorities = prios.data();
        } else {
            shared = true;
            our_index = 0;
        }
        break;
    }
    static const float one = 1.0f;
    if (!found) {
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = fam;
        q.queueCount = 1;
        q.pQueuePriorities = &one;
        qci.push_back(q);
    }

    // extensions
    uint32_t ne = 0;
    fi.EnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    fi.EnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
    std::vector<const char *> en(ci->ppEnabledExtensionNames, ci->ppEnabledExtensionNames + ci->enabledExtensionCount);
    bool dt = has_ext(exts, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    if (dt) {
        bool already = false;
        for (const char *e : en)
            if (!strcmp(e, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME)) already = true;
        if (!already) en.push_back(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    }

    VkDeviceCreateInfo mod = *ci;
    mod.queueCreateInfoCount = (uint32_t)qci.size();
    mod.pQueueCreateInfos = qci.data();
    mod.enabledExtensionCount = (uint32_t)en.size();
    mod.ppEnabledExtensionNames = en.data();
    VkResult r = o_CreateDevice(phys, &mod, a, out);
    bool usable = true;
    if (r != VK_SUCCESS) {
        LOGW("vk: modified vkCreateDevice failed (%d), retrying unmodified", r);
        r = o_CreateDevice(phys, ci, a, out);
        usable = false;
        if (r != VK_SUCCESS) return r;
    }

    auto *dd = new DeviceData();
    dd->device = *out;
    dd->phys = phys;
    dd->inst = id;
    dd->framework = id->framework;
#define L(n) dd->fn.n = (PFN_vk##n)o_GetDeviceProcAddr(*out, "vk" #n);
    KFG_DEVICE_FUNCS(L)
#undef L
    dd->family = fam;
    dd->shared_queue = shared;
    dd->display_timing = dt && usable;
    fi.GetPhysicalDeviceMemoryProperties(phys, &dd->mem);
    fi.GetPhysicalDeviceProperties(phys, &dd->props);
    VkFormatProperties fp{};
    fi.GetPhysicalDeviceFormatProperties(phys, VK_FORMAT_R8_UNORM, &fp);
    dd->storage_r8 = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    if (usable) {
        dd->fn.GetDeviceQueue(*out, fam, our_index, &dd->queue);
        dd->usable = dd->queue != VK_NULL_HANDLE;
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        g_dev[*out] = dd;
        if (dd->queue && !shared) g_queue[dd->queue] = {dd, fam};
    }
    if (dd->usable) gd_set_device(dd);
    LOGI("vk: device %p on '%s' family=%u queue=%u%s timing=%d r8=%d", (void *)*out, dd->props.deviceName, fam,
         our_index, shared ? " (shared)" : " (private)", dd->display_timing, dd->storage_r8);
    return r;
}

void destroy_swapchains_of(DeviceData *dd) {
    std::vector<FgSwapchain *> v;
    {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        for (auto it = g_sc.begin(); it != g_sc.end();) {
            if (it->second.dd == dd) {
                if (it->second.fs) v.push_back(it->second.fs);
                it = g_sc.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto *fs : v) fg_swapchain_destroy(fs);
}

VKAPI_ATTR void VKAPI_CALL hk_DestroyDevice(VkDevice dev, const VkAllocationCallbacks *a) {
    DeviceData *dd = dev_of(dev);
    if (!dd) return o_DestroyDevice(dev, a);
    destroy_swapchains_of(dd);
    gd_device_destroyed(dd);
    {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        g_dev.erase(dev);
        for (auto it = g_queue.begin(); it != g_queue.end();)
            it = it->second.dd == dd ? g_queue.erase(it) : std::next(it);
    }
    dd->fn.DestroyDevice(dev, a);
    delete dd;
}

VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue(VkDevice dev, uint32_t fam, uint32_t idx, VkQueue *q) {
    DeviceData *dd = dev_of(dev);
    if (!dd) return o_GetDeviceQueue(dev, fam, idx, q);
    dd->fn.GetDeviceQueue(dev, fam, idx, q);
    if (*q) {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        g_queue[*q] = {dd, fam};
    }
}

VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue2(VkDevice dev, const VkDeviceQueueInfo2 *info, VkQueue *q) {
    DeviceData *dd = dev_of(dev);
    if (!dd || !dd->fn.GetDeviceQueue2) return o_GetDeviceQueue2(dev, info, q);
    dd->fn.GetDeviceQueue2(dev, info, q);
    if (*q) {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        g_queue[*q] = {dd, info->queueFamilyIndex};
    }
}

// Reads memory that may not be mapped without faulting (process_vm_readv on ourselves).
bool safe_read(const void *src, void *dst, size_t n) {
    iovec l{dst, n}, r{const_cast<void *>(src), n};
    return process_vm_readv(getpid(), &l, 1, &r, 1, 0) == (ssize_t)n;
}

// Fallback when the surface was not seen being created (some games reach the driver's
// vkCreateAndroidSurfaceKHR without passing our hook): the platform loader's VkSurfaceKHR is
// a pointer to its Surface object, whose first member is the sp<ANativeWindow>. Accepted
// only if that points at a real ANativeWindow (magic '_wnd' and matching struct version).
ANativeWindow *window_from_loader_surface(VkSurfaceKHR surf) {
    void *p = (void *)(uintptr_t)surf;
    ANativeWindow *w = nullptr;
    if (!p || !safe_read(p, &w, sizeof(w)) || !w) return nullptr;
    int32_t hdr[2] = {0, 0};  // android_native_base_t { int magic; int version; ... }
    if (!safe_read(w, hdr, sizeof(hdr))) return nullptr;
    const int32_t kMagic = ('_' << 24) | ('w' << 16) | ('n' << 8) | 'd';
    if (hdr[0] != kMagic || hdr[1] < 64 || hdr[1] > 4096) return nullptr;
    return w;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateAndroidSurfaceKHR(VkInstance inst, const VkAndroidSurfaceCreateInfoKHR *ci,
                                                          const VkAllocationCallbacks *a, VkSurfaceKHR *out) {
    InstanceData *id = find_in(g_inst, inst);
    if (ci && ci->window && !(id && (id->bridge || id->framework))) kfg_gl_yield_window(ci->window);
    VkResult r = id && id->fn.CreateAndroidSurfaceKHR ? id->fn.CreateAndroidSurfaceKHR(inst, ci, a, out)
                                                       : o_CreateAndroidSurfaceKHR(inst, ci, a, out);
    if (r == VK_SUCCESS && ci->window) {
        ANativeWindow_acquire(ci->window);
        std::unique_lock<std::shared_mutex> lk(g_mu);
        g_surf[*out] = ci->window;
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_DestroySurfaceKHR(VkInstance inst, VkSurfaceKHR s, const VkAllocationCallbacks *a) {
    ANativeWindow *w = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        auto it = g_surf.find(s);
        if (it != g_surf.end()) {
            w = it->second;
            g_surf.erase(it);
        }
    }
    InstanceData *id = find_in(g_inst, inst);
    if (id && id->fn.DestroySurfaceKHR) id->fn.DestroySurfaceKHR(inst, s, a);
    else o_DestroySurfaceKHR(inst, s, a);
    if (w) ANativeWindow_release(w);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSwapchainKHR(VkDevice dev, const VkSwapchainCreateInfoKHR *ci,
                                                     const VkAllocationCallbacks *a, VkSwapchainKHR *out) {
    DeviceData *dd = dev_of(dev);
    if (!dd) return o_CreateSwapchainKHR(dev, ci, a, out);
    if (!dd->usable || dd->framework || !g_cfg.targeted) return dd->fn.CreateSwapchainKHR(dev, ci, a, out);
    g_kfg_sc_w = ci->imageExtent.width;
    g_kfg_sc_h = ci->imageExtent.height;
    // retire FG state of the old swapchain before the new one takes over the surface
    if (ci->oldSwapchain) {
        FgSwapchain *old = nullptr;
        {
            std::unique_lock<std::shared_mutex> lk(g_mu);
            auto it = g_sc.find(ci->oldSwapchain);
            if (it != g_sc.end()) {
                old = it->second.fs;
                it->second.fs = nullptr;
            }
        }
        if (old) fg_swapchain_destroy(old);
    }
    VkSwapchainCreateInfoKHR mod = *ci;
    fg_adjust_swapchain_info(dd, &mod);
    VkResult r = dd->fn.CreateSwapchainKHR(dev, &mod, a, out);
    bool modified = true;
    if (r != VK_SUCCESS) {
        LOGW("vk: modified swapchain failed (%d), retrying unmodified", r);
        r = dd->fn.CreateSwapchainKHR(dev, ci, a, out);
        modified = false;
        if (r != VK_SUCCESS) return r;
    }
    FgSwapchain *fs = nullptr;
    if (modified) {
        ANativeWindow *win = kfg_window_of_surface(ci->surface);
        const char *src = "hooked surface";
        if (!win && (win = window_from_loader_surface(ci->surface))) {
            src = "loader surface";
            ANativeWindow_acquire(win);
            std::unique_lock<std::shared_mutex> lk(g_mu);
            g_surf[ci->surface] = win;
        }
        if (!win) src = "unknown (no HDR / rate vote)";
        else if (src[0] == 'h' && window_from_loader_surface(ci->surface) != win) src = "hooked surface (loader layout differs)";
        LOGI("vk: swapchain window %p from %s", (void *)win, src);
        fs = fg_swapchain_create(dd, *out, &mod, win);
    }
    std::unique_lock<std::shared_mutex> lk(g_mu);
    g_sc[*out] = {dd, fs};
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_DestroySwapchainKHR(VkDevice dev, VkSwapchainKHR sc, const VkAllocationCallbacks *a) {
    DeviceData *dd = dev_of(dev);
    if (!dd) return o_DestroySwapchainKHR(dev, sc, a);
    FgSwapchain *fs = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_mu);
        auto it = g_sc.find(sc);
        if (it != g_sc.end()) {
            fs = it->second.fs;
            g_sc.erase(it);
        }
    }
    if (fs) fg_swapchain_destroy(fs);
    dd->fn.DestroySwapchainKHR(dev, sc, a);
}

int64_t mono_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// App acquire on an FG swapchain: serialised with the pacer, in fixed slices.
template <class F> VkResult sliced_acquire(FgSwapchain *fs, uint64_t timeout, F &&attempt) {
    const int64_t deadline = timeout == UINT64_MAX ? INT64_MAX : mono_ns() + (int64_t)std::min<uint64_t>(timeout, INT64_MAX / 2);
    for (;;) {
        VkResult r;
        {
            std::lock_guard<std::mutex> lk(fg_swapchain_lock(fs));
            uint64_t slice = timeout == 0 ? 0 : KFG_ACQUIRE_SLICE_NS;
            r = attempt(slice);
        }
        if (r != VK_TIMEOUT && r != VK_NOT_READY) return r;
        if (timeout == 0) return VK_NOT_READY;
        if (mono_ns() >= deadline) return VK_TIMEOUT;
        sched_yield();  // let the pacer take the lock between slices
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImageKHR(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem,
                                                      VkFence fence, uint32_t *idx) {
    DeviceData *dd = dev_of(dev);
    if (!dd) return o_AcquireNextImageKHR(dev, sc, timeout, sem, fence, idx);
    ScInfo si;
    if (!sc_info(sc, &si) || !si.fs) return dd->fn.AcquireNextImageKHR(dev, sc, timeout, sem, fence, idx);
    const int64_t t0 = mono_ns();
    VkResult r = sliced_acquire(si.fs, timeout,
                                [&](uint64_t slice) { return dd->fn.AcquireNextImageKHR(dev, sc, slice, sem, fence, idx); });
    if (r >= 0 && r != VK_TIMEOUT && r != VK_NOT_READY) fg_note_acquire(si.fs, *idx, t0);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImage2KHR(VkDevice dev, const VkAcquireNextImageInfoKHR *ai, uint32_t *idx) {
    DeviceData *dd = dev_of(dev);
    if (!dd || !dd->fn.AcquireNextImage2KHR) return o_AcquireNextImage2KHR(dev, ai, idx);
    ScInfo si;
    if (!sc_info(ai->swapchain, &si) || !si.fs) return dd->fn.AcquireNextImage2KHR(dev, ai, idx);
    const int64_t t0 = mono_ns();
    VkResult r = sliced_acquire(si.fs, ai->timeout, [&](uint64_t slice) {
        VkAcquireNextImageInfoKHR a = *ai;
        a.timeout = slice;
        return dd->fn.AcquireNextImage2KHR(dev, &a, idx);
    });
    if (r >= 0 && r != VK_TIMEOUT && r != VK_NOT_READY) fg_note_acquire(si.fs, *idx, t0);
    return r;
}

void note_path(int k, const char *what, VkQueue q, const VkPresentInfoKHR *pi) {
    if (g_kfg_present_paths[k]++ == 0)
        LOGW("vk: present not handled (%s): queue %p swapchains %u first %p", what, (void *)q, pi->swapchainCount,
             pi->swapchainCount ? (void *)pi->pSwapchains[0] : nullptr);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueuePresentKHR(VkQueue q, const VkPresentInfoKHR *pi) {
    g_kfg_present_paths[0]++;
    QueueInfo qi;
    if (!queue_info(q, &qi)) {
        note_path(1, "unknown queue", q, pi);
        return o_QueuePresentKHR(q, pi);
    }
    DeviceData *dd = qi.dd;

    // collect fences of VK_EXT_swapchain_maintenance1 (signalled by us below)
    const VkSwapchainPresentFenceInfoEXT *fences = nullptr;
    for (auto *p = (const VkBaseInStructure *)pi->pNext; p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT)
            fences = (const VkSwapchainPresentFenceInfoEXT *)p;

    if (pi->swapchainCount == 1) {
        ScInfo si;
        if (sc_info(pi->pSwapchains[0], &si) && si.fs && fg_swapchain_active(si.fs)) {
            VkResult r = fg_swapchain_present(si.fs, q, qi.family, pi->pImageIndices[0], pi->waitSemaphoreCount,
                                              pi->pWaitSemaphores);
            if (pi->pResults) pi->pResults[0] = r;
            if (fences && fences->pFences && fences->pFences[0]) {
                std::unique_lock<std::mutex> ql(dd->queue_mu, std::defer_lock);
                if (dd->shared_queue && q == dd->queue) ql.lock();
                dd->fn.QueueSubmit(q, 0, nullptr, fences->pFences[0]);
            }
            return r;
        }
        if (!sc_info(pi->pSwapchains[0], &si) || !si.fs) note_path(2, "swapchain without FG", q, pi);
        else note_path(3, "FG inactive", q, pi);
    } else {
        note_path(4, "several swapchains", q, pi);
    }
    // not ours (or several swapchains at once): forward, serialised with our pacers
    std::vector<FgSwapchain *> locked;
    for (uint32_t i = 0; i < pi->swapchainCount; i++) {
        ScInfo si;
        if (sc_info(pi->pSwapchains[i], &si) && si.fs) locked.push_back(si.fs);
    }
    for (auto *fs : locked) fg_swapchain_lock(fs).lock();
    VkResult r;
    {
        std::unique_lock<std::mutex> ql(dd->queue_mu, std::defer_lock);
        if (dd->shared_queue && q == dd->queue) ql.lock();
        r = dd->fn.QueuePresentKHR(q, pi);
    }
    for (auto it = locked.rbegin(); it != locked.rend(); ++it) fg_swapchain_lock(*it).unlock();
    return r;
}

// Queue submission wrappers: only needed to serialise with our pacer when we had to
// share the application's queue.
template <class F> auto with_queue(VkQueue q, F &&fn) {
    QueueInfo qi;
    bool known = queue_info(q, &qi);
    if (known && qi.dd->shared_queue && q == qi.dd->queue) {
        std::lock_guard<std::mutex> lk(qi.dd->queue_mu);
        return fn(known ? qi.dd : nullptr);
    }
    return fn(known ? qi.dd : nullptr);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence fence) {
    return with_queue(q, [&](DeviceData *dd) {
        return dd ? dd->fn.QueueSubmit(q, n, si, fence) : o_QueueSubmit(q, n, si, fence);
    });
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2 *si, VkFence fence) {
    return with_queue(q, [&](DeviceData *dd) {
        PFN_vkQueueSubmit2 fn = dd ? (dd->fn.QueueSubmit2 ? dd->fn.QueueSubmit2 : dd->fn.QueueSubmit2KHR) : o_QueueSubmit2;
        return fn ? fn(q, n, si, fence) : VK_ERROR_FEATURE_NOT_PRESENT;
    });
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueueWaitIdle(VkQueue q) {
    return with_queue(q, [&](DeviceData *dd) { return dd ? dd->fn.QueueWaitIdle(q) : o_QueueWaitIdle(q); });
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueueBindSparse(VkQueue q, uint32_t n, const VkBindSparseInfo *bi, VkFence fence) {
    return with_queue(q, [&](DeviceData *dd) {
        return dd ? dd->fn.QueueBindSparse(q, n, bi, fence) : o_QueueBindSparse(q, n, bi, fence);
    });
}

// ---- game depth capture (see game_depth.cpp). Every hook passes straight through unless the
// lighting effects are on for this game.
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImage(VkDevice d, const VkImageCreateInfo *ci, const VkAllocationCallbacks *a,
                                              VkImage *out) {
    if (!ci || !gd_enabled() || !gd_is_depth(ci->format)) return o_CreateImage(d, ci, a, out);
    VkImageCreateInfo m = *ci;
    const bool adj = gd_adjust_image(&m);
    VkResult r = o_CreateImage(d, adj ? &m : ci, a, out);
    if (r != VK_SUCCESS && adj) r = o_CreateImage(d, ci, a, out);  // refused with the extra usage: as asked
    else if (r == VK_SUCCESS && adj) gd_image_created(*out, &m);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks *a) {
    if (i) gd_image_destroyed(i);
    o_DestroyImage(d, i, a);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImageView(VkDevice d, const VkImageViewCreateInfo *ci, const VkAllocationCallbacks *a,
                                                  VkImageView *out) {
    VkResult r = o_CreateImageView(d, ci, a, out);
    if (r == VK_SUCCESS && ci && gd_enabled() && gd_is_depth(ci->format)) gd_view_created(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks *a) {
    if (v) gd_view_destroyed(v);
    o_DestroyImageView(d, v, a);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateFramebuffer(VkDevice d, const VkFramebufferCreateInfo *ci,
                                                    const VkAllocationCallbacks *a, VkFramebuffer *out) {
    VkResult r = o_CreateFramebuffer(d, ci, a, out);
    if (r == VK_SUCCESS && ci && gd_enabled()) gd_framebuffer_created(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyFramebuffer(VkDevice d, VkFramebuffer f, const VkAllocationCallbacks *a) {
    if (f) gd_framebuffer_destroyed(f);
    o_DestroyFramebuffer(d, f, a);
}

// depth attachments are stored at the end of the pass (instead of discarded) so they can be copied
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass(VkDevice d, const VkRenderPassCreateInfo *ci,
                                                   const VkAllocationCallbacks *a, VkRenderPass *out) {
    if (!ci || !gd_enabled()) return o_CreateRenderPass(d, ci, a, out);
    std::vector<VkAttachmentDescription> at(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
    int datt = -1;
    VkImageLayout fin = VK_IMAGE_LAYOUT_UNDEFINED;
    for (uint32_t i = 0; i < ci->subpassCount && datt < 0; i++)
        if (ci->pSubpasses[i].pDepthStencilAttachment && ci->pSubpasses[i].pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED)
            datt = (int)ci->pSubpasses[i].pDepthStencilAttachment->attachment;
    if (datt >= 0 && datt < (int)at.size() && gd_is_depth(at[datt].format) && at[datt].samples == VK_SAMPLE_COUNT_1_BIT) {
        at[datt].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        fin = at[datt].finalLayout;
    } else {
        datt = -1;
    }
    VkRenderPassCreateInfo m = *ci;
    m.pAttachments = at.data();
    VkResult r = o_CreateRenderPass(d, &m, a, out);
    if (r == VK_SUCCESS && datt >= 0) gd_renderpass_created(*out, datt, fin);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2(VkDevice d, const VkRenderPassCreateInfo2 *ci,
                                                    const VkAllocationCallbacks *a, VkRenderPass *out) {
    if (!ci || !gd_enabled()) return o_CreateRenderPass2(d, ci, a, out);
    std::vector<VkAttachmentDescription2> at(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
    int datt = -1;
    VkImageLayout fin = VK_IMAGE_LAYOUT_UNDEFINED;
    for (uint32_t i = 0; i < ci->subpassCount && datt < 0; i++)
        if (ci->pSubpasses[i].pDepthStencilAttachment && ci->pSubpasses[i].pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED)
            datt = (int)ci->pSubpasses[i].pDepthStencilAttachment->attachment;
    if (datt >= 0 && datt < (int)at.size() && gd_is_depth(at[datt].format) && at[datt].samples == VK_SAMPLE_COUNT_1_BIT) {
        at[datt].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        fin = at[datt].finalLayout;
    } else {
        datt = -1;
    }
    VkRenderPassCreateInfo2 m = *ci;
    m.pAttachments = at.data();
    VkResult r = o_CreateRenderPass2(d, &m, a, out);
    if (r == VK_SUCCESS && datt >= 0) gd_renderpass_created(*out, datt, fin);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, VkSubpassContents c) {
    if (bi && gd_enabled()) gd_begin_pass(cb, bi->renderPass, bi->framebuffer);
    o_CmdBeginRenderPass(cb, bi, c);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, const VkSubpassBeginInfo *si) {
    if (bi && gd_enabled()) gd_begin_pass(cb, bi->renderPass, bi->framebuffer);
    o_CmdBeginRenderPass2(cb, bi, si);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass(VkCommandBuffer cb) {
    o_CmdEndRenderPass(cb);
    if (gd_enabled()) gd_end_pass(cb);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo *ei) {
    o_CmdEndRenderPass2(cb, ei);
    if (gd_enabled()) gd_end_pass(cb);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo *ri) {
    if (!ri || !gd_enabled() || !ri->pDepthAttachment || !ri->pDepthAttachment->imageView ||
        (ri->flags & VK_RENDERING_RESUMING_BIT))
        return o_CmdBeginRendering(cb, ri);
    VkRenderingAttachmentInfo da = *ri->pDepthAttachment;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo m = *ri;
    m.pDepthAttachment = &da;
    gd_begin_rendering(cb, da.imageView, da.imageLayout);
    o_CmdBeginRendering(cb, &m);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRendering(VkCommandBuffer cb) {
    o_CmdEndRendering(cb);
    if (gd_enabled()) gd_end_pass(cb);
}

struct Entry {
    const char *name;
    PFN_vkVoidFunction fn;
};
#define E(n) {"vk" #n, (PFN_vkVoidFunction)hk_##n}
const Entry kIntercepts[] = {
    E(GetInstanceProcAddr), E(GetDeviceProcAddr), E(CreateInstance), E(DestroyInstance),
    E(EnumeratePhysicalDevices), E(CreateDevice), E(DestroyDevice), E(GetDeviceQueue), E(GetDeviceQueue2),
    E(CreateAndroidSurfaceKHR), E(DestroySurfaceKHR), E(CreateSwapchainKHR), E(DestroySwapchainKHR),
    E(QueuePresentKHR), E(AcquireNextImageKHR), E(AcquireNextImage2KHR), E(QueueSubmit), E(QueueSubmit2), E(QueueWaitIdle), E(QueueBindSparse),
    {"vkQueueSubmit2KHR", (PFN_vkVoidFunction)hk_QueueSubmit2},
    {"vkGetDeviceQueue2KHR", (PFN_vkVoidFunction)hk_GetDeviceQueue2},
    {"vkAcquireNextImage2KHX", (PFN_vkVoidFunction)hk_AcquireNextImage2KHR},
    E(CreateImage), E(DestroyImage), E(CreateImageView), E(DestroyImageView), E(CreateFramebuffer),
    E(DestroyFramebuffer), E(CreateRenderPass), E(CreateRenderPass2), E(CmdBeginRenderPass), E(CmdBeginRenderPass2),
    E(CmdEndRenderPass), E(CmdEndRenderPass2), E(CmdBeginRendering), E(CmdEndRendering),
    {"vkCreateRenderPass2KHR", (PFN_vkVoidFunction)hk_CreateRenderPass2},
    {"vkCmdBeginRenderPass2KHR", (PFN_vkVoidFunction)hk_CmdBeginRenderPass2},
    {"vkCmdEndRenderPass2KHR", (PFN_vkVoidFunction)hk_CmdEndRenderPass2},
    {"vkCmdBeginRenderingKHR", (PFN_vkVoidFunction)hk_CmdBeginRendering},
    {"vkCmdEndRenderingKHR", (PFN_vkVoidFunction)hk_CmdEndRendering},
};
#undef E

PFN_vkVoidFunction intercept(const char *name) {
    if (name[0] != 'v' || name[1] != 'k') return nullptr;
    for (const Entry &e : kIntercepts)
        if (!strcmp(name, e.name)) {
            // capture hooks only where the original entry point is known (a missing core export
            // -- e.g. vkCmdBeginRendering on an older loader -- keeps the driver's own function)
#define NEED(n) if (e.fn == (PFN_vkVoidFunction)hk_##n && !o_##n) return nullptr;
            NEED(CreateImage) NEED(DestroyImage) NEED(CreateImageView) NEED(DestroyImageView) NEED(CreateFramebuffer)
            NEED(DestroyFramebuffer) NEED(CreateRenderPass) NEED(CreateRenderPass2) NEED(CmdBeginRenderPass)
            NEED(CmdBeginRenderPass2) NEED(CmdEndRenderPass) NEED(CmdEndRenderPass2) NEED(CmdBeginRendering)
            NEED(CmdEndRendering)
#undef NEED
            return e.fn;
        }
    return nullptr;
}

} // namespace

DeviceData *kfg_device_of_queue(VkQueue q, uint32_t *family) {
    QueueInfo qi;
    if (!queue_info(q, &qi)) return nullptr;
    if (family) *family = qi.family;
    return qi.dd;
}

ANativeWindow *kfg_window_of_surface(VkSurfaceKHR s) { return find_in(g_surf, s); }

FgSwapchain *kfg_fg_of_swapchain(VkSwapchainKHR sc) {
    ScInfo si;
    return sc_info(sc, &si) ? si.fs : nullptr;
}

bool kfg_install_vulkan_hooks() {
    void *h = dlopen("libvulkan.so", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libvulkan.so", RTLD_NOW);
    if (!h) {
        LOGE("libvulkan.so not available");
        return false;
    }
    std::unordered_set<void *> done;
    int ok = 0, fail = 0;
    auto hook = [&](const char *sym, void *rep, void **orig) {
        void *p = dlsym(h, sym);
        if (!p) return;
        void *real = a64_resolve_tailcalls(p);
        if (done.count(real)) {
            // shares its body with an already hooked export: call it through dlsym'd entry
            *orig = p;
            return;
        }
        if (a64_hook(p, rep, orig)) {
            done.insert(real);
            ok++;
        } else {
            *orig = p;
            fail++;
            LOGW("hook %s failed", sym);
        }
    };
#define H(n) hook("vk" #n, (void *)hk_##n, (void **)&o_##n);
    // order matters: proc-addr first so nothing slips through unwrapped
    H(GetInstanceProcAddr)
    H(GetDeviceProcAddr)
    H(CreateInstance)
    H(DestroyInstance)
    H(EnumeratePhysicalDevices)
    H(CreateDevice)
    H(DestroyDevice)
    H(GetDeviceQueue)
    H(GetDeviceQueue2)
    H(CreateAndroidSurfaceKHR)
    H(DestroySurfaceKHR)
    H(CreateSwapchainKHR)
    H(DestroySwapchainKHR)
    H(QueuePresentKHR)
    H(AcquireNextImageKHR)
    H(AcquireNextImage2KHR)
    H(QueueSubmit)
    H(QueueSubmit2)
    H(QueueWaitIdle)
    H(QueueBindSparse)
    H(CreateImage)
    H(DestroyImage)
    H(CreateImageView)
    H(DestroyImageView)
    H(CreateFramebuffer)
    H(DestroyFramebuffer)
    H(CreateRenderPass)
    H(CreateRenderPass2)
    H(CmdBeginRenderPass)
    H(CmdBeginRenderPass2)
    H(CmdEndRenderPass)
    H(CmdEndRenderPass2)
    H(CmdBeginRendering)
    H(CmdEndRendering)
#undef H
    LOGI("vulkan hooks: %d installed, %d failed", ok, fail);
    return o_GetInstanceProcAddr && o_GetDeviceProcAddr && o_CreateDevice && o_QueuePresentKHR;
}
