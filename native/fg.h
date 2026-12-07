#pragma once

#define VK_USE_PLATFORM_ANDROID_KHR 1
#include <vulkan/vulkan.h>

#include <android/native_window.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdint.h>
#include <thread>
#include <vector>

#include "config.h"

extern FgConfig g_cfg;

// ------------------------------------------------------------------ dispatch
#define KFG_INSTANCE_FUNCS(X)                       \
    X(DestroyInstance)                              \
    X(EnumeratePhysicalDevices)                     \
    X(GetPhysicalDeviceProperties)                  \
    X(GetPhysicalDeviceMemoryProperties)            \
    X(GetPhysicalDeviceQueueFamilyProperties)       \
    X(GetPhysicalDeviceFormatProperties)            \
    X(GetPhysicalDeviceFeatures)                    \
    X(EnumerateDeviceExtensionProperties)           \
    X(GetPhysicalDeviceSurfaceCapabilitiesKHR)      \
    X(GetPhysicalDeviceSurfacePresentModesKHR)      \
    X(CreateAndroidSurfaceKHR)                      \
    X(DestroySurfaceKHR)                            \
    X(CreateDevice)

#define KFG_DEVICE_FUNCS(X)                 \
    X(DestroyDevice)                        \
    X(GetDeviceQueue)                       \
    X(GetDeviceQueue2)                      \
    X(QueueSubmit)                          \
    X(QueueSubmit2)                         \
    X(QueueSubmit2KHR)                      \
    X(QueueWaitIdle)                        \
    X(QueueBindSparse)                      \
    X(DeviceWaitIdle)                       \
    X(CreateSwapchainKHR)                   \
    X(DestroySwapchainKHR)                  \
    X(GetSwapchainImagesKHR)                \
    X(AcquireNextImageKHR)                  \
    X(AcquireNextImage2KHR)                 \
    X(QueuePresentKHR)                      \
    X(GetRefreshCycleDurationGOOGLE)        \
    X(GetPastPresentationTimingGOOGLE)      \
    X(AllocateMemory)                       \
    X(FreeMemory)                           \
    X(MapMemory)                            \
    X(UnmapMemory)                          \
    X(InvalidateMappedMemoryRanges)         \
    X(FlushMappedMemoryRanges)              \
    X(CreateImage)                          \
    X(DestroyImage)                         \
    X(GetImageMemoryRequirements)           \
    X(BindImageMemory)                      \
    X(CreateImageView)                      \
    X(DestroyImageView)                     \
    X(CreateBuffer)                         \
    X(DestroyBuffer)                        \
    X(GetBufferMemoryRequirements)          \
    X(BindBufferMemory)                     \
    X(CreateSampler)                        \
    X(DestroySampler)                       \
    X(CreateShaderModule)                   \
    X(DestroyShaderModule)                  \
    X(CreateDescriptorSetLayout)            \
    X(DestroyDescriptorSetLayout)           \
    X(CreatePipelineLayout)                 \
    X(DestroyPipelineLayout)                \
    X(CreateComputePipelines)               \
    X(CreateGraphicsPipelines)              \
    X(DestroyPipeline)                      \
    X(CreateDescriptorPool)                 \
    X(DestroyDescriptorPool)                \
    X(AllocateDescriptorSets)               \
    X(UpdateDescriptorSets)                 \
    X(CreateRenderPass)                     \
    X(DestroyRenderPass)                    \
    X(CreateFramebuffer)                    \
    X(DestroyFramebuffer)                   \
    X(CreateCommandPool)                    \
    X(DestroyCommandPool)                   \
    X(AllocateCommandBuffers)               \
    X(FreeCommandBuffers)                   \
    X(BeginCommandBuffer)                   \
    X(EndCommandBuffer)                     \
    X(ResetCommandBuffer)                   \
    X(CmdPipelineBarrier)                   \
    X(CmdCopyImage)                         \
    X(CmdBindPipeline)                      \
    X(CmdBindDescriptorSets)                \
    X(CmdPushConstants)                     \
    X(CmdDispatch)                          \
    X(CmdBeginRenderPass)                   \
    X(CmdEndRenderPass)                     \
    X(CmdDraw)                              \
    X(CmdSetViewport)                       \
    X(CmdSetScissor)                        \
    X(CmdFillBuffer)                        \
    X(CmdClearColorImage)                   \
    X(CreateSemaphore)                      \
    X(DestroySemaphore)                     \
    X(CreateFence)                          \
    X(DestroyFence)                         \
    X(WaitForFences)                        \
    X(ResetFences)                          \
    X(GetFenceStatus)                       \
    X(CreateQueryPool)                      \
    X(DestroyQueryPool)                     \
    X(CmdResetQueryPool)                    \
    X(CmdWriteTimestamp)                    \
    X(GetQueryPoolResults)

struct InstanceFns {
#define KFG_DECL(n) PFN_vk##n n = nullptr;
    KFG_INSTANCE_FUNCS(KFG_DECL)
};
struct DeviceFns {
    KFG_DEVICE_FUNCS(KFG_DECL)
#undef KFG_DECL
};

struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    InstanceFns fn;
    bool framework = false;  // HWUI ("android framework"): never touched
    bool bridge = false;     // KamiFG's own GL bridge
    uint32_t api_version = VK_API_VERSION_1_0;
};

struct FgSwapchain;

// Vulkan instances created by the application itself (not HWUI, not the GL bridge)
extern std::atomic<int> g_kfg_app_vk_instances;
extern std::atomic<uint32_t> g_kfg_present_paths[5];
// the GL bridge releases a window the game is about to use with Vulkan
void kfg_gl_yield_window(ANativeWindow *win);

struct DeviceData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    InstanceData *inst = nullptr;
    DeviceFns fn;
    bool framework = false;
    bool usable = false;           // FG resources may be created on this device
    uint32_t family = UINT32_MAX;  // our queue family (graphics+compute)
    VkQueue queue = VK_NULL_HANDLE;
    bool shared_queue = false;     // our queue is also an app queue -> lock
    std::mutex queue_mu;           // guards submissions to `queue` when shared
    bool display_timing = false;
    bool storage_r8 = false;
    VkPhysicalDeviceMemoryProperties mem{};
    VkPhysicalDeviceProperties props{};
    std::mutex app_queue_mu;       // serialises our capture submits w/ app presents
};

DeviceData *kfg_device_of_queue(VkQueue q, uint32_t *family);

// ---- game depth capture (game_depth.cpp)
extern std::atomic<uint32_t> g_kfg_sc_w, g_kfg_sc_h;  // the game's swapchain size
bool gd_enabled();
bool gd_is_depth(VkFormat f);
void gd_set_device(DeviceData *dd);
void gd_device_destroyed(DeviceData *dd);
bool gd_adjust_image(VkImageCreateInfo *ci);
void gd_image_created(VkImage img, const VkImageCreateInfo *ci);
void gd_image_destroyed(VkImage img);
void gd_view_created(VkImageView v, const VkImageViewCreateInfo *ci);
void gd_view_destroyed(VkImageView v);
void gd_framebuffer_created(VkFramebuffer fb, const VkFramebufferCreateInfo *ci);
void gd_framebuffer_destroyed(VkFramebuffer fb);
void gd_renderpass_created(VkRenderPass rp, int datt, VkImageLayout fin);
void gd_begin_pass(VkCommandBuffer cb, VkRenderPass rp, VkFramebuffer fb);
void gd_begin_rendering(VkCommandBuffer cb, VkImageView depth_view, VkImageLayout lay);
void gd_end_pass(VkCommandBuffer cb);
bool gd_latest(VkImageView *view, uint32_t *w, uint32_t *h, uint64_t *seq);
ANativeWindow *kfg_window_of_surface(VkSurfaceKHR s);

// ------------------------------------------------------------------ swapchain FG
struct FgStats {
    std::atomic<uint32_t> real{0}, gen{0}, dropped{0}, starved{0};
    std::atomic<uint32_t> npu_used{0}, npu_late{0}, static_skips{0}, npu_gated{0}, released{0}, light_reuse{0};
    std::atomic<float> src_fps{0}, out_fps{0}, npu_ms{0}, gpu_ms{0};
    std::atomic<float> gpu_flow_ms{0}, gpu_gen_ms{0}, gpu_light_ms{0};  // GPU time per real frame / per generated frame
    std::atomic<int> state{0};  // 0 idle, 1 passthrough, 2 generating
};

struct FgSwapchain;
FgSwapchain *fg_swapchain_create(DeviceData *dd, VkSwapchainKHR sc, const VkSwapchainCreateInfoKHR *ci,
                                 ANativeWindow *win);
void fg_swapchain_destroy(FgSwapchain *fs);
// Called from the app's vkQueuePresentKHR for an FG swapchain. Returns the result
// that must be reported to the application.
VkResult fg_swapchain_present(FgSwapchain *fs, VkQueue app_queue, uint32_t family, uint32_t image_index,
                              uint32_t wait_count, const VkSemaphore *waits);
std::mutex &fg_swapchain_lock(FgSwapchain *fs);
// the app acquired image idx; t = when its acquire call started (the frame's start)
void fg_note_acquire(FgSwapchain *fs, uint32_t idx, int64_t t);
// Logs the engine's internal state (frames, fences, submissions). Diagnostics only.
void fg_swapchain_debug_dump(FgSwapchain *fs);
FgSwapchain *kfg_fg_of_swapchain(VkSwapchainKHR sc);
// All acquires on an FG swapchain (app + pacer) run serialised in slices of this length,
// always with the same timeout value so the loader never re-programs the window's
// dequeue timeout and neither side can block the other indefinitely.
constexpr uint64_t KFG_ACQUIRE_SLICE_NS = 3000000ull;
bool fg_swapchain_active(FgSwapchain *fs);

// Producer timestamp for the next present on this thread (CLOCK_MONOTONIC ns), used by
// the GL bridge so pacing follows the game's own swap times. 0 = use the present time.
// Per-thread values without C++ thread_local: a dynamically loaded library's thread_local
// goes through a TLS descriptor resolver that belongs to the dynamic loader, and some
// Zygisk loaders unmap their own after loading the module (the first access then jumps
// into freed memory: SEGV_ACCERR). pthread keys are plain libc calls.
int64_t kfg_tls_get(int slot);
void kfg_tls_set(int slot, int64_t v);
enum { KFG_TLS_PRESENT_TS = 0, KFG_TLS_SWAP_INTERVAL = 1, KFG_TLS_COUNT };

// Swapchain create-info adjustment (usage, image count, present mode).
void fg_adjust_swapchain_info(DeviceData *dd, VkSwapchainCreateInfoKHR *ci);

// Test/diagnostic observer: called right before every present issued by the engine.
// kind 0 = real frame, 1 = generated frame (a/b = source sequence numbers, t = alpha).
extern void (*g_kfg_present_observer)(int kind, uint64_t a, uint64_t b, float t, uint32_t image, uint32_t present_id);
// Presentation feedback (VK_GOOGLE_display_timing): actual display time per present id.
extern void (*g_kfg_timing_observer)(uint32_t present_id, uint64_t desired, uint64_t actual);

// Stats writer (overlay) -- implemented in fg_engine.cpp
void fg_stats_tick(FgStats *st);

// ------------------------------------------------------------------ NPU flow
struct NpuJob;
class NpuFlow;
NpuFlow *npu_get();  // process-wide NPU engine (lazy, may return nullptr)
