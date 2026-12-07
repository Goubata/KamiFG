// Game depth capture: the real depth buffer of a Vulkan game, for the lighting effects.
//
// Mobile games usually throw their depth away at the end of a render pass (storeOp DONT_CARE:
// on tile-based GPUs it never leaves the on-chip memory). With the lighting effects on:
//   - depth images the game creates also get TRANSFER_SRC usage (never touched otherwise;
//     transient / memoryless images are left alone -- the game picked lazily allocated memory)
//   - depth attachments of its render passes are stored (storeOp STORE)
//   - when a pass that used the main depth buffer (largest, screen aspect) ends, a copy of the
//     depth is recorded into the game's own command buffer, into a small ring of our images
//     (pipeline barriers and a copy only: none of the game's bound state is touched)
// The engine converts the newest copy into the inverse-depth tensor the lighting pass reads, in
// place of the NPU's estimate: exact geometry, no per-frame wobble.
#include <mutex>
#include <unordered_map>
#include <vector>
#include <atomic>
#include <string.h>

#include "fg.h"
#include "log.h"

namespace {

std::mutex mu;
struct DImg {
    VkFormat fmt;
    uint32_t w, h;
};
std::unordered_map<VkImage, DImg> imgs;
std::unordered_map<VkImageView, VkImage> views;
std::unordered_map<VkFramebuffer, std::vector<VkImageView>> fbs;
struct Rp {
    int datt = -1;
    VkImageLayout fin = VK_IMAGE_LAYOUT_UNDEFINED;
};
std::unordered_map<VkRenderPass, Rp> rps;
struct Cur {
    VkImage img;
    VkImageLayout lay;
};
std::unordered_map<VkCommandBuffer, Cur> cur;
DeviceData *gdd = nullptr;

constexpr int R = 3;
struct Copy {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};
Copy ring[R];
VkFormat rfmt = VK_FORMAT_UNDEFINED;
uint32_t rw = 0, rh = 0;
std::atomic<uint64_t> seq{0};
VkImage best = VK_NULL_HANDLE;
uint64_t best_area = 0;
std::atomic<int> logs{0};

bool has_stencil(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

void free_ring() {
    if (!gdd) return;
    for (Copy &c : ring) {
        if (c.view) gdd->fn.DestroyImageView(gdd->device, c.view, nullptr);
        if (c.img) gdd->fn.DestroyImage(gdd->device, c.img, nullptr);
        if (c.mem) gdd->fn.FreeMemory(gdd->device, c.mem, nullptr);
        c = Copy{};
    }
    rw = rh = 0;
}

bool make_ring(VkFormat fmt, uint32_t w, uint32_t h) {
    if (rfmt == fmt && rw == w && rh == h && ring[0].img) return true;
    free_ring();
    for (Copy &c : ring) {
        VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ic.imageType = VK_IMAGE_TYPE_2D;
        ic.format = fmt;
        ic.extent = {w, h, 1};
        ic.mipLevels = 1;
        ic.arrayLayers = 1;
        ic.samples = VK_SAMPLE_COUNT_1_BIT;
        ic.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (gdd->fn.CreateImage(gdd->device, &ic, nullptr, &c.img) != VK_SUCCESS) return false;
        VkMemoryRequirements mr;
        gdd->fn.GetImageMemoryRequirements(gdd->device, c.img, &mr);
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < gdd->mem.memoryTypeCount; i++)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (gdd->mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                !(gdd->mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)) {
                mt = i;
                break;
            }
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (gdd->fn.AllocateMemory(gdd->device, &mai, nullptr, &c.mem) != VK_SUCCESS) return false;
        if (gdd->fn.BindImageMemory(gdd->device, c.img, c.mem, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = c.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        if (gdd->fn.CreateImageView(gdd->device, &vi, nullptr, &c.view) != VK_SUCCESS) return false;
    }
    rfmt = fmt;
    rw = w;
    rh = h;
    LOGI("game depth: capturing %ux%u fmt=%d", w, h, fmt);
    return true;
}

void record_copy(VkCommandBuffer cb, VkImage src, const DImg &d, VkImageLayout lay) {
    if (!make_ring(d.fmt, d.w, d.h)) return;
    const uint64_t n = seq.load();
    Copy &c = ring[n % R];
    const VkImageAspectFlags all = VK_IMAGE_ASPECT_DEPTH_BIT | (has_stencil(d.fmt) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    VkImageMemoryBarrier b[2]{};
    b[0] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b[0].oldLayout = lay;
    b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b[0].srcQueueFamilyIndex = b[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b[0].image = src;
    b[0].subresourceRange = {all, 0, 1, 0, 1};
    b[1] = b[0];
    b[1].srcAccessMask = 0;
    b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[1].image = c.img;
    b[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    gdd->fn.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b);
    VkImageCopy rg{};
    rg.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    rg.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    rg.extent = {d.w, d.h, 1};
    gdd->fn.CmdCopyImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c.img, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    // the game's image back to the layout its pass left it in; our copy readable by shaders
    VkImageMemoryBarrier a[2] = {b[0], b[1]};
    a[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    a[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    a[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    a[0].newLayout = lay;
    a[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    a[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    a[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    a[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    gdd->fn.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                               2, a);
    seq.store(n + 1);
}

bool screen_like(uint32_t w, uint32_t h) {
    const uint32_t sw = g_kfg_sc_w.load(), sh = g_kfg_sc_h.load();
    if (!sw || !sh) return w >= 640 && h >= 320;
    const float a = (float)w / h, b = (float)sw / sh;
    return std::abs(a - b) < 0.06f * b && w * 3 >= sw;  // same aspect, at least a third of the size
}

void pass_ended(VkCommandBuffer cb) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cur.find(cb);
    if (it == cur.end()) return;
    Cur c = it->second;
    cur.erase(it);
    auto im = imgs.find(c.img);
    if (im == imgs.end() || !gdd) return;
    const DImg &d = im->second;
    if (!screen_like(d.w, d.h)) return;
    const uint64_t area = (uint64_t)d.w * d.h;
    if (area > best_area || (area == best_area && c.img != best)) {
        best = c.img;
        best_area = area;
    }
    if (c.img != best) return;
    if (c.lay == VK_IMAGE_LAYOUT_UNDEFINED || c.lay == VK_IMAGE_LAYOUT_PREINITIALIZED) return;
    record_copy(cb, c.img, d, c.lay);
}

} // namespace

std::atomic<uint32_t> g_kfg_sc_w{0}, g_kfg_sc_h{0};

bool gd_enabled() { return g_cfg.targeted && g_cfg.light && g_cfg.light_game_depth; }

void gd_set_device(DeviceData *dd) {
    std::lock_guard<std::mutex> lk(mu);
    if (!gdd && dd && !dd->framework) gdd = dd;
}

void gd_device_destroyed(DeviceData *dd) {
    std::lock_guard<std::mutex> lk(mu);
    if (gdd != dd) return;
    free_ring();
    gdd = nullptr;
    imgs.clear(); views.clear(); fbs.clear(); rps.clear(); cur.clear();
    best = VK_NULL_HANDLE;
    best_area = 0;
}

bool gd_is_depth(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool gd_adjust_image(VkImageCreateInfo *ci) {
    if (!gd_enabled() || !gd_is_depth(ci->format) || !(ci->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) return false;
    if (ci->samples != VK_SAMPLE_COUNT_1_BIT || ci->arrayLayers != 1 || ci->imageType != VK_IMAGE_TYPE_2D) return false;
    if (ci->extent.width < 320 || ci->extent.height < 160) return false;
    if (ci->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) {
        if (logs.fetch_add(1) < 8) LOGI("game depth: %ux%u is transient (memoryless), left alone", ci->extent.width, ci->extent.height);
        return false;
    }
    ci->usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    return true;
}

void gd_image_created(VkImage img, const VkImageCreateInfo *ci) {
    std::lock_guard<std::mutex> lk(mu);
    imgs[img] = {ci->format, ci->extent.width, ci->extent.height};
}

void gd_image_destroyed(VkImage img) {
    std::lock_guard<std::mutex> lk(mu);
    imgs.erase(img);
    if (img == best) {
        best = VK_NULL_HANDLE;
        best_area = 0;
    }
}

void gd_view_created(VkImageView v, const VkImageViewCreateInfo *ci) {
    std::lock_guard<std::mutex> lk(mu);
    if (imgs.count(ci->image)) views[v] = ci->image;
}

void gd_view_destroyed(VkImageView v) {
    std::lock_guard<std::mutex> lk(mu);
    views.erase(v);
}

void gd_framebuffer_created(VkFramebuffer fb, const VkFramebufferCreateInfo *ci) {
    if (!(ci->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && ci->attachmentCount) {
        std::lock_guard<std::mutex> lk(mu);
        fbs[fb].assign(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
    }
}

void gd_framebuffer_destroyed(VkFramebuffer fb) {
    std::lock_guard<std::mutex> lk(mu);
    fbs.erase(fb);
}

void gd_renderpass_created(VkRenderPass rp, int datt, VkImageLayout fin) {
    std::lock_guard<std::mutex> lk(mu);
    rps[rp] = {datt, fin};
}

void gd_begin_pass(VkCommandBuffer cb, VkRenderPass rp, VkFramebuffer fb) {
    std::lock_guard<std::mutex> lk(mu);
    auto r = rps.find(rp);
    auto f = fbs.find(fb);
    if (r == rps.end() || r->second.datt < 0 || f == fbs.end() || r->second.datt >= (int)f->second.size()) {
        cur.erase(cb);
        return;
    }
    auto v = views.find(f->second[r->second.datt]);
    if (v == views.end()) {
        cur.erase(cb);
        return;
    }
    cur[cb] = {v->second, r->second.fin};
}

void gd_begin_rendering(VkCommandBuffer cb, VkImageView depth_view, VkImageLayout lay) {
    std::lock_guard<std::mutex> lk(mu);
    auto v = views.find(depth_view);
    if (v == views.end()) {
        cur.erase(cb);
        return;
    }
    cur[cb] = {v->second, lay};
}

void gd_end_pass(VkCommandBuffer cb) { pass_ended(cb); }

bool gd_latest(VkImageView *view, uint32_t *w, uint32_t *h, uint64_t *s) {
    const uint64_t n = seq.load();
    if (!n) return false;
    std::lock_guard<std::mutex> lk(mu);
    if (!ring[0].img) return false;
    *view = ring[(n - 1) % R].view;
    *w = rw;
    *h = rh;
    *s = n;
    return true;
}
