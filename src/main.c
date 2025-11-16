#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdbool.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan_core.h>

#define COUNTOF(arr) (sizeof(arr)/sizeof(0[arr]))

#define APP_NAME                "vk-anim"
#define ENGINE_NAME             "no-engine"
#if defined(NDEBUG)
#   define ENABLE_VALIDATION    false
#else
#   define ENABLE_VALIDATION    true
#endif
#define WIN_WIDTH               1024
#define WIN_HEIGHT              768

#define APP_VERSION_MAJOR       0
#define APP_VERSION_MINOR       1
#define APP_VERSION_PATCH       0

#if defined(_WIN32)
    #define DEBUGBREAK() __debugbreak()
#else
    #define DEBUGBREAK() __asm__ volatile("int $0x03")
#endif

#define ASSERT(cond, ...)                                                       \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "%s:%d: ASSERTION FAILED: ", __FILE__, __LINE__);   \
            __VA_OPT__(                                                         \
                fputs(" > ", stderr);                                           \
                fprintf(stderr, __VA_ARGS__);                                   \
                fputc('\n', stderr);                                            \
            )                                                                   \
            DEBUGBREAK();                                                       \
        }                                                                       \
    } while (0)

#define DO_LOG(type, ...)                                                       \
    do {                                                                        \
        fprintf(stderr, "%s:%d: " type ": ", __FILE__, __LINE__);               \
        fprintf(stderr, __VA_ARGS__);                                           \
        fputc('\n', stderr);                                                    \
    } while (0)

#define ERR(...)    do { DO_LOG("ERROR", __VA_ARGS__); DEBUGBREAK(); } while (0)
#define WARN(...)   DO_LOG("WARN",  __VA_ARGS__)
#define LOG(...)    DO_LOG("", __VA_ARGS__)

#define MIN(a, b)           ((a) < (b) ? (a) : (b))
#define MAX(a, b)           ((a) > (b) ? (a) : (b))
#define CLAMP(v, lo, hi)    (MIN(MAX((v), (lo)), (hi)))
#define SATURATE(v)         CLAMP((v), 0, 1)

#define MAX_SWAPCHAIN_IMAGES 4
#define MAX_FRAMES_IN_FLIGHT 3

typedef struct Vk_Frame_Data {
    VkCommandBuffer command_buffer;
    VkFence         render_fence;
    VkSemaphore     swapchain_image_acquired_semaphore;
    uint32_t        image_index;
} Vk_Frame_Data;

struct State {
    SDL_Window                  *window;
    uint64_t                    frame_count;
    VkInstance                  instance;
    VkAllocationCallbacks       *alloc_cb;
    VkDebugUtilsMessengerEXT    debug_messenger;
    VkSurfaceKHR                surface;
    VkPhysicalDevice            physical_device;
    VkPhysicalDeviceProperties  physical_device_properties;
    VkDevice                    device;
    // @TODO: This are just the same queue for now
    uint32_t                    graphics_queue_family_index;
    uint32_t                    present_queue_family_index;
    uint32_t                    compute_queue_family_index;
    VkQueue                     graphics_queue;
    VkQueue                     present_queue;
    VkQueue                     compute_queue;
    VkSwapchainKHR              swapchain;
    VkImage                     swapchain_images[MAX_SWAPCHAIN_IMAGES];
    VkImageView                 swapchain_image_views[MAX_SWAPCHAIN_IMAGES];
    uint32_t                    swapchain_image_count;
    VkFormat                    swapchain_image_format;
    VkPresentModeKHR            swapchain_present_mode;
    VkExtent2D                  swapchain_extent;
    VkSemaphore                 swapchain_image_present_semaphore[MAX_SWAPCHAIN_IMAGES];
    VkCommandPool               command_pool;
    Vk_Frame_Data               frames[MAX_FRAMES_IN_FLIGHT];
} state;

typedef enum {
    FRAME_RESULT_SUCCESS = 0,
    FRAME_RESULT_SKIP,
    FRAME_RESULT_ERROR,
} Frame_Result;

typedef union Vec2 {
    struct { float x, y; };
    struct { float u, v; };
    struct { float r, g; };
    float c[2];
} Vec2;

typedef union Vec3 {
    struct { float x, y, z; };
    struct { float r, g, b; };
    struct { float u, v, t; };
    float c[3];
    Vec2 xy;
    struct { float _pad0; Vec2 yz; };
    Vec2 rg;
    struct { float _pad1; Vec2 gb; };
    Vec2 uv;
    struct { float _pad2; Vec2 vt; };
} Vec3;

typedef union Vec4 {
    struct { float x, y, z, w; };
    struct { float r, g, b, a; };
    struct { float u, v, t, s; };
    float c[4];
    Vec2 xy;
    Vec3 xyz;
    Vec2 rg;
    Vec3 rgb;
    Vec2 uv;
    Vec3 uvt;
    struct { float _pad0; Vec2 yz;  };
    struct { float _pad1; Vec3 yzw; };
    struct { Vec2 _pad2;  Vec2 zw;  };
    struct { float _pad4; Vec2 gb;  };
    struct { float _pad5; Vec3 gba; };
    struct { Vec2 _pad6;  Vec2 ba;  };
    struct { float _pad7; Vec2 vt;  };
    struct { float _pad8; Vec3 vts; };
    struct { Vec2 _pad9;  Vec2 ts;  };
} Vec4;

typedef struct ColorU {
    uint8_t r, g, b, a;
} ColorU;

#define PIPELINE_MAX_SHADER_STAGES 5

typedef struct Pipeline_Builder {
    VkPipelineShaderStageCreateInfo         stages[PIPELINE_MAX_SHADER_STAGES];
    uint32_t                                stage_count;
    VkPipelineLayout                        layout;
    VkPipelineInputAssemblyStateCreateInfo  input_assembly;
    VkPipelineRasterizationStateCreateInfo  rasterization;
    VkPipelineColorBlendAttachmentState     color_blend_attachment;
    VkPipelineMultisampleStateCreateInfo    multisample;
    VkPipelineDepthStencilStateCreateInfo   depth_stencil;
    VkPipelineRenderingCreateInfo           rendering;
    VkFormat                                color_attachment_format;
} Pipeline_Builder;

static Vec2     vec2(float x, float y);
static Vec3     vec3(float x, float y, float z);
static Vec4     vec4(float x, float y, float z, float w);
static ColorU   coloru(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
static Vec3     coloru_to_vec3(ColorU c);
static Vec4     coloru_to_vec4(ColorU c);

static bool         vk_initialize(bool enable_validation);
static void         vk_shutdown(void);
static Frame_Result vk_begin_frame(void);
static void         vk_end_frame(void);
static void         vk_draw_geometry(VkPipeline pipeline);

static VkPipelineLayout pipeline_layout_create(VkDevice device);
static void             pipeline_layout_destroy(VkDevice device, VkPipelineLayout layout);

static void         pipeline_builder_init(Pipeline_Builder *builder);
static VkPipeline   pipeline_builder_build(const Pipeline_Builder *builder, VkDevice device);

static void         pipeline_destroy(VkDevice device, VkPipeline pipeline);
static void         pipeline_builder_set_graphics_shader_stages(Pipeline_Builder *builder,
                                                                VkShaderModule vert_shader,
                                                                VkShaderModule frag_shader);
static void         pipeline_builder_set_layout(Pipeline_Builder *builder, VkPipelineLayout layout);
static void         pipeline_builder_set_input_topology(Pipeline_Builder *builder, VkPrimitiveTopology topology);
static void         pipeline_builder_set_polygon_mode(Pipeline_Builder *builder, VkPolygonMode polygon_mode);
static void         pipeline_builder_set_cull_mode(Pipeline_Builder *builder,
                                                   VkCullModeFlags cull_mode,
                                                   VkFrontFace front_face);
static void         pipeline_builder_set_multisampline_none(Pipeline_Builder *builder);
static void         pipeline_builder_disable_blending(Pipeline_Builder *builder);
static void         pipeline_builder_set_color_attachment_format(Pipeline_Builder *builder, VkFormat format);
static void         pipeline_builder_set_depth_format(Pipeline_Builder *builder, VkFormat format);
static void         pipeline_builder_disable_depth_test(Pipeline_Builder *builder);

static VkShaderModule   shader_module_create(VkDevice device, const char *shader_name);
static void             shader_module_destroy(VkDevice device, VkShaderModule shader_module);

int main(void)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        ERR("SDL_Init failed: %s", SDL_GetError());
        exit(1);
    }

    SDL_WindowFlags window_flags =
        SDL_WINDOW_VULKAN |
        SDL_WINDOW_RESIZABLE |
        SDL_WINDOW_HIGH_PIXEL_DENSITY;

    state.window = SDL_CreateWindow("vk-anim", WIN_WIDTH, WIN_HEIGHT, window_flags);
    if (!state.window) {
        ERR("SDL_CreateWindow failed: %s", SDL_GetError());
        exit(1);
    }

    vk_initialize(ENABLE_VALIDATION);

    VkShaderModule vert_shader_module = shader_module_create(state.device, "triangle.vert");
    VkShaderModule frag_shader_module = shader_module_create(state.device, "triangle.frag");
    ASSERT(vert_shader_module);
    ASSERT(frag_shader_module);

    VkPipelineLayout triangle_pipeline_layout = pipeline_layout_create(state.device);

    Pipeline_Builder pipeline_builder;
    pipeline_builder_init(&pipeline_builder);
    pipeline_builder_set_graphics_shader_stages(&pipeline_builder, vert_shader_module, frag_shader_module);
    pipeline_builder_set_layout(&pipeline_builder, triangle_pipeline_layout);
    pipeline_builder_set_input_topology(&pipeline_builder, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    pipeline_builder_set_polygon_mode(&pipeline_builder, VK_POLYGON_MODE_FILL);
    pipeline_builder_set_cull_mode(&pipeline_builder, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    pipeline_builder_set_multisampline_none(&pipeline_builder);
    pipeline_builder_disable_blending(&pipeline_builder);
    pipeline_builder_disable_depth_test(&pipeline_builder);
    pipeline_builder_set_color_attachment_format(&pipeline_builder, state.swapchain_image_format);
    pipeline_builder_set_depth_format(&pipeline_builder, VK_FORMAT_UNDEFINED);

    VkPipeline triangle_pipeline = pipeline_builder_build(&pipeline_builder, state.device);
    ASSERT(triangle_pipeline);

    shader_module_destroy(state.device, frag_shader_module);
    shader_module_destroy(state.device, vert_shader_module);

    bool should_quit = false;
    for (;;) {
        for (SDL_Event e; SDL_PollEvent(&e);) {
            if ((e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && e.window.windowID == SDL_GetWindowID(state.window)) ||
                (e.type == SDL_EVENT_QUIT))
            {
                should_quit = true;
            }
        }

        if (should_quit) break;

        Frame_Result result = vk_begin_frame();
        if (result == FRAME_RESULT_ERROR) {
            ERR("vk_begin_frame failed");
            break;
        }
        else if (result == FRAME_RESULT_SKIP) {
            continue;
        }

        vk_draw_geometry(triangle_pipeline);

        vk_end_frame();
    }

    pipeline_destroy(state.device, triangle_pipeline);
    pipeline_layout_destroy(state.device, triangle_pipeline_layout);

    vk_shutdown();

    SDL_DestroyWindow(state.window);
    SDL_Quit();
}

static Vec2 vec2(float x, float y)
{
    return (Vec2){ .x = x, .y = y };
}

static Vec3 vec3(float x, float y, float z)
{
    return (Vec3){ .x = x, .y = y, .z = z };
}

static Vec4 vec4(float x, float y, float z, float w)
{
    return (Vec4){ .x = x, .y = y, .z = z, .w = w };
}

static ColorU coloru(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    return (ColorU){ .r = r, .g = g, .b = b, .a = a };
}

static Vec3 coloru_to_vec3(ColorU c)
{
    return vec3(c.r / 255.0f, c.g / 255.0f, c.b / 255.0f);
}

static Vec4 coloru_to_vec4(ColorU c)
{
    return vec4(c.r / 255.0f, c.g / 255.0f, c.b / 255.0f, c.a / 255.0f);
}

// Global functions
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;

PFN_vkCreateInstance                       vkCreateInstance                       = nullptr;
PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties = nullptr;
PFN_vkEnumerateInstanceLayerProperties     vkEnumerateInstanceLayerProperties     = nullptr;
#if defined(VK_VERSION_1_1)
PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = nullptr;
#endif /* defined(VK_VERSION_1_1) */

// Instance functions
PFN_vkCreateDevice                                 vkCreateDevice                                 = nullptr;
PFN_vkDestroyInstance                              vkDestroyInstance                              = nullptr;
PFN_vkEnumerateDeviceExtensionProperties           vkEnumerateDeviceExtensionProperties           = nullptr;
PFN_vkEnumerateDeviceLayerProperties               vkEnumerateDeviceLayerProperties               = nullptr;
PFN_vkEnumeratePhysicalDevices                     vkEnumeratePhysicalDevices                     = nullptr;
PFN_vkGetDeviceProcAddr                            vkGetDeviceProcAddr                            = nullptr;
PFN_vkGetPhysicalDeviceFeatures                    vkGetPhysicalDeviceFeatures                    = nullptr;
PFN_vkGetPhysicalDeviceFormatProperties            vkGetPhysicalDeviceFormatProperties            = nullptr;
PFN_vkGetPhysicalDeviceImageFormatProperties       vkGetPhysicalDeviceImageFormatProperties       = nullptr;
PFN_vkGetPhysicalDeviceMemoryProperties            vkGetPhysicalDeviceMemoryProperties            = nullptr;
PFN_vkGetPhysicalDeviceProperties                  vkGetPhysicalDeviceProperties                  = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyProperties       vkGetPhysicalDeviceQueueFamilyProperties       = nullptr;
PFN_vkGetPhysicalDeviceSparseImageFormatProperties vkGetPhysicalDeviceSparseImageFormatProperties = nullptr;
#if defined(VK_VERSION_1_1)
PFN_vkEnumeratePhysicalDeviceGroups                 vkEnumeratePhysicalDeviceGroups                 = nullptr;
PFN_vkGetPhysicalDeviceExternalBufferProperties     vkGetPhysicalDeviceExternalBufferProperties     = nullptr;
PFN_vkGetPhysicalDeviceExternalFenceProperties      vkGetPhysicalDeviceExternalFenceProperties      = nullptr;
PFN_vkGetPhysicalDeviceExternalSemaphoreProperties  vkGetPhysicalDeviceExternalSemaphoreProperties  = nullptr;
PFN_vkGetPhysicalDeviceFeatures2                    vkGetPhysicalDeviceFeatures2                    = nullptr;
PFN_vkGetPhysicalDeviceFormatProperties2            vkGetPhysicalDeviceFormatProperties2            = nullptr;
PFN_vkGetPhysicalDeviceImageFormatProperties2       vkGetPhysicalDeviceImageFormatProperties2       = nullptr;
PFN_vkGetPhysicalDeviceMemoryProperties2            vkGetPhysicalDeviceMemoryProperties2            = nullptr;
PFN_vkGetPhysicalDeviceProperties2                  vkGetPhysicalDeviceProperties2                  = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyProperties2       vkGetPhysicalDeviceQueueFamilyProperties2       = nullptr;
PFN_vkGetPhysicalDeviceSparseImageFormatProperties2 vkGetPhysicalDeviceSparseImageFormatProperties2 = nullptr;
#endif /* defined(VK_VERSION_1_1) */
#if defined(VK_VERSION_1_3)
PFN_vkGetPhysicalDeviceToolProperties vkGetPhysicalDeviceToolProperties = nullptr;
#endif /* defined(VK_VERSION_1_3) */
#if defined(VK_ARM_data_graph)
PFN_vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM                 vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM                 = nullptr;
#endif /* defined(VK_ARM_data_graph) */
#if defined(VK_ARM_performance_counters_by_region)
PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceCountersByRegionARM vkEnumeratePhysicalDeviceQueueFamilyPerformanceCountersByRegionARM = nullptr;
#endif /* defined(VK_ARM_performance_counters_by_region) */
#if defined(VK_ARM_tensors)
PFN_vkGetPhysicalDeviceExternalTensorPropertiesARM vkGetPhysicalDeviceExternalTensorPropertiesARM = nullptr;
#endif /* defined(VK_ARM_tensors) */
#if defined(VK_EXT_acquire_drm_display)
PFN_vkAcquireDrmDisplayEXT vkAcquireDrmDisplayEXT = nullptr;
PFN_vkGetDrmDisplayEXT     vkGetDrmDisplayEXT     = nullptr;
#endif /* defined(VK_EXT_acquire_drm_display) */
#if defined(VK_EXT_acquire_xlib_display)
PFN_vkAcquireXlibDisplayEXT    vkAcquireXlibDisplayEXT    = nullptr;
PFN_vkGetRandROutputDisplayEXT vkGetRandROutputDisplayEXT = nullptr;
#endif /* defined(VK_EXT_acquire_xlib_display) */
#if defined(VK_EXT_calibrated_timestamps)
PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT vkGetPhysicalDeviceCalibrateableTimeDomainsEXT = nullptr;
#endif /* defined(VK_EXT_calibrated_timestamps) */
#if defined(VK_EXT_debug_report)
PFN_vkCreateDebugReportCallbackEXT  vkCreateDebugReportCallbackEXT  = nullptr;
PFN_vkDebugReportMessageEXT         vkDebugReportMessageEXT         = nullptr;
PFN_vkDestroyDebugReportCallbackEXT vkDestroyDebugReportCallbackEXT = nullptr;
#endif /* defined(VK_EXT_debug_report) */
#if defined(VK_EXT_debug_utils)
PFN_vkCmdBeginDebugUtilsLabelEXT    vkCmdBeginDebugUtilsLabelEXT    = nullptr;
PFN_vkCmdEndDebugUtilsLabelEXT      vkCmdEndDebugUtilsLabelEXT      = nullptr;
PFN_vkCmdInsertDebugUtilsLabelEXT   vkCmdInsertDebugUtilsLabelEXT   = nullptr;
PFN_vkCreateDebugUtilsMessengerEXT  vkCreateDebugUtilsMessengerEXT  = nullptr;
PFN_vkDestroyDebugUtilsMessengerEXT vkDestroyDebugUtilsMessengerEXT = nullptr;
PFN_vkQueueBeginDebugUtilsLabelEXT  vkQueueBeginDebugUtilsLabelEXT  = nullptr;
PFN_vkQueueEndDebugUtilsLabelEXT    vkQueueEndDebugUtilsLabelEXT    = nullptr;
PFN_vkQueueInsertDebugUtilsLabelEXT vkQueueInsertDebugUtilsLabelEXT = nullptr;
PFN_vkSetDebugUtilsObjectNameEXT    vkSetDebugUtilsObjectNameEXT    = nullptr;
PFN_vkSetDebugUtilsObjectTagEXT     vkSetDebugUtilsObjectTagEXT     = nullptr;
PFN_vkSubmitDebugUtilsMessageEXT    vkSubmitDebugUtilsMessageEXT    = nullptr;
#endif /* defined(VK_EXT_debug_utils) */
#if defined(VK_EXT_direct_mode_display)
PFN_vkReleaseDisplayEXT vkReleaseDisplayEXT = nullptr;
#endif /* defined(VK_EXT_direct_mode_display) */
#if defined(VK_EXT_directfb_surface)
PFN_vkCreateDirectFBSurfaceEXT vkCreateDirectFBSurfaceEXT                                               = nullptr;
PFN_vkGetPhysicalDeviceDirectFBPresentationSupportEXT vkGetPhysicalDeviceDirectFBPresentationSupportEXT = nullptr;
#endif /* defined(VK_EXT_directfb_surface) */
#if defined(VK_EXT_display_surface_counter)
PFN_vkGetPhysicalDeviceSurfaceCapabilities2EXT vkGetPhysicalDeviceSurfaceCapabilities2EXT = nullptr;
#endif /* defined(VK_EXT_display_surface_counter) */
#if defined(VK_EXT_full_screen_exclusive)
PFN_vkGetPhysicalDeviceSurfacePresentModes2EXT vkGetPhysicalDeviceSurfacePresentModes2EXT = nullptr;
#endif /* defined(VK_EXT_full_screen_exclusive) */
#if defined(VK_EXT_headless_surface)
PFN_vkCreateHeadlessSurfaceEXT vkCreateHeadlessSurfaceEXT = nullptr;
#endif /* defined(VK_EXT_headless_surface) */
#if defined(VK_EXT_metal_surface)
PFN_vkCreateMetalSurfaceEXT vkCreateMetalSurfaceEXT = nullptr;
#endif /* defined(VK_EXT_metal_surface) */
#if defined(VK_EXT_sample_locations)
PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT vkGetPhysicalDeviceMultisamplePropertiesEXT = nullptr;
#endif /* defined(VK_EXT_sample_locations) */
#if defined(VK_EXT_tooling_info)
PFN_vkGetPhysicalDeviceToolPropertiesEXT vkGetPhysicalDeviceToolPropertiesEXT = nullptr;
#endif /* defined(VK_EXT_tooling_info) */
#if defined(VK_FUCHSIA_imagepipe_surface)
PFN_vkCreateImagePipeSurfaceFUCHSIA vkCreateImagePipeSurfaceFUCHSIA = nullptr;
#endif /* defined(VK_FUCHSIA_imagepipe_surface) */
#if defined(VK_GGP_stream_descriptor_surface)
PFN_vkCreateStreamDescriptorSurfaceGGP vkCreateStreamDescriptorSurfaceGGP = nullptr;
#endif /* defined(VK_GGP_stream_descriptor_surface) */
#if defined(VK_KHR_android_surface)
PFN_vkCreateAndroidSurfaceKHR vkCreateAndroidSurfaceKHR = nullptr;
#endif /* defined(VK_KHR_android_surface) */
#if defined(VK_KHR_calibrated_timestamps)
PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR vkGetPhysicalDeviceCalibrateableTimeDomainsKHR = nullptr;
#endif /* defined(VK_KHR_calibrated_timestamps) */
#if defined(VK_KHR_cooperative_matrix)
PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = nullptr;
#endif /* defined(VK_KHR_cooperative_matrix) */
#if defined(VK_KHR_device_group_creation)
PFN_vkEnumeratePhysicalDeviceGroupsKHR vkEnumeratePhysicalDeviceGroupsKHR = nullptr;
#endif /* defined(VK_KHR_device_group_creation) */
#if defined(VK_KHR_display)
PFN_vkCreateDisplayModeKHR                       vkCreateDisplayModeKHR                       = nullptr;
PFN_vkCreateDisplayPlaneSurfaceKHR               vkCreateDisplayPlaneSurfaceKHR               = nullptr;
PFN_vkGetDisplayModePropertiesKHR                vkGetDisplayModePropertiesKHR                = nullptr;
PFN_vkGetDisplayPlaneCapabilitiesKHR             vkGetDisplayPlaneCapabilitiesKHR             = nullptr;
PFN_vkGetDisplayPlaneSupportedDisplaysKHR        vkGetDisplayPlaneSupportedDisplaysKHR        = nullptr;
PFN_vkGetPhysicalDeviceDisplayPlanePropertiesKHR vkGetPhysicalDeviceDisplayPlanePropertiesKHR = nullptr;
PFN_vkGetPhysicalDeviceDisplayPropertiesKHR      vkGetPhysicalDeviceDisplayPropertiesKHR      = nullptr;
#endif /* defined(VK_KHR_display) */
#if defined(VK_KHR_external_fence_capabilities)
PFN_vkGetPhysicalDeviceExternalFencePropertiesKHR vkGetPhysicalDeviceExternalFencePropertiesKHR = nullptr;
#endif /* defined(VK_KHR_external_fence_capabilities) */
#if defined(VK_KHR_external_memory_capabilities)
PFN_vkGetPhysicalDeviceExternalBufferPropertiesKHR vkGetPhysicalDeviceExternalBufferPropertiesKHR = nullptr;
#endif /* defined(VK_KHR_external_memory_capabilities) */
#if defined(VK_KHR_external_semaphore_capabilities)
PFN_vkGetPhysicalDeviceExternalSemaphorePropertiesKHR vkGetPhysicalDeviceExternalSemaphorePropertiesKHR = nullptr;
#endif /* defined(VK_KHR_external_semaphore_capabilities) */
#if defined(VK_KHR_fragment_shading_rate)
PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR vkGetPhysicalDeviceFragmentShadingRatesKHR = nullptr;
#endif /* defined(VK_KHR_fragment_shading_rate) */
#if defined(VK_KHR_get_display_properties2)
PFN_vkGetDisplayModeProperties2KHR                vkGetDisplayModeProperties2KHR                = nullptr;
PFN_vkGetDisplayPlaneCapabilities2KHR             vkGetDisplayPlaneCapabilities2KHR             = nullptr;
PFN_vkGetPhysicalDeviceDisplayPlaneProperties2KHR vkGetPhysicalDeviceDisplayPlaneProperties2KHR = nullptr;
PFN_vkGetPhysicalDeviceDisplayProperties2KHR      vkGetPhysicalDeviceDisplayProperties2KHR      = nullptr;
#endif /* defined(VK_KHR_get_display_properties2) */
#if defined(VK_KHR_get_physical_device_properties2)
PFN_vkGetPhysicalDeviceFeatures2KHR                    vkGetPhysicalDeviceFeatures2KHR                    = nullptr;
PFN_vkGetPhysicalDeviceFormatProperties2KHR            vkGetPhysicalDeviceFormatProperties2KHR            = nullptr;
PFN_vkGetPhysicalDeviceImageFormatProperties2KHR       vkGetPhysicalDeviceImageFormatProperties2KHR       = nullptr;
PFN_vkGetPhysicalDeviceMemoryProperties2KHR            vkGetPhysicalDeviceMemoryProperties2KHR            = nullptr;
PFN_vkGetPhysicalDeviceProperties2KHR                  vkGetPhysicalDeviceProperties2KHR                  = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR       vkGetPhysicalDeviceQueueFamilyProperties2KHR       = nullptr;
PFN_vkGetPhysicalDeviceSparseImageFormatProperties2KHR vkGetPhysicalDeviceSparseImageFormatProperties2KHR = nullptr;
#endif /* defined(VK_KHR_get_physical_device_properties2) */
#if defined(VK_KHR_get_surface_capabilities2)
PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR vkGetPhysicalDeviceSurfaceCapabilities2KHR = nullptr;
PFN_vkGetPhysicalDeviceSurfaceFormats2KHR      vkGetPhysicalDeviceSurfaceFormats2KHR      = nullptr;
#endif /* defined(VK_KHR_get_surface_capabilities2) */
#if defined(VK_KHR_performance_query)
PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR         vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR         = nullptr;
#endif /* defined(VK_KHR_performance_query) */
#if defined(VK_KHR_surface)
PFN_vkDestroySurfaceKHR                       vkDestroySurfaceKHR                       = nullptr;
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR vkGetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
PFN_vkGetPhysicalDeviceSurfaceFormatsKHR      vkGetPhysicalDeviceSurfaceFormatsKHR      = nullptr;
PFN_vkGetPhysicalDeviceSurfacePresentModesKHR vkGetPhysicalDeviceSurfacePresentModesKHR = nullptr;
PFN_vkGetPhysicalDeviceSurfaceSupportKHR      vkGetPhysicalDeviceSurfaceSupportKHR      = nullptr;
#endif /* defined(VK_KHR_surface) */
#if defined(VK_KHR_video_encode_queue)
PFN_vkGetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR vkGetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR = nullptr;
#endif /* defined(VK_KHR_video_encode_queue) */
#if defined(VK_KHR_video_queue)
PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR     vkGetPhysicalDeviceVideoCapabilitiesKHR     = nullptr;
PFN_vkGetPhysicalDeviceVideoFormatPropertiesKHR vkGetPhysicalDeviceVideoFormatPropertiesKHR = nullptr;
#endif /* defined(VK_KHR_video_queue) */
#if defined(VK_KHR_wayland_surface)
PFN_vkCreateWaylandSurfaceKHR                        vkCreateWaylandSurfaceKHR                        = nullptr;
PFN_vkGetPhysicalDeviceWaylandPresentationSupportKHR vkGetPhysicalDeviceWaylandPresentationSupportKHR = nullptr;
#endif /* defined(VK_KHR_wayland_surface) */
#if defined(VK_KHR_win32_surface)
PFN_vkCreateWin32SurfaceKHR                        vkCreateWin32SurfaceKHR                        = nullptr;
PFN_vkGetPhysicalDeviceWin32PresentationSupportKHR vkGetPhysicalDeviceWin32PresentationSupportKHR = nullptr;
#endif /* defined(VK_KHR_win32_surface) */
#if defined(VK_KHR_xcb_surface)
PFN_vkCreateXcbSurfaceKHR                        vkCreateXcbSurfaceKHR                        = nullptr;
PFN_vkGetPhysicalDeviceXcbPresentationSupportKHR vkGetPhysicalDeviceXcbPresentationSupportKHR = nullptr;
#endif /* defined(VK_KHR_xcb_surface) */
#if defined(VK_KHR_xlib_surface)
PFN_vkCreateXlibSurfaceKHR                        vkCreateXlibSurfaceKHR                        = nullptr;
PFN_vkGetPhysicalDeviceXlibPresentationSupportKHR vkGetPhysicalDeviceXlibPresentationSupportKHR = nullptr;
#endif /* defined(VK_KHR_xlib_surface) */
#if defined(VK_MVK_ios_surface)
PFN_vkCreateIOSSurfaceMVK vkCreateIOSSurfaceMVK = nullptr;
#endif /* defined(VK_MVK_ios_surface) */
#if defined(VK_MVK_macos_surface)
PFN_vkCreateMacOSSurfaceMVK vkCreateMacOSSurfaceMVK = nullptr;
#endif /* defined(VK_MVK_macos_surface) */
#if defined(VK_NN_vi_surface)
PFN_vkCreateViSurfaceNN vkCreateViSurfaceNN = nullptr;
#endif /* defined(VK_NN_vi_surface) */
#if defined(VK_NV_acquire_winrt_display)
PFN_vkAcquireWinrtDisplayNV vkAcquireWinrtDisplayNV = nullptr;
PFN_vkGetWinrtDisplayNV     vkGetWinrtDisplayNV     = nullptr;
#endif /* defined(VK_NV_acquire_winrt_display) */
#if defined(VK_NV_cooperative_matrix)
PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV vkGetPhysicalDeviceCooperativeMatrixPropertiesNV = nullptr;
#endif /* defined(VK_NV_cooperative_matrix) */
#if defined(VK_NV_cooperative_matrix2)
PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV = nullptr;
#endif /* defined(VK_NV_cooperative_matrix2) */
#if defined(VK_NV_cooperative_vector)
PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV vkGetPhysicalDeviceCooperativeVectorPropertiesNV = nullptr;
#endif /* defined(VK_NV_cooperative_vector) */
#if defined(VK_NV_coverage_reduction_mode)
PFN_vkGetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV vkGetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV = nullptr;
#endif /* defined(VK_NV_coverage_reduction_mode) */
#if defined(VK_NV_external_memory_capabilities)
PFN_vkGetPhysicalDeviceExternalImageFormatPropertiesNV vkGetPhysicalDeviceExternalImageFormatPropertiesNV = nullptr;
#endif /* defined(VK_NV_external_memory_capabilities) */
#if defined(VK_NV_optical_flow)
PFN_vkGetPhysicalDeviceOpticalFlowImageFormatsNV vkGetPhysicalDeviceOpticalFlowImageFormatsNV = nullptr;
#endif /* defined(VK_NV_optical_flow) */
#if defined(VK_OHOS_surface)
PFN_vkCreateSurfaceOHOS vkCreateSurfaceOHOS = nullptr;
#endif /* defined(VK_OHOS_surface) */
#if defined(VK_QNX_screen_surface)
PFN_vkCreateScreenSurfaceQNX                        vkCreateScreenSurfaceQNX                        = nullptr;
PFN_vkGetPhysicalDeviceScreenPresentationSupportQNX vkGetPhysicalDeviceScreenPresentationSupportQNX = nullptr;
#endif /* defined(VK_QNX_screen_surface) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
PFN_vkGetPhysicalDevicePresentRectanglesKHR vkGetPhysicalDevicePresentRectanglesKHR = nullptr;
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */

// Device functions
PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
PFN_vkAllocateMemory vkAllocateMemory = nullptr;
PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
PFN_vkBindImageMemory vkBindImageMemory = nullptr;
PFN_vkCmdBeginQuery vkCmdBeginQuery = nullptr;
PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass = nullptr;
PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
PFN_vkCmdBindIndexBuffer vkCmdBindIndexBuffer = nullptr;
PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
PFN_vkCmdBindVertexBuffers vkCmdBindVertexBuffers = nullptr;
PFN_vkCmdBlitImage vkCmdBlitImage = nullptr;
PFN_vkCmdClearAttachments vkCmdClearAttachments = nullptr;
PFN_vkCmdClearColorImage vkCmdClearColorImage = nullptr;
PFN_vkCmdClearDepthStencilImage vkCmdClearDepthStencilImage = nullptr;
PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage = nullptr;
PFN_vkCmdCopyImage vkCmdCopyImage = nullptr;
PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer = nullptr;
PFN_vkCmdCopyQueryPoolResults vkCmdCopyQueryPoolResults = nullptr;
PFN_vkCmdDispatch vkCmdDispatch = nullptr;
PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect = nullptr;
PFN_vkCmdDraw vkCmdDraw = nullptr;
PFN_vkCmdDrawIndexed vkCmdDrawIndexed = nullptr;
PFN_vkCmdDrawIndexedIndirect vkCmdDrawIndexedIndirect = nullptr;
PFN_vkCmdDrawIndirect vkCmdDrawIndirect = nullptr;
PFN_vkCmdEndQuery vkCmdEndQuery = nullptr;
PFN_vkCmdEndRenderPass vkCmdEndRenderPass = nullptr;
PFN_vkCmdExecuteCommands vkCmdExecuteCommands = nullptr;
PFN_vkCmdFillBuffer vkCmdFillBuffer = nullptr;
PFN_vkCmdNextSubpass vkCmdNextSubpass = nullptr;
PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
PFN_vkCmdResetEvent vkCmdResetEvent = nullptr;
PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
PFN_vkCmdResolveImage vkCmdResolveImage = nullptr;
PFN_vkCmdSetBlendConstants vkCmdSetBlendConstants = nullptr;
PFN_vkCmdSetDepthBias vkCmdSetDepthBias = nullptr;
PFN_vkCmdSetDepthBounds vkCmdSetDepthBounds = nullptr;
PFN_vkCmdSetEvent vkCmdSetEvent = nullptr;
PFN_vkCmdSetLineWidth vkCmdSetLineWidth = nullptr;
PFN_vkCmdSetScissor vkCmdSetScissor = nullptr;
PFN_vkCmdSetStencilCompareMask vkCmdSetStencilCompareMask = nullptr;
PFN_vkCmdSetStencilReference vkCmdSetStencilReference = nullptr;
PFN_vkCmdSetStencilWriteMask vkCmdSetStencilWriteMask = nullptr;
PFN_vkCmdSetViewport vkCmdSetViewport = nullptr;
PFN_vkCmdUpdateBuffer vkCmdUpdateBuffer = nullptr;
PFN_vkCmdWaitEvents vkCmdWaitEvents = nullptr;
PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
PFN_vkCreateBuffer vkCreateBuffer = nullptr;
PFN_vkCreateBufferView vkCreateBufferView = nullptr;
PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
PFN_vkCreateEvent vkCreateEvent = nullptr;
PFN_vkCreateFence vkCreateFence = nullptr;
PFN_vkCreateFramebuffer vkCreateFramebuffer = nullptr;
PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines = nullptr;
PFN_vkCreateImage vkCreateImage = nullptr;
PFN_vkCreateImageView vkCreateImageView = nullptr;
PFN_vkCreatePipelineCache vkCreatePipelineCache = nullptr;
PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
PFN_vkCreateRenderPass vkCreateRenderPass = nullptr;
PFN_vkCreateSampler vkCreateSampler = nullptr;
PFN_vkCreateSemaphore vkCreateSemaphore = nullptr;
PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
PFN_vkDestroyBufferView vkDestroyBufferView = nullptr;
PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
PFN_vkDestroyDevice vkDestroyDevice = nullptr;
PFN_vkDestroyEvent vkDestroyEvent = nullptr;
PFN_vkDestroyFence vkDestroyFence = nullptr;
PFN_vkDestroyFramebuffer vkDestroyFramebuffer = nullptr;
PFN_vkDestroyImage vkDestroyImage = nullptr;
PFN_vkDestroyImageView vkDestroyImageView = nullptr;
PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
PFN_vkDestroyPipelineCache vkDestroyPipelineCache = nullptr;
PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
PFN_vkDestroyRenderPass vkDestroyRenderPass = nullptr;
PFN_vkDestroySampler vkDestroySampler = nullptr;
PFN_vkDestroySemaphore vkDestroySemaphore = nullptr;
PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges = nullptr;
PFN_vkFreeCommandBuffers vkFreeCommandBuffers = nullptr;
PFN_vkFreeDescriptorSets vkFreeDescriptorSets = nullptr;
PFN_vkFreeMemory vkFreeMemory = nullptr;
PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
PFN_vkGetDeviceMemoryCommitment vkGetDeviceMemoryCommitment = nullptr;
PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
PFN_vkGetEventStatus vkGetEventStatus = nullptr;
PFN_vkGetFenceStatus vkGetFenceStatus = nullptr;
PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements = nullptr;
PFN_vkGetImageSparseMemoryRequirements vkGetImageSparseMemoryRequirements = nullptr;
PFN_vkGetImageSubresourceLayout vkGetImageSubresourceLayout = nullptr;
PFN_vkGetPipelineCacheData vkGetPipelineCacheData = nullptr;
PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
PFN_vkGetRenderAreaGranularity vkGetRenderAreaGranularity = nullptr;
PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges = nullptr;
PFN_vkMapMemory vkMapMemory = nullptr;
PFN_vkMergePipelineCaches vkMergePipelineCaches = nullptr;
PFN_vkQueueBindSparse vkQueueBindSparse = nullptr;
PFN_vkQueueSubmit vkQueueSubmit = nullptr;
PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
PFN_vkResetCommandBuffer vkResetCommandBuffer = nullptr;
PFN_vkResetCommandPool vkResetCommandPool = nullptr;
PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
PFN_vkResetEvent vkResetEvent = nullptr;
PFN_vkResetFences vkResetFences = nullptr;
PFN_vkSetEvent vkSetEvent = nullptr;
PFN_vkUnmapMemory vkUnmapMemory = nullptr;
PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
PFN_vkWaitForFences vkWaitForFences = nullptr;
#if defined(VK_VERSION_1_1)
PFN_vkBindBufferMemory2 vkBindBufferMemory2 = nullptr;
PFN_vkBindImageMemory2 vkBindImageMemory2 = nullptr;
PFN_vkCmdDispatchBase vkCmdDispatchBase = nullptr;
PFN_vkCmdSetDeviceMask vkCmdSetDeviceMask = nullptr;
PFN_vkCreateDescriptorUpdateTemplate vkCreateDescriptorUpdateTemplate = nullptr;
PFN_vkCreateSamplerYcbcrConversion vkCreateSamplerYcbcrConversion = nullptr;
PFN_vkDestroyDescriptorUpdateTemplate vkDestroyDescriptorUpdateTemplate = nullptr;
PFN_vkDestroySamplerYcbcrConversion vkDestroySamplerYcbcrConversion = nullptr;
PFN_vkGetBufferMemoryRequirements2 vkGetBufferMemoryRequirements2 = nullptr;
PFN_vkGetDescriptorSetLayoutSupport vkGetDescriptorSetLayoutSupport = nullptr;
PFN_vkGetDeviceGroupPeerMemoryFeatures vkGetDeviceGroupPeerMemoryFeatures = nullptr;
PFN_vkGetDeviceQueue2 vkGetDeviceQueue2 = nullptr;
PFN_vkGetImageMemoryRequirements2 vkGetImageMemoryRequirements2 = nullptr;
PFN_vkGetImageSparseMemoryRequirements2 vkGetImageSparseMemoryRequirements2 = nullptr;
PFN_vkTrimCommandPool vkTrimCommandPool = nullptr;
PFN_vkUpdateDescriptorSetWithTemplate vkUpdateDescriptorSetWithTemplate = nullptr;
#endif /* defined(VK_VERSION_1_1) */
#if defined(VK_VERSION_1_2)
PFN_vkCmdBeginRenderPass2 vkCmdBeginRenderPass2 = nullptr;
PFN_vkCmdDrawIndexedIndirectCount vkCmdDrawIndexedIndirectCount = nullptr;
PFN_vkCmdDrawIndirectCount vkCmdDrawIndirectCount = nullptr;
PFN_vkCmdEndRenderPass2 vkCmdEndRenderPass2 = nullptr;
PFN_vkCmdNextSubpass2 vkCmdNextSubpass2 = nullptr;
PFN_vkCreateRenderPass2 vkCreateRenderPass2 = nullptr;
PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress = nullptr;
PFN_vkGetBufferOpaqueCaptureAddress vkGetBufferOpaqueCaptureAddress = nullptr;
PFN_vkGetDeviceMemoryOpaqueCaptureAddress vkGetDeviceMemoryOpaqueCaptureAddress = nullptr;
PFN_vkGetSemaphoreCounterValue vkGetSemaphoreCounterValue = nullptr;
PFN_vkResetQueryPool vkResetQueryPool = nullptr;
PFN_vkSignalSemaphore vkSignalSemaphore = nullptr;
PFN_vkWaitSemaphores vkWaitSemaphores = nullptr;
#endif /* defined(VK_VERSION_1_2) */
#if defined(VK_VERSION_1_3)
PFN_vkCmdBeginRendering vkCmdBeginRendering = nullptr;
PFN_vkCmdBindVertexBuffers2 vkCmdBindVertexBuffers2 = nullptr;
PFN_vkCmdBlitImage2 vkCmdBlitImage2 = nullptr;
PFN_vkCmdCopyBuffer2 vkCmdCopyBuffer2 = nullptr;
PFN_vkCmdCopyBufferToImage2 vkCmdCopyBufferToImage2 = nullptr;
PFN_vkCmdCopyImage2 vkCmdCopyImage2 = nullptr;
PFN_vkCmdCopyImageToBuffer2 vkCmdCopyImageToBuffer2 = nullptr;
PFN_vkCmdEndRendering vkCmdEndRendering = nullptr;
PFN_vkCmdPipelineBarrier2 vkCmdPipelineBarrier2 = nullptr;
PFN_vkCmdResetEvent2 vkCmdResetEvent2 = nullptr;
PFN_vkCmdResolveImage2 vkCmdResolveImage2 = nullptr;
PFN_vkCmdSetCullMode vkCmdSetCullMode = nullptr;
PFN_vkCmdSetDepthBiasEnable vkCmdSetDepthBiasEnable = nullptr;
PFN_vkCmdSetDepthBoundsTestEnable vkCmdSetDepthBoundsTestEnable = nullptr;
PFN_vkCmdSetDepthCompareOp vkCmdSetDepthCompareOp = nullptr;
PFN_vkCmdSetDepthTestEnable vkCmdSetDepthTestEnable = nullptr;
PFN_vkCmdSetDepthWriteEnable vkCmdSetDepthWriteEnable = nullptr;
PFN_vkCmdSetEvent2 vkCmdSetEvent2 = nullptr;
PFN_vkCmdSetFrontFace vkCmdSetFrontFace = nullptr;
PFN_vkCmdSetPrimitiveRestartEnable vkCmdSetPrimitiveRestartEnable = nullptr;
PFN_vkCmdSetPrimitiveTopology vkCmdSetPrimitiveTopology = nullptr;
PFN_vkCmdSetRasterizerDiscardEnable vkCmdSetRasterizerDiscardEnable = nullptr;
PFN_vkCmdSetScissorWithCount vkCmdSetScissorWithCount = nullptr;
PFN_vkCmdSetStencilOp vkCmdSetStencilOp = nullptr;
PFN_vkCmdSetStencilTestEnable vkCmdSetStencilTestEnable = nullptr;
PFN_vkCmdSetViewportWithCount vkCmdSetViewportWithCount = nullptr;
PFN_vkCmdWaitEvents2 vkCmdWaitEvents2 = nullptr;
PFN_vkCmdWriteTimestamp2 vkCmdWriteTimestamp2 = nullptr;
PFN_vkCreatePrivateDataSlot vkCreatePrivateDataSlot = nullptr;
PFN_vkDestroyPrivateDataSlot vkDestroyPrivateDataSlot = nullptr;
PFN_vkGetDeviceBufferMemoryRequirements vkGetDeviceBufferMemoryRequirements = nullptr;
PFN_vkGetDeviceImageMemoryRequirements vkGetDeviceImageMemoryRequirements = nullptr;
PFN_vkGetDeviceImageSparseMemoryRequirements vkGetDeviceImageSparseMemoryRequirements = nullptr;
PFN_vkGetPrivateData vkGetPrivateData = nullptr;
PFN_vkQueueSubmit2 vkQueueSubmit2 = nullptr;
PFN_vkSetPrivateData vkSetPrivateData = nullptr;
#endif /* defined(VK_VERSION_1_3) */
#if defined(VK_VERSION_1_4)
PFN_vkCmdBindDescriptorSets2 vkCmdBindDescriptorSets2 = nullptr;
PFN_vkCmdBindIndexBuffer2 vkCmdBindIndexBuffer2 = nullptr;
PFN_vkCmdPushConstants2 vkCmdPushConstants2 = nullptr;
PFN_vkCmdPushDescriptorSet vkCmdPushDescriptorSet = nullptr;
PFN_vkCmdPushDescriptorSet2 vkCmdPushDescriptorSet2 = nullptr;
PFN_vkCmdPushDescriptorSetWithTemplate vkCmdPushDescriptorSetWithTemplate = nullptr;
PFN_vkCmdPushDescriptorSetWithTemplate2 vkCmdPushDescriptorSetWithTemplate2 = nullptr;
PFN_vkCmdSetLineStipple vkCmdSetLineStipple = nullptr;
PFN_vkCmdSetRenderingAttachmentLocations vkCmdSetRenderingAttachmentLocations = nullptr;
PFN_vkCmdSetRenderingInputAttachmentIndices vkCmdSetRenderingInputAttachmentIndices = nullptr;
PFN_vkCopyImageToImage vkCopyImageToImage = nullptr;
PFN_vkCopyImageToMemory vkCopyImageToMemory = nullptr;
PFN_vkCopyMemoryToImage vkCopyMemoryToImage = nullptr;
PFN_vkGetDeviceImageSubresourceLayout vkGetDeviceImageSubresourceLayout = nullptr;
PFN_vkGetImageSubresourceLayout2 vkGetImageSubresourceLayout2 = nullptr;
PFN_vkGetRenderingAreaGranularity vkGetRenderingAreaGranularity = nullptr;
PFN_vkMapMemory2 vkMapMemory2 = nullptr;
PFN_vkTransitionImageLayout vkTransitionImageLayout = nullptr;
PFN_vkUnmapMemory2 vkUnmapMemory2 = nullptr;
#endif /* defined(VK_VERSION_1_4) */
#if defined(VK_AMDX_shader_enqueue)
PFN_vkCmdDispatchGraphAMDX vkCmdDispatchGraphAMDX = nullptr;
PFN_vkCmdDispatchGraphIndirectAMDX vkCmdDispatchGraphIndirectAMDX = nullptr;
PFN_vkCmdDispatchGraphIndirectCountAMDX vkCmdDispatchGraphIndirectCountAMDX = nullptr;
PFN_vkCmdInitializeGraphScratchMemoryAMDX vkCmdInitializeGraphScratchMemoryAMDX = nullptr;
PFN_vkCreateExecutionGraphPipelinesAMDX vkCreateExecutionGraphPipelinesAMDX = nullptr;
PFN_vkGetExecutionGraphPipelineNodeIndexAMDX vkGetExecutionGraphPipelineNodeIndexAMDX = nullptr;
PFN_vkGetExecutionGraphPipelineScratchSizeAMDX vkGetExecutionGraphPipelineScratchSizeAMDX = nullptr;
#endif /* defined(VK_AMDX_shader_enqueue) */
#if defined(VK_AMD_anti_lag)
PFN_vkAntiLagUpdateAMD vkAntiLagUpdateAMD = nullptr;
#endif /* defined(VK_AMD_anti_lag) */
#if defined(VK_AMD_buffer_marker)
PFN_vkCmdWriteBufferMarkerAMD vkCmdWriteBufferMarkerAMD = nullptr;
#endif /* defined(VK_AMD_buffer_marker) */
#if defined(VK_AMD_buffer_marker) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2))
PFN_vkCmdWriteBufferMarker2AMD vkCmdWriteBufferMarker2AMD = nullptr;
#endif /* defined(VK_AMD_buffer_marker) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)) */
#if defined(VK_AMD_display_native_hdr)
PFN_vkSetLocalDimmingAMD vkSetLocalDimmingAMD = nullptr;
#endif /* defined(VK_AMD_display_native_hdr) */
#if defined(VK_AMD_draw_indirect_count)
PFN_vkCmdDrawIndexedIndirectCountAMD vkCmdDrawIndexedIndirectCountAMD = nullptr;
PFN_vkCmdDrawIndirectCountAMD vkCmdDrawIndirectCountAMD = nullptr;
#endif /* defined(VK_AMD_draw_indirect_count) */
#if defined(VK_AMD_shader_info)
PFN_vkGetShaderInfoAMD vkGetShaderInfoAMD = nullptr;
#endif /* defined(VK_AMD_shader_info) */
#if defined(VK_ANDROID_external_memory_android_hardware_buffer)
PFN_vkGetAndroidHardwareBufferPropertiesANDROID vkGetAndroidHardwareBufferPropertiesANDROID = nullptr;
PFN_vkGetMemoryAndroidHardwareBufferANDROID vkGetMemoryAndroidHardwareBufferANDROID = nullptr;
#endif /* defined(VK_ANDROID_external_memory_android_hardware_buffer) */
#if defined(VK_ARM_data_graph)
PFN_vkBindDataGraphPipelineSessionMemoryARM vkBindDataGraphPipelineSessionMemoryARM = nullptr;
PFN_vkCmdDispatchDataGraphARM vkCmdDispatchDataGraphARM = nullptr;
PFN_vkCreateDataGraphPipelineSessionARM vkCreateDataGraphPipelineSessionARM = nullptr;
PFN_vkCreateDataGraphPipelinesARM vkCreateDataGraphPipelinesARM = nullptr;
PFN_vkDestroyDataGraphPipelineSessionARM vkDestroyDataGraphPipelineSessionARM = nullptr;
PFN_vkGetDataGraphPipelineAvailablePropertiesARM vkGetDataGraphPipelineAvailablePropertiesARM = nullptr;
PFN_vkGetDataGraphPipelinePropertiesARM vkGetDataGraphPipelinePropertiesARM = nullptr;
PFN_vkGetDataGraphPipelineSessionBindPointRequirementsARM vkGetDataGraphPipelineSessionBindPointRequirementsARM = nullptr;
PFN_vkGetDataGraphPipelineSessionMemoryRequirementsARM vkGetDataGraphPipelineSessionMemoryRequirementsARM = nullptr;
#endif /* defined(VK_ARM_data_graph) */
#if defined(VK_ARM_tensors)
PFN_vkBindTensorMemoryARM vkBindTensorMemoryARM = nullptr;
PFN_vkCmdCopyTensorARM vkCmdCopyTensorARM = nullptr;
PFN_vkCreateTensorARM vkCreateTensorARM = nullptr;
PFN_vkCreateTensorViewARM vkCreateTensorViewARM = nullptr;
PFN_vkDestroyTensorARM vkDestroyTensorARM = nullptr;
PFN_vkDestroyTensorViewARM vkDestroyTensorViewARM = nullptr;
PFN_vkGetDeviceTensorMemoryRequirementsARM vkGetDeviceTensorMemoryRequirementsARM = nullptr;
PFN_vkGetTensorMemoryRequirementsARM vkGetTensorMemoryRequirementsARM = nullptr;
#endif /* defined(VK_ARM_tensors) */
#if defined(VK_ARM_tensors) && defined(VK_EXT_descriptor_buffer)
PFN_vkGetTensorOpaqueCaptureDescriptorDataARM vkGetTensorOpaqueCaptureDescriptorDataARM = nullptr;
PFN_vkGetTensorViewOpaqueCaptureDescriptorDataARM vkGetTensorViewOpaqueCaptureDescriptorDataARM = nullptr;
#endif /* defined(VK_ARM_tensors) && defined(VK_EXT_descriptor_buffer) */
#if defined(VK_EXT_attachment_feedback_loop_dynamic_state)
PFN_vkCmdSetAttachmentFeedbackLoopEnableEXT vkCmdSetAttachmentFeedbackLoopEnableEXT = nullptr;
#endif /* defined(VK_EXT_attachment_feedback_loop_dynamic_state) */
#if defined(VK_EXT_buffer_device_address)
PFN_vkGetBufferDeviceAddressEXT vkGetBufferDeviceAddressEXT = nullptr;
#endif /* defined(VK_EXT_buffer_device_address) */
#if defined(VK_EXT_calibrated_timestamps)
PFN_vkGetCalibratedTimestampsEXT vkGetCalibratedTimestampsEXT = nullptr;
#endif /* defined(VK_EXT_calibrated_timestamps) */
#if defined(VK_EXT_color_write_enable)
PFN_vkCmdSetColorWriteEnableEXT vkCmdSetColorWriteEnableEXT = nullptr;
#endif /* defined(VK_EXT_color_write_enable) */
#if defined(VK_EXT_conditional_rendering)
PFN_vkCmdBeginConditionalRenderingEXT vkCmdBeginConditionalRenderingEXT = nullptr;
PFN_vkCmdEndConditionalRenderingEXT vkCmdEndConditionalRenderingEXT = nullptr;
#endif /* defined(VK_EXT_conditional_rendering) */
#if defined(VK_EXT_debug_marker)
PFN_vkCmdDebugMarkerBeginEXT vkCmdDebugMarkerBeginEXT = nullptr;
PFN_vkCmdDebugMarkerEndEXT vkCmdDebugMarkerEndEXT = nullptr;
PFN_vkCmdDebugMarkerInsertEXT vkCmdDebugMarkerInsertEXT = nullptr;
PFN_vkDebugMarkerSetObjectNameEXT vkDebugMarkerSetObjectNameEXT = nullptr;
PFN_vkDebugMarkerSetObjectTagEXT vkDebugMarkerSetObjectTagEXT = nullptr;
#endif /* defined(VK_EXT_debug_marker) */
#if defined(VK_EXT_depth_bias_control)
PFN_vkCmdSetDepthBias2EXT vkCmdSetDepthBias2EXT = nullptr;
#endif /* defined(VK_EXT_depth_bias_control) */
#if defined(VK_EXT_descriptor_buffer)
PFN_vkCmdBindDescriptorBufferEmbeddedSamplersEXT vkCmdBindDescriptorBufferEmbeddedSamplersEXT = nullptr;
PFN_vkCmdBindDescriptorBuffersEXT vkCmdBindDescriptorBuffersEXT = nullptr;
PFN_vkCmdSetDescriptorBufferOffsetsEXT vkCmdSetDescriptorBufferOffsetsEXT = nullptr;
PFN_vkGetBufferOpaqueCaptureDescriptorDataEXT vkGetBufferOpaqueCaptureDescriptorDataEXT = nullptr;
PFN_vkGetDescriptorEXT vkGetDescriptorEXT = nullptr;
PFN_vkGetDescriptorSetLayoutBindingOffsetEXT vkGetDescriptorSetLayoutBindingOffsetEXT = nullptr;
PFN_vkGetDescriptorSetLayoutSizeEXT vkGetDescriptorSetLayoutSizeEXT = nullptr;
PFN_vkGetImageOpaqueCaptureDescriptorDataEXT vkGetImageOpaqueCaptureDescriptorDataEXT = nullptr;
PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT vkGetImageViewOpaqueCaptureDescriptorDataEXT = nullptr;
PFN_vkGetSamplerOpaqueCaptureDescriptorDataEXT vkGetSamplerOpaqueCaptureDescriptorDataEXT = nullptr;
#endif /* defined(VK_EXT_descriptor_buffer) */
#if defined(VK_EXT_descriptor_buffer) && (defined(VK_KHR_acceleration_structure) || defined(VK_NV_ray_tracing))
PFN_vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT = nullptr;
#endif /* defined(VK_EXT_descriptor_buffer) && (defined(VK_KHR_acceleration_structure) || defined(VK_NV_ray_tracing)) */
#if defined(VK_EXT_device_fault)
PFN_vkGetDeviceFaultInfoEXT vkGetDeviceFaultInfoEXT = nullptr;
#endif /* defined(VK_EXT_device_fault) */
#if defined(VK_EXT_device_generated_commands)
PFN_vkCmdExecuteGeneratedCommandsEXT vkCmdExecuteGeneratedCommandsEXT = nullptr;
PFN_vkCmdPreprocessGeneratedCommandsEXT vkCmdPreprocessGeneratedCommandsEXT = nullptr;
PFN_vkCreateIndirectCommandsLayoutEXT vkCreateIndirectCommandsLayoutEXT = nullptr;
PFN_vkCreateIndirectExecutionSetEXT vkCreateIndirectExecutionSetEXT = nullptr;
PFN_vkDestroyIndirectCommandsLayoutEXT vkDestroyIndirectCommandsLayoutEXT = nullptr;
PFN_vkDestroyIndirectExecutionSetEXT vkDestroyIndirectExecutionSetEXT = nullptr;
PFN_vkGetGeneratedCommandsMemoryRequirementsEXT vkGetGeneratedCommandsMemoryRequirementsEXT = nullptr;
PFN_vkUpdateIndirectExecutionSetPipelineEXT vkUpdateIndirectExecutionSetPipelineEXT = nullptr;
PFN_vkUpdateIndirectExecutionSetShaderEXT vkUpdateIndirectExecutionSetShaderEXT = nullptr;
#endif /* defined(VK_EXT_device_generated_commands) */
#if defined(VK_EXT_discard_rectangles)
PFN_vkCmdSetDiscardRectangleEXT vkCmdSetDiscardRectangleEXT = nullptr;
#endif /* defined(VK_EXT_discard_rectangles) */
#if defined(VK_EXT_discard_rectangles) && VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION >= 2
PFN_vkCmdSetDiscardRectangleEnableEXT vkCmdSetDiscardRectangleEnableEXT = nullptr;
PFN_vkCmdSetDiscardRectangleModeEXT vkCmdSetDiscardRectangleModeEXT = nullptr;
#endif /* defined(VK_EXT_discard_rectangles) && VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION >= 2 */
#if defined(VK_EXT_display_control)
PFN_vkDisplayPowerControlEXT vkDisplayPowerControlEXT = nullptr;
PFN_vkGetSwapchainCounterEXT vkGetSwapchainCounterEXT = nullptr;
PFN_vkRegisterDeviceEventEXT vkRegisterDeviceEventEXT = nullptr;
PFN_vkRegisterDisplayEventEXT vkRegisterDisplayEventEXT = nullptr;
#endif /* defined(VK_EXT_display_control) */
#if defined(VK_EXT_external_memory_host)
PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT = nullptr;
#endif /* defined(VK_EXT_external_memory_host) */
#if defined(VK_EXT_external_memory_metal)
PFN_vkGetMemoryMetalHandleEXT vkGetMemoryMetalHandleEXT = nullptr;
PFN_vkGetMemoryMetalHandlePropertiesEXT vkGetMemoryMetalHandlePropertiesEXT = nullptr;
#endif /* defined(VK_EXT_external_memory_metal) */
#if defined(VK_EXT_fragment_density_map_offset)
PFN_vkCmdEndRendering2EXT vkCmdEndRendering2EXT = nullptr;
#endif /* defined(VK_EXT_fragment_density_map_offset) */
#if defined(VK_EXT_full_screen_exclusive)
PFN_vkAcquireFullScreenExclusiveModeEXT vkAcquireFullScreenExclusiveModeEXT = nullptr;
PFN_vkReleaseFullScreenExclusiveModeEXT vkReleaseFullScreenExclusiveModeEXT = nullptr;
#endif /* defined(VK_EXT_full_screen_exclusive) */
#if defined(VK_EXT_full_screen_exclusive) && (defined(VK_KHR_device_group) || defined(VK_VERSION_1_1))
PFN_vkGetDeviceGroupSurfacePresentModes2EXT vkGetDeviceGroupSurfacePresentModes2EXT = nullptr;
#endif /* defined(VK_EXT_full_screen_exclusive) && (defined(VK_KHR_device_group) || defined(VK_VERSION_1_1)) */
#if defined(VK_EXT_hdr_metadata)
PFN_vkSetHdrMetadataEXT vkSetHdrMetadataEXT = nullptr;
#endif /* defined(VK_EXT_hdr_metadata) */
#if defined(VK_EXT_host_image_copy)
PFN_vkCopyImageToImageEXT vkCopyImageToImageEXT = nullptr;
PFN_vkCopyImageToMemoryEXT vkCopyImageToMemoryEXT = nullptr;
PFN_vkCopyMemoryToImageEXT vkCopyMemoryToImageEXT = nullptr;
PFN_vkTransitionImageLayoutEXT vkTransitionImageLayoutEXT = nullptr;
#endif /* defined(VK_EXT_host_image_copy) */
#if defined(VK_EXT_host_query_reset)
PFN_vkResetQueryPoolEXT vkResetQueryPoolEXT = nullptr;
#endif /* defined(VK_EXT_host_query_reset) */
#if defined(VK_EXT_image_drm_format_modifier)
PFN_vkGetImageDrmFormatModifierPropertiesEXT vkGetImageDrmFormatModifierPropertiesEXT = nullptr;
#endif /* defined(VK_EXT_image_drm_format_modifier) */
#if defined(VK_EXT_line_rasterization)
PFN_vkCmdSetLineStippleEXT vkCmdSetLineStippleEXT = nullptr;
#endif /* defined(VK_EXT_line_rasterization) */
#if defined(VK_EXT_memory_decompression)
PFN_vkCmdDecompressMemoryEXT vkCmdDecompressMemoryEXT = nullptr;
PFN_vkCmdDecompressMemoryIndirectCountEXT vkCmdDecompressMemoryIndirectCountEXT = nullptr;
#endif /* defined(VK_EXT_memory_decompression) */
#if defined(VK_EXT_mesh_shader)
PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT = nullptr;
PFN_vkCmdDrawMeshTasksIndirectEXT vkCmdDrawMeshTasksIndirectEXT = nullptr;
#endif /* defined(VK_EXT_mesh_shader) */
#if defined(VK_EXT_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count))
PFN_vkCmdDrawMeshTasksIndirectCountEXT vkCmdDrawMeshTasksIndirectCountEXT = nullptr;
#endif /* defined(VK_EXT_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count)) */
#if defined(VK_EXT_metal_objects)
PFN_vkExportMetalObjectsEXT vkExportMetalObjectsEXT = nullptr;
#endif /* defined(VK_EXT_metal_objects) */
#if defined(VK_EXT_multi_draw)
PFN_vkCmdDrawMultiEXT vkCmdDrawMultiEXT = nullptr;
PFN_vkCmdDrawMultiIndexedEXT vkCmdDrawMultiIndexedEXT = nullptr;
#endif /* defined(VK_EXT_multi_draw) */
#if defined(VK_EXT_opacity_micromap)
PFN_vkBuildMicromapsEXT vkBuildMicromapsEXT = nullptr;
PFN_vkCmdBuildMicromapsEXT vkCmdBuildMicromapsEXT = nullptr;
PFN_vkCmdCopyMemoryToMicromapEXT vkCmdCopyMemoryToMicromapEXT = nullptr;
PFN_vkCmdCopyMicromapEXT vkCmdCopyMicromapEXT = nullptr;
PFN_vkCmdCopyMicromapToMemoryEXT vkCmdCopyMicromapToMemoryEXT = nullptr;
PFN_vkCmdWriteMicromapsPropertiesEXT vkCmdWriteMicromapsPropertiesEXT = nullptr;
PFN_vkCopyMemoryToMicromapEXT vkCopyMemoryToMicromapEXT = nullptr;
PFN_vkCopyMicromapEXT vkCopyMicromapEXT = nullptr;
PFN_vkCopyMicromapToMemoryEXT vkCopyMicromapToMemoryEXT = nullptr;
PFN_vkCreateMicromapEXT vkCreateMicromapEXT = nullptr;
PFN_vkDestroyMicromapEXT vkDestroyMicromapEXT = nullptr;
PFN_vkGetDeviceMicromapCompatibilityEXT vkGetDeviceMicromapCompatibilityEXT = nullptr;
PFN_vkGetMicromapBuildSizesEXT vkGetMicromapBuildSizesEXT = nullptr;
PFN_vkWriteMicromapsPropertiesEXT vkWriteMicromapsPropertiesEXT = nullptr;
#endif /* defined(VK_EXT_opacity_micromap) */
#if defined(VK_EXT_pageable_device_local_memory)
PFN_vkSetDeviceMemoryPriorityEXT vkSetDeviceMemoryPriorityEXT = nullptr;
#endif /* defined(VK_EXT_pageable_device_local_memory) */
#if defined(VK_EXT_pipeline_properties)
PFN_vkGetPipelinePropertiesEXT vkGetPipelinePropertiesEXT = nullptr;
#endif /* defined(VK_EXT_pipeline_properties) */
#if defined(VK_EXT_private_data)
PFN_vkCreatePrivateDataSlotEXT vkCreatePrivateDataSlotEXT = nullptr;
PFN_vkDestroyPrivateDataSlotEXT vkDestroyPrivateDataSlotEXT = nullptr;
PFN_vkGetPrivateDataEXT vkGetPrivateDataEXT = nullptr;
PFN_vkSetPrivateDataEXT vkSetPrivateDataEXT = nullptr;
#endif /* defined(VK_EXT_private_data) */
#if defined(VK_EXT_sample_locations)
PFN_vkCmdSetSampleLocationsEXT vkCmdSetSampleLocationsEXT = nullptr;
#endif /* defined(VK_EXT_sample_locations) */
#if defined(VK_EXT_shader_module_identifier)
PFN_vkGetShaderModuleCreateInfoIdentifierEXT vkGetShaderModuleCreateInfoIdentifierEXT = nullptr;
PFN_vkGetShaderModuleIdentifierEXT vkGetShaderModuleIdentifierEXT = nullptr;
#endif /* defined(VK_EXT_shader_module_identifier) */
#if defined(VK_EXT_shader_object)
PFN_vkCmdBindShadersEXT vkCmdBindShadersEXT = nullptr;
PFN_vkCreateShadersEXT vkCreateShadersEXT = nullptr;
PFN_vkDestroyShaderEXT vkDestroyShaderEXT = nullptr;
PFN_vkGetShaderBinaryDataEXT vkGetShaderBinaryDataEXT = nullptr;
#endif /* defined(VK_EXT_shader_object) */
#if defined(VK_EXT_swapchain_maintenance1)
PFN_vkReleaseSwapchainImagesEXT vkReleaseSwapchainImagesEXT = nullptr;
#endif /* defined(VK_EXT_swapchain_maintenance1) */
#if defined(VK_EXT_transform_feedback)
PFN_vkCmdBeginQueryIndexedEXT vkCmdBeginQueryIndexedEXT = nullptr;
PFN_vkCmdBeginTransformFeedbackEXT vkCmdBeginTransformFeedbackEXT = nullptr;
PFN_vkCmdBindTransformFeedbackBuffersEXT vkCmdBindTransformFeedbackBuffersEXT = nullptr;
PFN_vkCmdDrawIndirectByteCountEXT vkCmdDrawIndirectByteCountEXT = nullptr;
PFN_vkCmdEndQueryIndexedEXT vkCmdEndQueryIndexedEXT = nullptr;
PFN_vkCmdEndTransformFeedbackEXT vkCmdEndTransformFeedbackEXT = nullptr;
#endif /* defined(VK_EXT_transform_feedback) */
#if defined(VK_EXT_validation_cache)
PFN_vkCreateValidationCacheEXT vkCreateValidationCacheEXT = nullptr;
PFN_vkDestroyValidationCacheEXT vkDestroyValidationCacheEXT = nullptr;
PFN_vkGetValidationCacheDataEXT vkGetValidationCacheDataEXT = nullptr;
PFN_vkMergeValidationCachesEXT vkMergeValidationCachesEXT = nullptr;
#endif /* defined(VK_EXT_validation_cache) */
#if defined(VK_FUCHSIA_buffer_collection)
PFN_vkCreateBufferCollectionFUCHSIA vkCreateBufferCollectionFUCHSIA = nullptr;
PFN_vkDestroyBufferCollectionFUCHSIA vkDestroyBufferCollectionFUCHSIA = nullptr;
PFN_vkGetBufferCollectionPropertiesFUCHSIA vkGetBufferCollectionPropertiesFUCHSIA = nullptr;
PFN_vkSetBufferCollectionBufferConstraintsFUCHSIA vkSetBufferCollectionBufferConstraintsFUCHSIA = nullptr;
PFN_vkSetBufferCollectionImageConstraintsFUCHSIA vkSetBufferCollectionImageConstraintsFUCHSIA = nullptr;
#endif /* defined(VK_FUCHSIA_buffer_collection) */
#if defined(VK_FUCHSIA_external_memory)
PFN_vkGetMemoryZirconHandleFUCHSIA vkGetMemoryZirconHandleFUCHSIA = nullptr;
PFN_vkGetMemoryZirconHandlePropertiesFUCHSIA vkGetMemoryZirconHandlePropertiesFUCHSIA = nullptr;
#endif /* defined(VK_FUCHSIA_external_memory) */
#if defined(VK_FUCHSIA_external_semaphore)
PFN_vkGetSemaphoreZirconHandleFUCHSIA vkGetSemaphoreZirconHandleFUCHSIA = nullptr;
PFN_vkImportSemaphoreZirconHandleFUCHSIA vkImportSemaphoreZirconHandleFUCHSIA = nullptr;
#endif /* defined(VK_FUCHSIA_external_semaphore) */
#if defined(VK_GOOGLE_display_timing)
PFN_vkGetPastPresentationTimingGOOGLE vkGetPastPresentationTimingGOOGLE = nullptr;
PFN_vkGetRefreshCycleDurationGOOGLE vkGetRefreshCycleDurationGOOGLE = nullptr;
#endif /* defined(VK_GOOGLE_display_timing) */
#if defined(VK_HUAWEI_cluster_culling_shader)
PFN_vkCmdDrawClusterHUAWEI vkCmdDrawClusterHUAWEI = nullptr;
PFN_vkCmdDrawClusterIndirectHUAWEI vkCmdDrawClusterIndirectHUAWEI = nullptr;
#endif /* defined(VK_HUAWEI_cluster_culling_shader) */
#if defined(VK_HUAWEI_invocation_mask)
PFN_vkCmdBindInvocationMaskHUAWEI vkCmdBindInvocationMaskHUAWEI = nullptr;
#endif /* defined(VK_HUAWEI_invocation_mask) */
#if defined(VK_HUAWEI_subpass_shading) && VK_HUAWEI_SUBPASS_SHADING_SPEC_VERSION >= 2
PFN_vkGetDeviceSubpassShadingMaxWorkgroupSizeHUAWEI vkGetDeviceSubpassShadingMaxWorkgroupSizeHUAWEI = nullptr;
#endif /* defined(VK_HUAWEI_subpass_shading) && VK_HUAWEI_SUBPASS_SHADING_SPEC_VERSION >= 2 */
#if defined(VK_HUAWEI_subpass_shading)
PFN_vkCmdSubpassShadingHUAWEI vkCmdSubpassShadingHUAWEI = nullptr;
#endif /* defined(VK_HUAWEI_subpass_shading) */
#if defined(VK_INTEL_performance_query)
PFN_vkAcquirePerformanceConfigurationINTEL vkAcquirePerformanceConfigurationINTEL = nullptr;
PFN_vkCmdSetPerformanceMarkerINTEL vkCmdSetPerformanceMarkerINTEL = nullptr;
PFN_vkCmdSetPerformanceOverrideINTEL vkCmdSetPerformanceOverrideINTEL = nullptr;
PFN_vkCmdSetPerformanceStreamMarkerINTEL vkCmdSetPerformanceStreamMarkerINTEL = nullptr;
PFN_vkGetPerformanceParameterINTEL vkGetPerformanceParameterINTEL = nullptr;
PFN_vkInitializePerformanceApiINTEL vkInitializePerformanceApiINTEL = nullptr;
PFN_vkQueueSetPerformanceConfigurationINTEL vkQueueSetPerformanceConfigurationINTEL = nullptr;
PFN_vkReleasePerformanceConfigurationINTEL vkReleasePerformanceConfigurationINTEL = nullptr;
PFN_vkUninitializePerformanceApiINTEL vkUninitializePerformanceApiINTEL = nullptr;
#endif /* defined(VK_INTEL_performance_query) */
#if defined(VK_KHR_acceleration_structure)
PFN_vkBuildAccelerationStructuresKHR vkBuildAccelerationStructuresKHR = nullptr;
PFN_vkCmdBuildAccelerationStructuresIndirectKHR vkCmdBuildAccelerationStructuresIndirectKHR = nullptr;
PFN_vkCmdBuildAccelerationStructuresKHR vkCmdBuildAccelerationStructuresKHR = nullptr;
PFN_vkCmdCopyAccelerationStructureKHR vkCmdCopyAccelerationStructureKHR = nullptr;
PFN_vkCmdCopyAccelerationStructureToMemoryKHR vkCmdCopyAccelerationStructureToMemoryKHR = nullptr;
PFN_vkCmdCopyMemoryToAccelerationStructureKHR vkCmdCopyMemoryToAccelerationStructureKHR = nullptr;
PFN_vkCmdWriteAccelerationStructuresPropertiesKHR vkCmdWriteAccelerationStructuresPropertiesKHR = nullptr;
PFN_vkCopyAccelerationStructureKHR vkCopyAccelerationStructureKHR = nullptr;
PFN_vkCopyAccelerationStructureToMemoryKHR vkCopyAccelerationStructureToMemoryKHR = nullptr;
PFN_vkCopyMemoryToAccelerationStructureKHR vkCopyMemoryToAccelerationStructureKHR = nullptr;
PFN_vkCreateAccelerationStructureKHR vkCreateAccelerationStructureKHR = nullptr;
PFN_vkDestroyAccelerationStructureKHR vkDestroyAccelerationStructureKHR = nullptr;
PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR = nullptr;
PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR = nullptr;
PFN_vkGetDeviceAccelerationStructureCompatibilityKHR vkGetDeviceAccelerationStructureCompatibilityKHR = nullptr;
PFN_vkWriteAccelerationStructuresPropertiesKHR vkWriteAccelerationStructuresPropertiesKHR = nullptr;
#endif /* defined(VK_KHR_acceleration_structure) */
#if defined(VK_KHR_bind_memory2)
PFN_vkBindBufferMemory2KHR vkBindBufferMemory2KHR = nullptr;
PFN_vkBindImageMemory2KHR vkBindImageMemory2KHR = nullptr;
#endif /* defined(VK_KHR_bind_memory2) */
#if defined(VK_KHR_buffer_device_address)
PFN_vkGetBufferDeviceAddressKHR vkGetBufferDeviceAddressKHR = nullptr;
PFN_vkGetBufferOpaqueCaptureAddressKHR vkGetBufferOpaqueCaptureAddressKHR = nullptr;
PFN_vkGetDeviceMemoryOpaqueCaptureAddressKHR vkGetDeviceMemoryOpaqueCaptureAddressKHR = nullptr;
#endif /* defined(VK_KHR_buffer_device_address) */
#if defined(VK_KHR_calibrated_timestamps)
PFN_vkGetCalibratedTimestampsKHR vkGetCalibratedTimestampsKHR = nullptr;
#endif /* defined(VK_KHR_calibrated_timestamps) */
#if defined(VK_KHR_copy_commands2)
PFN_vkCmdBlitImage2KHR vkCmdBlitImage2KHR = nullptr;
PFN_vkCmdCopyBuffer2KHR vkCmdCopyBuffer2KHR = nullptr;
PFN_vkCmdCopyBufferToImage2KHR vkCmdCopyBufferToImage2KHR = nullptr;
PFN_vkCmdCopyImage2KHR vkCmdCopyImage2KHR = nullptr;
PFN_vkCmdCopyImageToBuffer2KHR vkCmdCopyImageToBuffer2KHR = nullptr;
PFN_vkCmdResolveImage2KHR vkCmdResolveImage2KHR = nullptr;
#endif /* defined(VK_KHR_copy_commands2) */
#if defined(VK_KHR_copy_memory_indirect)
PFN_vkCmdCopyMemoryIndirectKHR vkCmdCopyMemoryIndirectKHR = nullptr;
PFN_vkCmdCopyMemoryToImageIndirectKHR vkCmdCopyMemoryToImageIndirectKHR = nullptr;
#endif /* defined(VK_KHR_copy_memory_indirect) */
#if defined(VK_KHR_create_renderpass2)
PFN_vkCmdBeginRenderPass2KHR vkCmdBeginRenderPass2KHR = nullptr;
PFN_vkCmdEndRenderPass2KHR vkCmdEndRenderPass2KHR = nullptr;
PFN_vkCmdNextSubpass2KHR vkCmdNextSubpass2KHR = nullptr;
PFN_vkCreateRenderPass2KHR vkCreateRenderPass2KHR = nullptr;
#endif /* defined(VK_KHR_create_renderpass2) */
#if defined(VK_KHR_deferred_host_operations)
PFN_vkCreateDeferredOperationKHR vkCreateDeferredOperationKHR = nullptr;
PFN_vkDeferredOperationJoinKHR vkDeferredOperationJoinKHR = nullptr;
PFN_vkDestroyDeferredOperationKHR vkDestroyDeferredOperationKHR = nullptr;
PFN_vkGetDeferredOperationMaxConcurrencyKHR vkGetDeferredOperationMaxConcurrencyKHR = nullptr;
PFN_vkGetDeferredOperationResultKHR vkGetDeferredOperationResultKHR = nullptr;
#endif /* defined(VK_KHR_deferred_host_operations) */
#if defined(VK_KHR_descriptor_update_template)
PFN_vkCreateDescriptorUpdateTemplateKHR vkCreateDescriptorUpdateTemplateKHR = nullptr;
PFN_vkDestroyDescriptorUpdateTemplateKHR vkDestroyDescriptorUpdateTemplateKHR = nullptr;
PFN_vkUpdateDescriptorSetWithTemplateKHR vkUpdateDescriptorSetWithTemplateKHR = nullptr;
#endif /* defined(VK_KHR_descriptor_update_template) */
#if defined(VK_KHR_device_group)
PFN_vkCmdDispatchBaseKHR vkCmdDispatchBaseKHR = nullptr;
PFN_vkCmdSetDeviceMaskKHR vkCmdSetDeviceMaskKHR = nullptr;
PFN_vkGetDeviceGroupPeerMemoryFeaturesKHR vkGetDeviceGroupPeerMemoryFeaturesKHR = nullptr;
#endif /* defined(VK_KHR_device_group) */
#if defined(VK_KHR_display_swapchain)
PFN_vkCreateSharedSwapchainsKHR vkCreateSharedSwapchainsKHR = nullptr;
#endif /* defined(VK_KHR_display_swapchain) */
#if defined(VK_KHR_draw_indirect_count)
PFN_vkCmdDrawIndexedIndirectCountKHR vkCmdDrawIndexedIndirectCountKHR = nullptr;
PFN_vkCmdDrawIndirectCountKHR vkCmdDrawIndirectCountKHR = nullptr;
#endif /* defined(VK_KHR_draw_indirect_count) */
#if defined(VK_KHR_dynamic_rendering)
PFN_vkCmdBeginRenderingKHR vkCmdBeginRenderingKHR = nullptr;
PFN_vkCmdEndRenderingKHR vkCmdEndRenderingKHR = nullptr;
#endif /* defined(VK_KHR_dynamic_rendering) */
#if defined(VK_KHR_dynamic_rendering_local_read)
PFN_vkCmdSetRenderingAttachmentLocationsKHR vkCmdSetRenderingAttachmentLocationsKHR = nullptr;
PFN_vkCmdSetRenderingInputAttachmentIndicesKHR vkCmdSetRenderingInputAttachmentIndicesKHR = nullptr;
#endif /* defined(VK_KHR_dynamic_rendering_local_read) */
#if defined(VK_KHR_external_fence_fd)
PFN_vkGetFenceFdKHR vkGetFenceFdKHR = nullptr;
PFN_vkImportFenceFdKHR vkImportFenceFdKHR = nullptr;
#endif /* defined(VK_KHR_external_fence_fd) */
#if defined(VK_KHR_external_fence_win32)
PFN_vkGetFenceWin32HandleKHR vkGetFenceWin32HandleKHR = nullptr;
PFN_vkImportFenceWin32HandleKHR vkImportFenceWin32HandleKHR = nullptr;
#endif /* defined(VK_KHR_external_fence_win32) */
#if defined(VK_KHR_external_memory_fd)
PFN_vkGetMemoryFdKHR vkGetMemoryFdKHR = nullptr;
PFN_vkGetMemoryFdPropertiesKHR vkGetMemoryFdPropertiesKHR = nullptr;
#endif /* defined(VK_KHR_external_memory_fd) */
#if defined(VK_KHR_external_memory_win32)
PFN_vkGetMemoryWin32HandleKHR vkGetMemoryWin32HandleKHR = nullptr;
PFN_vkGetMemoryWin32HandlePropertiesKHR vkGetMemoryWin32HandlePropertiesKHR = nullptr;
#endif /* defined(VK_KHR_external_memory_win32) */
#if defined(VK_KHR_external_semaphore_fd)
PFN_vkGetSemaphoreFdKHR vkGetSemaphoreFdKHR = nullptr;
PFN_vkImportSemaphoreFdKHR vkImportSemaphoreFdKHR = nullptr;
#endif /* defined(VK_KHR_external_semaphore_fd) */
#if defined(VK_KHR_external_semaphore_win32)
PFN_vkGetSemaphoreWin32HandleKHR vkGetSemaphoreWin32HandleKHR = nullptr;
PFN_vkImportSemaphoreWin32HandleKHR vkImportSemaphoreWin32HandleKHR = nullptr;
#endif /* defined(VK_KHR_external_semaphore_win32) */
#if defined(VK_KHR_fragment_shading_rate)
PFN_vkCmdSetFragmentShadingRateKHR vkCmdSetFragmentShadingRateKHR = nullptr;
#endif /* defined(VK_KHR_fragment_shading_rate) */
#if defined(VK_KHR_get_memory_requirements2)
PFN_vkGetBufferMemoryRequirements2KHR vkGetBufferMemoryRequirements2KHR = nullptr;
PFN_vkGetImageMemoryRequirements2KHR vkGetImageMemoryRequirements2KHR = nullptr;
PFN_vkGetImageSparseMemoryRequirements2KHR vkGetImageSparseMemoryRequirements2KHR = nullptr;
#endif /* defined(VK_KHR_get_memory_requirements2) */
#if defined(VK_KHR_line_rasterization)
PFN_vkCmdSetLineStippleKHR vkCmdSetLineStippleKHR = nullptr;
#endif /* defined(VK_KHR_line_rasterization) */
#if defined(VK_KHR_maintenance1)
PFN_vkTrimCommandPoolKHR vkTrimCommandPoolKHR = nullptr;
#endif /* defined(VK_KHR_maintenance1) */
#if defined(VK_KHR_maintenance10)
PFN_vkCmdEndRendering2KHR vkCmdEndRendering2KHR = nullptr;
#endif /* defined(VK_KHR_maintenance10) */
#if defined(VK_KHR_maintenance3)
PFN_vkGetDescriptorSetLayoutSupportKHR vkGetDescriptorSetLayoutSupportKHR = nullptr;
#endif /* defined(VK_KHR_maintenance3) */
#if defined(VK_KHR_maintenance4)
PFN_vkGetDeviceBufferMemoryRequirementsKHR vkGetDeviceBufferMemoryRequirementsKHR = nullptr;
PFN_vkGetDeviceImageMemoryRequirementsKHR vkGetDeviceImageMemoryRequirementsKHR = nullptr;
PFN_vkGetDeviceImageSparseMemoryRequirementsKHR vkGetDeviceImageSparseMemoryRequirementsKHR = nullptr;
#endif /* defined(VK_KHR_maintenance4) */
#if defined(VK_KHR_maintenance5)
PFN_vkCmdBindIndexBuffer2KHR vkCmdBindIndexBuffer2KHR = nullptr;
PFN_vkGetDeviceImageSubresourceLayoutKHR vkGetDeviceImageSubresourceLayoutKHR = nullptr;
PFN_vkGetImageSubresourceLayout2KHR vkGetImageSubresourceLayout2KHR = nullptr;
PFN_vkGetRenderingAreaGranularityKHR vkGetRenderingAreaGranularityKHR = nullptr;
#endif /* defined(VK_KHR_maintenance5) */
#if defined(VK_KHR_maintenance6)
PFN_vkCmdBindDescriptorSets2KHR vkCmdBindDescriptorSets2KHR = nullptr;
PFN_vkCmdPushConstants2KHR vkCmdPushConstants2KHR = nullptr;
#endif /* defined(VK_KHR_maintenance6) */
#if defined(VK_KHR_maintenance6) && defined(VK_KHR_push_descriptor)
PFN_vkCmdPushDescriptorSet2KHR vkCmdPushDescriptorSet2KHR = nullptr;
PFN_vkCmdPushDescriptorSetWithTemplate2KHR vkCmdPushDescriptorSetWithTemplate2KHR = nullptr;
#endif /* defined(VK_KHR_maintenance6) && defined(VK_KHR_push_descriptor) */
#if defined(VK_KHR_maintenance6) && defined(VK_EXT_descriptor_buffer)
PFN_vkCmdBindDescriptorBufferEmbeddedSamplers2EXT vkCmdBindDescriptorBufferEmbeddedSamplers2EXT = nullptr;
PFN_vkCmdSetDescriptorBufferOffsets2EXT vkCmdSetDescriptorBufferOffsets2EXT = nullptr;
#endif /* defined(VK_KHR_maintenance6) && defined(VK_EXT_descriptor_buffer) */
#if defined(VK_KHR_map_memory2)
PFN_vkMapMemory2KHR vkMapMemory2KHR = nullptr;
PFN_vkUnmapMemory2KHR vkUnmapMemory2KHR = nullptr;
#endif /* defined(VK_KHR_map_memory2) */
#if defined(VK_KHR_performance_query)
PFN_vkAcquireProfilingLockKHR vkAcquireProfilingLockKHR = nullptr;
PFN_vkReleaseProfilingLockKHR vkReleaseProfilingLockKHR = nullptr;
#endif /* defined(VK_KHR_performance_query) */
#if defined(VK_KHR_pipeline_binary)
PFN_vkCreatePipelineBinariesKHR vkCreatePipelineBinariesKHR = nullptr;
PFN_vkDestroyPipelineBinaryKHR vkDestroyPipelineBinaryKHR = nullptr;
PFN_vkGetPipelineBinaryDataKHR vkGetPipelineBinaryDataKHR = nullptr;
PFN_vkGetPipelineKeyKHR vkGetPipelineKeyKHR = nullptr;
PFN_vkReleaseCapturedPipelineDataKHR vkReleaseCapturedPipelineDataKHR = nullptr;
#endif /* defined(VK_KHR_pipeline_binary) */
#if defined(VK_KHR_pipeline_executable_properties)
PFN_vkGetPipelineExecutableInternalRepresentationsKHR vkGetPipelineExecutableInternalRepresentationsKHR = nullptr;
PFN_vkGetPipelineExecutablePropertiesKHR vkGetPipelineExecutablePropertiesKHR = nullptr;
PFN_vkGetPipelineExecutableStatisticsKHR vkGetPipelineExecutableStatisticsKHR = nullptr;
#endif /* defined(VK_KHR_pipeline_executable_properties) */
#if defined(VK_KHR_present_wait)
PFN_vkWaitForPresentKHR vkWaitForPresentKHR = nullptr;
#endif /* defined(VK_KHR_present_wait) */
#if defined(VK_KHR_present_wait2)
PFN_vkWaitForPresent2KHR vkWaitForPresent2KHR = nullptr;
#endif /* defined(VK_KHR_present_wait2) */
#if defined(VK_KHR_push_descriptor)
PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR = nullptr;
#endif /* defined(VK_KHR_push_descriptor) */
#if defined(VK_KHR_ray_tracing_maintenance1) && defined(VK_KHR_ray_tracing_pipeline)
PFN_vkCmdTraceRaysIndirect2KHR vkCmdTraceRaysIndirect2KHR = nullptr;
#endif /* defined(VK_KHR_ray_tracing_maintenance1) && defined(VK_KHR_ray_tracing_pipeline) */
#if defined(VK_KHR_ray_tracing_pipeline)
PFN_vkCmdSetRayTracingPipelineStackSizeKHR vkCmdSetRayTracingPipelineStackSizeKHR = nullptr;
PFN_vkCmdTraceRaysIndirectKHR vkCmdTraceRaysIndirectKHR = nullptr;
PFN_vkCmdTraceRaysKHR vkCmdTraceRaysKHR = nullptr;
PFN_vkCreateRayTracingPipelinesKHR vkCreateRayTracingPipelinesKHR = nullptr;
PFN_vkGetRayTracingCaptureReplayShaderGroupHandlesKHR vkGetRayTracingCaptureReplayShaderGroupHandlesKHR = nullptr;
PFN_vkGetRayTracingShaderGroupHandlesKHR vkGetRayTracingShaderGroupHandlesKHR = nullptr;
PFN_vkGetRayTracingShaderGroupStackSizeKHR vkGetRayTracingShaderGroupStackSizeKHR = nullptr;
#endif /* defined(VK_KHR_ray_tracing_pipeline) */
#if defined(VK_KHR_sampler_ycbcr_conversion)
PFN_vkCreateSamplerYcbcrConversionKHR vkCreateSamplerYcbcrConversionKHR = nullptr;
PFN_vkDestroySamplerYcbcrConversionKHR vkDestroySamplerYcbcrConversionKHR = nullptr;
#endif /* defined(VK_KHR_sampler_ycbcr_conversion) */
#if defined(VK_KHR_shared_presentable_image)
PFN_vkGetSwapchainStatusKHR vkGetSwapchainStatusKHR = nullptr;
#endif /* defined(VK_KHR_shared_presentable_image) */
#if defined(VK_KHR_swapchain)
PFN_vkAcquireNextImageKHR vkAcquireNextImageKHR = nullptr;
PFN_vkCreateSwapchainKHR vkCreateSwapchainKHR = nullptr;
PFN_vkDestroySwapchainKHR vkDestroySwapchainKHR = nullptr;
PFN_vkGetSwapchainImagesKHR vkGetSwapchainImagesKHR = nullptr;
PFN_vkQueuePresentKHR vkQueuePresentKHR = nullptr;
#endif /* defined(VK_KHR_swapchain) */
#if defined(VK_KHR_swapchain_maintenance1)
PFN_vkReleaseSwapchainImagesKHR vkReleaseSwapchainImagesKHR = nullptr;
#endif /* defined(VK_KHR_swapchain_maintenance1) */
#if defined(VK_KHR_synchronization2)
PFN_vkCmdPipelineBarrier2KHR vkCmdPipelineBarrier2KHR = nullptr;
PFN_vkCmdResetEvent2KHR vkCmdResetEvent2KHR = nullptr;
PFN_vkCmdSetEvent2KHR vkCmdSetEvent2KHR = nullptr;
PFN_vkCmdWaitEvents2KHR vkCmdWaitEvents2KHR = nullptr;
PFN_vkCmdWriteTimestamp2KHR vkCmdWriteTimestamp2KHR = nullptr;
PFN_vkQueueSubmit2KHR vkQueueSubmit2KHR = nullptr;
#endif /* defined(VK_KHR_synchronization2) */
#if defined(VK_KHR_timeline_semaphore)
PFN_vkGetSemaphoreCounterValueKHR vkGetSemaphoreCounterValueKHR = nullptr;
PFN_vkSignalSemaphoreKHR vkSignalSemaphoreKHR = nullptr;
PFN_vkWaitSemaphoresKHR vkWaitSemaphoresKHR = nullptr;
#endif /* defined(VK_KHR_timeline_semaphore) */
#if defined(VK_KHR_video_decode_queue)
PFN_vkCmdDecodeVideoKHR vkCmdDecodeVideoKHR = nullptr;
#endif /* defined(VK_KHR_video_decode_queue) */
#if defined(VK_KHR_video_encode_queue)
PFN_vkCmdEncodeVideoKHR vkCmdEncodeVideoKHR = nullptr;
PFN_vkGetEncodedVideoSessionParametersKHR vkGetEncodedVideoSessionParametersKHR = nullptr;
#endif /* defined(VK_KHR_video_encode_queue) */
#if defined(VK_KHR_video_queue)
PFN_vkBindVideoSessionMemoryKHR vkBindVideoSessionMemoryKHR = nullptr;
PFN_vkCmdBeginVideoCodingKHR vkCmdBeginVideoCodingKHR = nullptr;
PFN_vkCmdControlVideoCodingKHR vkCmdControlVideoCodingKHR = nullptr;
PFN_vkCmdEndVideoCodingKHR vkCmdEndVideoCodingKHR = nullptr;
PFN_vkCreateVideoSessionKHR vkCreateVideoSessionKHR = nullptr;
PFN_vkCreateVideoSessionParametersKHR vkCreateVideoSessionParametersKHR = nullptr;
PFN_vkDestroyVideoSessionKHR vkDestroyVideoSessionKHR = nullptr;
PFN_vkDestroyVideoSessionParametersKHR vkDestroyVideoSessionParametersKHR = nullptr;
PFN_vkGetVideoSessionMemoryRequirementsKHR vkGetVideoSessionMemoryRequirementsKHR = nullptr;
PFN_vkUpdateVideoSessionParametersKHR vkUpdateVideoSessionParametersKHR = nullptr;
#endif /* defined(VK_KHR_video_queue) */
#if defined(VK_NVX_binary_import)
PFN_vkCmdCuLaunchKernelNVX vkCmdCuLaunchKernelNVX = nullptr;
PFN_vkCreateCuFunctionNVX vkCreateCuFunctionNVX = nullptr;
PFN_vkCreateCuModuleNVX vkCreateCuModuleNVX = nullptr;
PFN_vkDestroyCuFunctionNVX vkDestroyCuFunctionNVX = nullptr;
PFN_vkDestroyCuModuleNVX vkDestroyCuModuleNVX = nullptr;
#endif /* defined(VK_NVX_binary_import) */
#if defined(VK_NVX_image_view_handle)
PFN_vkGetImageViewHandleNVX vkGetImageViewHandleNVX = nullptr;
#endif /* defined(VK_NVX_image_view_handle) */
#if defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 3
PFN_vkGetImageViewHandle64NVX vkGetImageViewHandle64NVX = nullptr;
#endif /* defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 3 */
#if defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 2
PFN_vkGetImageViewAddressNVX vkGetImageViewAddressNVX = nullptr;
#endif /* defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 2 */
#if defined(VK_NV_clip_space_w_scaling)
PFN_vkCmdSetViewportWScalingNV vkCmdSetViewportWScalingNV = nullptr;
#endif /* defined(VK_NV_clip_space_w_scaling) */
#if defined(VK_NV_cluster_acceleration_structure)
PFN_vkCmdBuildClusterAccelerationStructureIndirectNV vkCmdBuildClusterAccelerationStructureIndirectNV = nullptr;
PFN_vkGetClusterAccelerationStructureBuildSizesNV vkGetClusterAccelerationStructureBuildSizesNV = nullptr;
#endif /* defined(VK_NV_cluster_acceleration_structure) */
#if defined(VK_NV_cooperative_vector)
PFN_vkCmdConvertCooperativeVectorMatrixNV vkCmdConvertCooperativeVectorMatrixNV = nullptr;
PFN_vkConvertCooperativeVectorMatrixNV vkConvertCooperativeVectorMatrixNV = nullptr;
#endif /* defined(VK_NV_cooperative_vector) */
#if defined(VK_NV_copy_memory_indirect)
PFN_vkCmdCopyMemoryIndirectNV vkCmdCopyMemoryIndirectNV = nullptr;
PFN_vkCmdCopyMemoryToImageIndirectNV vkCmdCopyMemoryToImageIndirectNV = nullptr;
#endif /* defined(VK_NV_copy_memory_indirect) */
#if defined(VK_NV_cuda_kernel_launch)
PFN_vkCmdCudaLaunchKernelNV vkCmdCudaLaunchKernelNV = nullptr;
PFN_vkCreateCudaFunctionNV vkCreateCudaFunctionNV = nullptr;
PFN_vkCreateCudaModuleNV vkCreateCudaModuleNV = nullptr;
PFN_vkDestroyCudaFunctionNV vkDestroyCudaFunctionNV = nullptr;
PFN_vkDestroyCudaModuleNV vkDestroyCudaModuleNV = nullptr;
PFN_vkGetCudaModuleCacheNV vkGetCudaModuleCacheNV = nullptr;
#endif /* defined(VK_NV_cuda_kernel_launch) */
#if defined(VK_NV_device_diagnostic_checkpoints)
PFN_vkCmdSetCheckpointNV vkCmdSetCheckpointNV = nullptr;
PFN_vkGetQueueCheckpointDataNV vkGetQueueCheckpointDataNV = nullptr;
#endif /* defined(VK_NV_device_diagnostic_checkpoints) */
#if defined(VK_NV_device_diagnostic_checkpoints) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2))
PFN_vkGetQueueCheckpointData2NV vkGetQueueCheckpointData2NV = nullptr;
#endif /* defined(VK_NV_device_diagnostic_checkpoints) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)) */
#if defined(VK_NV_device_generated_commands)
PFN_vkCmdBindPipelineShaderGroupNV vkCmdBindPipelineShaderGroupNV = nullptr;
PFN_vkCmdExecuteGeneratedCommandsNV vkCmdExecuteGeneratedCommandsNV = nullptr;
PFN_vkCmdPreprocessGeneratedCommandsNV vkCmdPreprocessGeneratedCommandsNV = nullptr;
PFN_vkCreateIndirectCommandsLayoutNV vkCreateIndirectCommandsLayoutNV = nullptr;
PFN_vkDestroyIndirectCommandsLayoutNV vkDestroyIndirectCommandsLayoutNV = nullptr;
PFN_vkGetGeneratedCommandsMemoryRequirementsNV vkGetGeneratedCommandsMemoryRequirementsNV = nullptr;
#endif /* defined(VK_NV_device_generated_commands) */
#if defined(VK_NV_device_generated_commands_compute)
PFN_vkCmdUpdatePipelineIndirectBufferNV vkCmdUpdatePipelineIndirectBufferNV = nullptr;
PFN_vkGetPipelineIndirectDeviceAddressNV vkGetPipelineIndirectDeviceAddressNV = nullptr;
PFN_vkGetPipelineIndirectMemoryRequirementsNV vkGetPipelineIndirectMemoryRequirementsNV = nullptr;
#endif /* defined(VK_NV_device_generated_commands_compute) */
#if defined(VK_NV_external_compute_queue)
PFN_vkCreateExternalComputeQueueNV vkCreateExternalComputeQueueNV = nullptr;
PFN_vkDestroyExternalComputeQueueNV vkDestroyExternalComputeQueueNV = nullptr;
PFN_vkGetExternalComputeQueueDataNV vkGetExternalComputeQueueDataNV = nullptr;
#endif /* defined(VK_NV_external_compute_queue) */
#if defined(VK_NV_external_memory_rdma)
PFN_vkGetMemoryRemoteAddressNV vkGetMemoryRemoteAddressNV = nullptr;
#endif /* defined(VK_NV_external_memory_rdma) */
#if defined(VK_NV_external_memory_win32)
PFN_vkGetMemoryWin32HandleNV vkGetMemoryWin32HandleNV = nullptr;
#endif /* defined(VK_NV_external_memory_win32) */
#if defined(VK_NV_fragment_shading_rate_enums)
PFN_vkCmdSetFragmentShadingRateEnumNV vkCmdSetFragmentShadingRateEnumNV = nullptr;
#endif /* defined(VK_NV_fragment_shading_rate_enums) */
#if defined(VK_NV_low_latency2)
PFN_vkGetLatencyTimingsNV vkGetLatencyTimingsNV = nullptr;
PFN_vkLatencySleepNV vkLatencySleepNV = nullptr;
PFN_vkQueueNotifyOutOfBandNV vkQueueNotifyOutOfBandNV = nullptr;
PFN_vkSetLatencyMarkerNV vkSetLatencyMarkerNV = nullptr;
PFN_vkSetLatencySleepModeNV vkSetLatencySleepModeNV = nullptr;
#endif /* defined(VK_NV_low_latency2) */
#if defined(VK_NV_memory_decompression)
PFN_vkCmdDecompressMemoryIndirectCountNV vkCmdDecompressMemoryIndirectCountNV = nullptr;
PFN_vkCmdDecompressMemoryNV vkCmdDecompressMemoryNV = nullptr;
#endif /* defined(VK_NV_memory_decompression) */
#if defined(VK_NV_mesh_shader)
PFN_vkCmdDrawMeshTasksIndirectNV vkCmdDrawMeshTasksIndirectNV = nullptr;
PFN_vkCmdDrawMeshTasksNV vkCmdDrawMeshTasksNV = nullptr;
#endif /* defined(VK_NV_mesh_shader) */
#if defined(VK_NV_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count))
PFN_vkCmdDrawMeshTasksIndirectCountNV vkCmdDrawMeshTasksIndirectCountNV = nullptr;
#endif /* defined(VK_NV_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count)) */
#if defined(VK_NV_optical_flow)
PFN_vkBindOpticalFlowSessionImageNV vkBindOpticalFlowSessionImageNV = nullptr;
PFN_vkCmdOpticalFlowExecuteNV vkCmdOpticalFlowExecuteNV = nullptr;
PFN_vkCreateOpticalFlowSessionNV vkCreateOpticalFlowSessionNV = nullptr;
PFN_vkDestroyOpticalFlowSessionNV vkDestroyOpticalFlowSessionNV = nullptr;
#endif /* defined(VK_NV_optical_flow) */
#if defined(VK_NV_partitioned_acceleration_structure)
PFN_vkCmdBuildPartitionedAccelerationStructuresNV vkCmdBuildPartitionedAccelerationStructuresNV = nullptr;
PFN_vkGetPartitionedAccelerationStructuresBuildSizesNV vkGetPartitionedAccelerationStructuresBuildSizesNV = nullptr;
#endif /* defined(VK_NV_partitioned_acceleration_structure) */
#if defined(VK_NV_ray_tracing)
PFN_vkBindAccelerationStructureMemoryNV vkBindAccelerationStructureMemoryNV = nullptr;
PFN_vkCmdBuildAccelerationStructureNV vkCmdBuildAccelerationStructureNV = nullptr;
PFN_vkCmdCopyAccelerationStructureNV vkCmdCopyAccelerationStructureNV = nullptr;
PFN_vkCmdTraceRaysNV vkCmdTraceRaysNV = nullptr;
PFN_vkCmdWriteAccelerationStructuresPropertiesNV vkCmdWriteAccelerationStructuresPropertiesNV = nullptr;
PFN_vkCompileDeferredNV vkCompileDeferredNV = nullptr;
PFN_vkCreateAccelerationStructureNV vkCreateAccelerationStructureNV = nullptr;
PFN_vkCreateRayTracingPipelinesNV vkCreateRayTracingPipelinesNV = nullptr;
PFN_vkDestroyAccelerationStructureNV vkDestroyAccelerationStructureNV = nullptr;
PFN_vkGetAccelerationStructureHandleNV vkGetAccelerationStructureHandleNV = nullptr;
PFN_vkGetAccelerationStructureMemoryRequirementsNV vkGetAccelerationStructureMemoryRequirementsNV = nullptr;
PFN_vkGetRayTracingShaderGroupHandlesNV vkGetRayTracingShaderGroupHandlesNV = nullptr;
#endif /* defined(VK_NV_ray_tracing) */
#if defined(VK_NV_scissor_exclusive) && VK_NV_SCISSOR_EXCLUSIVE_SPEC_VERSION >= 2
PFN_vkCmdSetExclusiveScissorEnableNV vkCmdSetExclusiveScissorEnableNV = nullptr;
#endif /* defined(VK_NV_scissor_exclusive) && VK_NV_SCISSOR_EXCLUSIVE_SPEC_VERSION >= 2 */
#if defined(VK_NV_scissor_exclusive)
PFN_vkCmdSetExclusiveScissorNV vkCmdSetExclusiveScissorNV = nullptr;
#endif /* defined(VK_NV_scissor_exclusive) */
#if defined(VK_NV_shading_rate_image)
PFN_vkCmdBindShadingRateImageNV vkCmdBindShadingRateImageNV = nullptr;
PFN_vkCmdSetCoarseSampleOrderNV vkCmdSetCoarseSampleOrderNV = nullptr;
PFN_vkCmdSetViewportShadingRatePaletteNV vkCmdSetViewportShadingRatePaletteNV = nullptr;
#endif /* defined(VK_NV_shading_rate_image) */
#if defined(VK_OHOS_external_memory)
PFN_vkGetMemoryNativeBufferOHOS vkGetMemoryNativeBufferOHOS = nullptr;
PFN_vkGetNativeBufferPropertiesOHOS vkGetNativeBufferPropertiesOHOS = nullptr;
#endif /* defined(VK_OHOS_external_memory) */
#if defined(VK_OHOS_native_buffer)
PFN_vkAcquireImageOHOS vkAcquireImageOHOS = nullptr;
PFN_vkGetSwapchainGrallocUsageOHOS vkGetSwapchainGrallocUsageOHOS = nullptr;
PFN_vkQueueSignalReleaseImageOHOS vkQueueSignalReleaseImageOHOS = nullptr;
#endif /* defined(VK_OHOS_native_buffer) */
#if defined(VK_QCOM_tile_memory_heap)
PFN_vkCmdBindTileMemoryQCOM vkCmdBindTileMemoryQCOM = nullptr;
#endif /* defined(VK_QCOM_tile_memory_heap) */
#if defined(VK_QCOM_tile_properties)
PFN_vkGetDynamicRenderingTilePropertiesQCOM vkGetDynamicRenderingTilePropertiesQCOM = nullptr;
PFN_vkGetFramebufferTilePropertiesQCOM vkGetFramebufferTilePropertiesQCOM = nullptr;
#endif /* defined(VK_QCOM_tile_properties) */
#if defined(VK_QCOM_tile_shading)
PFN_vkCmdBeginPerTileExecutionQCOM vkCmdBeginPerTileExecutionQCOM = nullptr;
PFN_vkCmdDispatchTileQCOM vkCmdDispatchTileQCOM = nullptr;
PFN_vkCmdEndPerTileExecutionQCOM vkCmdEndPerTileExecutionQCOM = nullptr;
#endif /* defined(VK_QCOM_tile_shading) */
#if defined(VK_QNX_external_memory_screen_buffer)
PFN_vkGetScreenBufferPropertiesQNX vkGetScreenBufferPropertiesQNX = nullptr;
#endif /* defined(VK_QNX_external_memory_screen_buffer) */
#if defined(VK_VALVE_descriptor_set_host_mapping)
PFN_vkGetDescriptorSetHostMappingVALVE vkGetDescriptorSetHostMappingVALVE = nullptr;
PFN_vkGetDescriptorSetLayoutHostMappingInfoVALVE vkGetDescriptorSetLayoutHostMappingInfoVALVE = nullptr;
#endif /* defined(VK_VALVE_descriptor_set_host_mapping) */
#if (defined(VK_EXT_depth_clamp_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clamp_control))
PFN_vkCmdSetDepthClampRangeEXT vkCmdSetDepthClampRangeEXT = nullptr;
#endif /* (defined(VK_EXT_depth_clamp_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clamp_control)) */
#if (defined(VK_EXT_extended_dynamic_state)) || (defined(VK_EXT_shader_object))
PFN_vkCmdBindVertexBuffers2EXT vkCmdBindVertexBuffers2EXT = nullptr;
PFN_vkCmdSetCullModeEXT vkCmdSetCullModeEXT = nullptr;
PFN_vkCmdSetDepthBoundsTestEnableEXT vkCmdSetDepthBoundsTestEnableEXT = nullptr;
PFN_vkCmdSetDepthCompareOpEXT vkCmdSetDepthCompareOpEXT = nullptr;
PFN_vkCmdSetDepthTestEnableEXT vkCmdSetDepthTestEnableEXT = nullptr;
PFN_vkCmdSetDepthWriteEnableEXT vkCmdSetDepthWriteEnableEXT = nullptr;
PFN_vkCmdSetFrontFaceEXT vkCmdSetFrontFaceEXT = nullptr;
PFN_vkCmdSetPrimitiveTopologyEXT vkCmdSetPrimitiveTopologyEXT = nullptr;
PFN_vkCmdSetScissorWithCountEXT vkCmdSetScissorWithCountEXT = nullptr;
PFN_vkCmdSetStencilOpEXT vkCmdSetStencilOpEXT = nullptr;
PFN_vkCmdSetStencilTestEnableEXT vkCmdSetStencilTestEnableEXT = nullptr;
PFN_vkCmdSetViewportWithCountEXT vkCmdSetViewportWithCountEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state2)) || (defined(VK_EXT_shader_object))
PFN_vkCmdSetDepthBiasEnableEXT vkCmdSetDepthBiasEnableEXT = nullptr;
PFN_vkCmdSetLogicOpEXT vkCmdSetLogicOpEXT = nullptr;
PFN_vkCmdSetPatchControlPointsEXT vkCmdSetPatchControlPointsEXT = nullptr;
PFN_vkCmdSetPrimitiveRestartEnableEXT vkCmdSetPrimitiveRestartEnableEXT = nullptr;
PFN_vkCmdSetRasterizerDiscardEnableEXT vkCmdSetRasterizerDiscardEnableEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state2)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3)) || (defined(VK_EXT_shader_object))
PFN_vkCmdSetAlphaToCoverageEnableEXT vkCmdSetAlphaToCoverageEnableEXT = nullptr;
PFN_vkCmdSetAlphaToOneEnableEXT vkCmdSetAlphaToOneEnableEXT = nullptr;
PFN_vkCmdSetColorBlendEnableEXT vkCmdSetColorBlendEnableEXT = nullptr;
PFN_vkCmdSetColorBlendEquationEXT vkCmdSetColorBlendEquationEXT = nullptr;
PFN_vkCmdSetColorWriteMaskEXT vkCmdSetColorWriteMaskEXT = nullptr;
PFN_vkCmdSetDepthClampEnableEXT vkCmdSetDepthClampEnableEXT = nullptr;
PFN_vkCmdSetLogicOpEnableEXT vkCmdSetLogicOpEnableEXT = nullptr;
PFN_vkCmdSetPolygonModeEXT vkCmdSetPolygonModeEXT = nullptr;
PFN_vkCmdSetRasterizationSamplesEXT vkCmdSetRasterizationSamplesEXT = nullptr;
PFN_vkCmdSetSampleMaskEXT vkCmdSetSampleMaskEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3) && (defined(VK_KHR_maintenance2) || defined(VK_VERSION_1_1))) || (defined(VK_EXT_shader_object))
PFN_vkCmdSetTessellationDomainOriginEXT vkCmdSetTessellationDomainOriginEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && (defined(VK_KHR_maintenance2) || defined(VK_VERSION_1_1))) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_transform_feedback)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_transform_feedback))
PFN_vkCmdSetRasterizationStreamEXT vkCmdSetRasterizationStreamEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_transform_feedback)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_transform_feedback)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_conservative_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_conservative_rasterization))
PFN_vkCmdSetConservativeRasterizationModeEXT vkCmdSetConservativeRasterizationModeEXT = nullptr;
PFN_vkCmdSetExtraPrimitiveOverestimationSizeEXT vkCmdSetExtraPrimitiveOverestimationSizeEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_conservative_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_conservative_rasterization)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_enable)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_enable))
PFN_vkCmdSetDepthClipEnableEXT vkCmdSetDepthClipEnableEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_enable)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_enable)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_sample_locations)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_sample_locations))
PFN_vkCmdSetSampleLocationsEnableEXT vkCmdSetSampleLocationsEnableEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_sample_locations)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_sample_locations)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_blend_operation_advanced)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_blend_operation_advanced))
PFN_vkCmdSetColorBlendAdvancedEXT vkCmdSetColorBlendAdvancedEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_blend_operation_advanced)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_blend_operation_advanced)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_provoking_vertex)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_provoking_vertex))
PFN_vkCmdSetProvokingVertexModeEXT vkCmdSetProvokingVertexModeEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_provoking_vertex)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_provoking_vertex)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_line_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_line_rasterization))
PFN_vkCmdSetLineRasterizationModeEXT vkCmdSetLineRasterizationModeEXT = nullptr;
PFN_vkCmdSetLineStippleEnableEXT vkCmdSetLineStippleEnableEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_line_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_line_rasterization)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_control))
PFN_vkCmdSetDepthClipNegativeOneToOneEXT vkCmdSetDepthClipNegativeOneToOneEXT = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_control)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_clip_space_w_scaling)) || (defined(VK_EXT_shader_object) && defined(VK_NV_clip_space_w_scaling))
PFN_vkCmdSetViewportWScalingEnableNV vkCmdSetViewportWScalingEnableNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_clip_space_w_scaling)) || (defined(VK_EXT_shader_object) && defined(VK_NV_clip_space_w_scaling)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_viewport_swizzle)) || (defined(VK_EXT_shader_object) && defined(VK_NV_viewport_swizzle))
PFN_vkCmdSetViewportSwizzleNV vkCmdSetViewportSwizzleNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_viewport_swizzle)) || (defined(VK_EXT_shader_object) && defined(VK_NV_viewport_swizzle)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_fragment_coverage_to_color)) || (defined(VK_EXT_shader_object) && defined(VK_NV_fragment_coverage_to_color))
PFN_vkCmdSetCoverageToColorEnableNV vkCmdSetCoverageToColorEnableNV = nullptr;
PFN_vkCmdSetCoverageToColorLocationNV vkCmdSetCoverageToColorLocationNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_fragment_coverage_to_color)) || (defined(VK_EXT_shader_object) && defined(VK_NV_fragment_coverage_to_color)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_framebuffer_mixed_samples)) || (defined(VK_EXT_shader_object) && defined(VK_NV_framebuffer_mixed_samples))
PFN_vkCmdSetCoverageModulationModeNV vkCmdSetCoverageModulationModeNV = nullptr;
PFN_vkCmdSetCoverageModulationTableEnableNV vkCmdSetCoverageModulationTableEnableNV = nullptr;
PFN_vkCmdSetCoverageModulationTableNV vkCmdSetCoverageModulationTableNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_framebuffer_mixed_samples)) || (defined(VK_EXT_shader_object) && defined(VK_NV_framebuffer_mixed_samples)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_shading_rate_image)) || (defined(VK_EXT_shader_object) && defined(VK_NV_shading_rate_image))
PFN_vkCmdSetShadingRateImageEnableNV vkCmdSetShadingRateImageEnableNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_shading_rate_image)) || (defined(VK_EXT_shader_object) && defined(VK_NV_shading_rate_image)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_representative_fragment_test)) || (defined(VK_EXT_shader_object) && defined(VK_NV_representative_fragment_test))
PFN_vkCmdSetRepresentativeFragmentTestEnableNV vkCmdSetRepresentativeFragmentTestEnableNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_representative_fragment_test)) || (defined(VK_EXT_shader_object) && defined(VK_NV_representative_fragment_test)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_coverage_reduction_mode)) || (defined(VK_EXT_shader_object) && defined(VK_NV_coverage_reduction_mode))
PFN_vkCmdSetCoverageReductionModeNV vkCmdSetCoverageReductionModeNV = nullptr;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_coverage_reduction_mode)) || (defined(VK_EXT_shader_object) && defined(VK_NV_coverage_reduction_mode)) */
#if (defined(VK_EXT_host_image_copy)) || (defined(VK_EXT_image_compression_control))
PFN_vkGetImageSubresourceLayout2EXT vkGetImageSubresourceLayout2EXT = nullptr;
#endif /* (defined(VK_EXT_host_image_copy)) || (defined(VK_EXT_image_compression_control)) */
#if (defined(VK_EXT_shader_object)) || (defined(VK_EXT_vertex_input_dynamic_state))
PFN_vkCmdSetVertexInputEXT vkCmdSetVertexInputEXT = nullptr;
#endif /* (defined(VK_EXT_shader_object)) || (defined(VK_EXT_vertex_input_dynamic_state)) */
#if (defined(VK_KHR_descriptor_update_template) && defined(VK_KHR_push_descriptor)) || (defined(VK_KHR_push_descriptor) && (defined(VK_VERSION_1_1) || defined(VK_KHR_descriptor_update_template)))
PFN_vkCmdPushDescriptorSetWithTemplateKHR vkCmdPushDescriptorSetWithTemplateKHR = nullptr;
#endif /* (defined(VK_KHR_descriptor_update_template) && defined(VK_KHR_push_descriptor)) || (defined(VK_KHR_push_descriptor) && (defined(VK_VERSION_1_1) || defined(VK_KHR_descriptor_update_template))) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
PFN_vkGetDeviceGroupPresentCapabilitiesKHR vkGetDeviceGroupPresentCapabilitiesKHR = nullptr;
PFN_vkGetDeviceGroupSurfacePresentModesKHR vkGetDeviceGroupSurfacePresentModesKHR = nullptr;
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_swapchain)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
PFN_vkAcquireNextImage2KHR vkAcquireNextImage2KHR = nullptr;
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_swapchain)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */

#define VK_CHECK(code)                                                      \
    do {                                                                    \
        VkResult res__ = (code);                                            \
        if (res__ != VK_SUCCESS) {                                          \
            ERR("Vulkan: code [%s] failed with code: 0x%X", #code, res__);  \
        }                                                                   \
    } while (0)

#define VK_CHECK_RET(code, ret)                                             \
    do {                                                                    \
        VkResult res__ = (code);                                            \
        if (res__ != VK_SUCCESS) {                                          \
            ERR("Vulkan: code [%s] failed with code: 0x%X", #code, res__);  \
            return (ret);                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK_RET_FALSE(code) VK_CHECK_RET(code, false)

static bool vk_load_global_functions()
{
    vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
    if (!vkGetInstanceProcAddr) {
        ERR("Failed to load vkGetInstanceProcAddr. Is vulkan loaded?");
        return false;
    }

#define LOAD_PROC(name)                                     \
    name = (PFN_##name)vkGetInstanceProcAddr(NULL, #name);  \
    if (!name) { ERR("Failed to load func: %s", #name); return false; }

    LOAD_PROC(vkCreateInstance);
    LOAD_PROC(vkEnumerateInstanceExtensionProperties);
    LOAD_PROC(vkEnumerateInstanceLayerProperties);
#if defined(VK_VERSION_1_1)
    LOAD_PROC(vkEnumerateInstanceVersion);
#endif

#undef LOAD_PROC

    return true;
}

static bool vk_load_instance_functions(VkInstance instance)
{
#define LOAD_PROC(name)                                         \
    name = (PFN_##name)vkGetInstanceProcAddr(instance, #name);  \
    if (!name) { ERR("Failed to load func: %s", #name); return false; }
#define LOAD_EXT_PROC(name) \
    name = (PFN_##name)vkGetInstanceProcAddr(instance, #name);

    LOAD_PROC(vkCreateDevice);
    LOAD_PROC(vkDestroyInstance);
    LOAD_PROC(vkEnumerateDeviceExtensionProperties);
    LOAD_PROC(vkEnumerateDeviceLayerProperties);
    LOAD_PROC(vkEnumeratePhysicalDevices);
    LOAD_PROC(vkGetDeviceProcAddr);
    LOAD_PROC(vkGetPhysicalDeviceFeatures);
    LOAD_PROC(vkGetPhysicalDeviceFormatProperties);
    LOAD_PROC(vkGetPhysicalDeviceImageFormatProperties);
    LOAD_PROC(vkGetPhysicalDeviceMemoryProperties);
    LOAD_PROC(vkGetPhysicalDeviceProperties);
    LOAD_PROC(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_PROC(vkGetPhysicalDeviceSparseImageFormatProperties);
#if defined(VK_VERSION_1_1)
    LOAD_PROC(vkEnumeratePhysicalDeviceGroups);
    LOAD_PROC(vkGetPhysicalDeviceExternalBufferProperties);
    LOAD_PROC(vkGetPhysicalDeviceExternalFenceProperties);
    LOAD_PROC(vkGetPhysicalDeviceExternalSemaphoreProperties);
    LOAD_PROC(vkGetPhysicalDeviceFeatures2);
    LOAD_PROC(vkGetPhysicalDeviceFormatProperties2);
    LOAD_PROC(vkGetPhysicalDeviceImageFormatProperties2);
    LOAD_PROC(vkGetPhysicalDeviceMemoryProperties2);
    LOAD_PROC(vkGetPhysicalDeviceProperties2);
    LOAD_PROC(vkGetPhysicalDeviceQueueFamilyProperties2);
    LOAD_PROC(vkGetPhysicalDeviceSparseImageFormatProperties2);
#endif /* defined(VK_VERSION_1_1) */
#if defined(VK_VERSION_1_3)
    LOAD_PROC(vkGetPhysicalDeviceToolProperties);
#endif /* defined(VK_VERSION_1_3) */
#if defined(VK_ARM_data_graph)
    LOAD_EXT_PROC(vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM);
    LOAD_EXT_PROC(vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM);
#endif /* defined(VK_ARM_data_graph) */
#if defined(VK_ARM_performance_counters_by_region)
    LOAD_EXT_PROC(vkEnumeratePhysicalDeviceQueueFamilyPerformanceCountersByRegionARM);
#endif /* defined(VK_ARM_performance_counters_by_region) */
#if defined(VK_ARM_tensors)
    LOAD_EXT_PROC(vkGetPhysicalDeviceExternalTensorPropertiesARM);
#endif /* defined(VK_ARM_tensors) */
#if defined(VK_EXT_acquire_drm_display)
    LOAD_EXT_PROC(vkAcquireDrmDisplayEXT);
    LOAD_EXT_PROC(vkGetDrmDisplayEXT);
#endif /* defined(VK_EXT_acquire_drm_display) */
#if defined(VK_EXT_acquire_xlib_display)
    LOAD_EXT_PROC(vkAcquireXlibDisplayEXT);
    LOAD_EXT_PROC(vkGetRandROutputDisplayEXT);
#endif /* defined(VK_EXT_acquire_xlib_display) */
#if defined(VK_EXT_calibrated_timestamps)
    LOAD_EXT_PROC(vkGetPhysicalDeviceCalibrateableTimeDomainsEXT);
#endif /* defined(VK_EXT_calibrated_timestamps) */
#if defined(VK_EXT_debug_report)
    LOAD_EXT_PROC(vkCreateDebugReportCallbackEXT);
    LOAD_EXT_PROC(vkDebugReportMessageEXT);
    LOAD_EXT_PROC(vkDestroyDebugReportCallbackEXT);
#endif /* defined(VK_EXT_debug_report) */
#if defined(VK_EXT_debug_utils)
    LOAD_EXT_PROC(vkCmdBeginDebugUtilsLabelEXT);
    LOAD_EXT_PROC(vkCmdEndDebugUtilsLabelEXT);
    LOAD_EXT_PROC(vkCmdInsertDebugUtilsLabelEXT);
    LOAD_EXT_PROC(vkCreateDebugUtilsMessengerEXT);
    LOAD_EXT_PROC(vkDestroyDebugUtilsMessengerEXT);
    LOAD_EXT_PROC(vkQueueBeginDebugUtilsLabelEXT);
    LOAD_EXT_PROC(vkQueueEndDebugUtilsLabelEXT);
    LOAD_EXT_PROC(vkQueueInsertDebugUtilsLabelEXT);
    LOAD_EXT_PROC(vkSetDebugUtilsObjectNameEXT);
    LOAD_EXT_PROC(vkSetDebugUtilsObjectTagEXT);
    LOAD_EXT_PROC(vkSubmitDebugUtilsMessageEXT);
#endif /* defined(VK_EXT_debug_utils) */
#if defined(VK_EXT_direct_mode_display)
    LOAD_EXT_PROC(vkReleaseDisplayEXT);
#endif /* defined(VK_EXT_direct_mode_display) */
#if defined(VK_EXT_directfb_surface)
    LOAD_EXT_PROC(vkCreateDirectFBSurfaceEXT);
    LOAD_EXT_PROC(vkGetPhysicalDeviceDirectFBPresentationSupportEXT);
#endif /* defined(VK_EXT_directfb_surface) */
#if defined(VK_EXT_display_surface_counter)
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfaceCapabilities2EXT);
#endif /* defined(VK_EXT_display_surface_counter) */
#if defined(VK_EXT_full_screen_exclusive)
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfacePresentModes2EXT);
#endif /* defined(VK_EXT_full_screen_exclusive) */
#if defined(VK_EXT_headless_surface)
    LOAD_EXT_PROC(vkCreateHeadlessSurfaceEXT);
#endif /* defined(VK_EXT_headless_surface) */
#if defined(VK_EXT_metal_surface)
    LOAD_EXT_PROC(vkCreateMetalSurfaceEXT);
#endif /* defined(VK_EXT_metal_surface) */
#if defined(VK_EXT_sample_locations)
    LOAD_EXT_PROC(vkGetPhysicalDeviceMultisamplePropertiesEXT);
#endif /* defined(VK_EXT_sample_locations) */
#if defined(VK_EXT_tooling_info)
    LOAD_EXT_PROC(vkGetPhysicalDeviceToolPropertiesEXT);
#endif /* defined(VK_EXT_tooling_info) */
#if defined(VK_FUCHSIA_imagepipe_surface)
    LOAD_EXT_PROC(vkCreateImagePipeSurfaceFUCHSIA);
#endif /* defined(VK_FUCHSIA_imagepipe_surface) */
#if defined(VK_GGP_stream_descriptor_surface)
    LOAD_EXT_PROC(vkCreateStreamDescriptorSurfaceGGP);
#endif /* defined(VK_GGP_stream_descriptor_surface) */
#if defined(VK_KHR_android_surface)
    LOAD_EXT_PROC(vkCreateAndroidSurfaceKHR);
#endif /* defined(VK_KHR_android_surface) */
#if defined(VK_KHR_calibrated_timestamps)
    LOAD_EXT_PROC(vkGetPhysicalDeviceCalibrateableTimeDomainsKHR);
#endif /* defined(VK_KHR_calibrated_timestamps) */
#if defined(VK_KHR_cooperative_matrix)
    LOAD_EXT_PROC(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
#endif /* defined(VK_KHR_cooperative_matrix) */
#if defined(VK_KHR_device_group_creation)
    LOAD_EXT_PROC(vkEnumeratePhysicalDeviceGroupsKHR);
#endif /* defined(VK_KHR_device_group_creation) */
#if defined(VK_KHR_display)
    LOAD_EXT_PROC(vkCreateDisplayModeKHR);
    LOAD_EXT_PROC(vkCreateDisplayPlaneSurfaceKHR);
    LOAD_EXT_PROC(vkGetDisplayModePropertiesKHR);
    LOAD_EXT_PROC(vkGetDisplayPlaneCapabilitiesKHR);
    LOAD_EXT_PROC(vkGetDisplayPlaneSupportedDisplaysKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceDisplayPlanePropertiesKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceDisplayPropertiesKHR);
#endif /* defined(VK_KHR_display) */
#if defined(VK_KHR_external_fence_capabilities)
    LOAD_EXT_PROC(vkGetPhysicalDeviceExternalFencePropertiesKHR);
#endif /* defined(VK_KHR_external_fence_capabilities) */
#if defined(VK_KHR_external_memory_capabilities)
    LOAD_EXT_PROC(vkGetPhysicalDeviceExternalBufferPropertiesKHR);
#endif /* defined(VK_KHR_external_memory_capabilities) */
#if defined(VK_KHR_external_semaphore_capabilities)
    LOAD_EXT_PROC(vkGetPhysicalDeviceExternalSemaphorePropertiesKHR);
#endif /* defined(VK_KHR_external_semaphore_capabilities) */
#if defined(VK_KHR_fragment_shading_rate)
    LOAD_EXT_PROC(vkGetPhysicalDeviceFragmentShadingRatesKHR);
#endif /* defined(VK_KHR_fragment_shading_rate) */
#if defined(VK_KHR_get_display_properties2)
    LOAD_EXT_PROC(vkGetDisplayModeProperties2KHR);
    LOAD_EXT_PROC(vkGetDisplayPlaneCapabilities2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceDisplayPlaneProperties2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceDisplayProperties2KHR);
#endif /* defined(VK_KHR_get_display_properties2) */
#if defined(VK_KHR_get_physical_device_properties2)
    LOAD_EXT_PROC(vkGetPhysicalDeviceFeatures2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceFormatProperties2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceImageFormatProperties2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceMemoryProperties2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceProperties2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceQueueFamilyProperties2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceSparseImageFormatProperties2KHR);
#endif /* defined(VK_KHR_get_physical_device_properties2) */
#if defined(VK_KHR_get_surface_capabilities2)
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfaceCapabilities2KHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfaceFormats2KHR);
#endif /* defined(VK_KHR_get_surface_capabilities2) */
#if defined(VK_KHR_performance_query)
    LOAD_EXT_PROC(vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR);
#endif /* defined(VK_KHR_performance_query) */
#if defined(VK_KHR_surface)
    LOAD_EXT_PROC(vkDestroySurfaceKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfaceFormatsKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfacePresentModesKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceSurfaceSupportKHR);
#endif /* defined(VK_KHR_surface) */
#if defined(VK_KHR_video_encode_queue)
    LOAD_EXT_PROC(vkGetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR);
#endif /* defined(VK_KHR_video_encode_queue) */
#if defined(VK_KHR_video_queue)
    LOAD_EXT_PROC(vkGetPhysicalDeviceVideoCapabilitiesKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceVideoFormatPropertiesKHR);
#endif /* defined(VK_KHR_video_queue) */
#if defined(VK_KHR_wayland_surface)
    LOAD_EXT_PROC(vkCreateWaylandSurfaceKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceWaylandPresentationSupportKHR);
#endif /* defined(VK_KHR_wayland_surface) */
#if defined(VK_KHR_win32_surface)
    LOAD_EXT_PROC(vkCreateWin32SurfaceKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceWin32PresentationSupportKHR);
#endif /* defined(VK_KHR_win32_surface) */
#if defined(VK_KHR_xcb_surface)
    LOAD_EXT_PROC(vkCreateXcbSurfaceKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceXcbPresentationSupportKHR);
#endif /* defined(VK_KHR_xcb_surface) */
#if defined(VK_KHR_xlib_surface)
    LOAD_EXT_PROC(vkCreateXlibSurfaceKHR);
    LOAD_EXT_PROC(vkGetPhysicalDeviceXlibPresentationSupportKHR);
#endif /* defined(VK_KHR_xlib_surface) */
#if defined(VK_MVK_ios_surface)
    LOAD_EXT_PROC(vkCreateIOSSurfaceMVK);
#endif /* defined(VK_MVK_ios_surface) */
#if defined(VK_MVK_macos_surface)
    LOAD_EXT_PROC(vkCreateMacOSSurfaceMVK);
#endif /* defined(VK_MVK_macos_surface) */
#if defined(VK_NN_vi_surface)
    LOAD_EXT_PROC(vkCreateViSurfaceNN);
#endif /* defined(VK_NN_vi_surface) */
#if defined(VK_NV_acquire_winrt_display)
    LOAD_EXT_PROC(vkAcquireWinrtDisplayNV);
    LOAD_EXT_PROC(vkGetWinrtDisplayNV);
#endif /* defined(VK_NV_acquire_winrt_display) */
#if defined(VK_NV_cooperative_matrix)
    LOAD_EXT_PROC(vkGetPhysicalDeviceCooperativeMatrixPropertiesNV);
#endif /* defined(VK_NV_cooperative_matrix) */
#if defined(VK_NV_cooperative_matrix2)
    LOAD_EXT_PROC(vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV);
#endif /* defined(VK_NV_cooperative_matrix2) */
#if defined(VK_NV_cooperative_vector)
    LOAD_EXT_PROC(vkGetPhysicalDeviceCooperativeVectorPropertiesNV);
#endif /* defined(VK_NV_cooperative_vector) */
#if defined(VK_NV_coverage_reduction_mode)
    LOAD_EXT_PROC(vkGetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV);
#endif /* defined(VK_NV_coverage_reduction_mode) */
#if defined(VK_NV_external_memory_capabilities)
    LOAD_EXT_PROC(vkGetPhysicalDeviceExternalImageFormatPropertiesNV);
#endif /* defined(VK_NV_external_memory_capabilities) */
#if defined(VK_NV_optical_flow)
    LOAD_EXT_PROC(vkGetPhysicalDeviceOpticalFlowImageFormatsNV);
#endif /* defined(VK_NV_optical_flow) */
#if defined(VK_OHOS_surface)
    LOAD_EXT_PROC(vkCreateSurfaceOHOS);
#endif /* defined(VK_OHOS_surface) */
#if defined(VK_QNX_screen_surface)
    LOAD_EXT_PROC(vkCreateScreenSurfaceQNX);
    LOAD_EXT_PROC(vkGetPhysicalDeviceScreenPresentationSupportQNX);
#endif /* defined(VK_QNX_screen_surface) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
    LOAD_EXT_PROC(vkGetPhysicalDevicePresentRectanglesKHR);
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */

#undef LOAD_PROC
#undef LOAD_EXT_PROC
    return true;
}

bool vk_load_device_functions(VkDevice device)
{
#define LOAD_PROC(name)                                                     \
    do {                                                                    \
        name = (PFN_##name)vkGetDeviceProcAddr(device, #name);              \
        if (!name) { ERR("Failed to load func: %s", #name); return false; } \
    } while (0)
#define LOAD_EXT_PROC(name) name = (PFN_##name)vkGetDeviceProcAddr(device, #name);

    LOAD_PROC(vkAllocateCommandBuffers);
    LOAD_PROC(vkAllocateDescriptorSets);
    LOAD_PROC(vkAllocateMemory);
    LOAD_PROC(vkBeginCommandBuffer);
    LOAD_PROC(vkBindBufferMemory);
    LOAD_PROC(vkBindImageMemory);
    LOAD_PROC(vkCmdBeginQuery);
    LOAD_PROC(vkCmdBeginRenderPass);
    LOAD_PROC(vkCmdBindDescriptorSets);
    LOAD_PROC(vkCmdBindIndexBuffer);
    LOAD_PROC(vkCmdBindPipeline);
    LOAD_PROC(vkCmdBindVertexBuffers);
    LOAD_PROC(vkCmdBlitImage);
    LOAD_PROC(vkCmdClearAttachments);
    LOAD_PROC(vkCmdClearColorImage);
    LOAD_PROC(vkCmdClearDepthStencilImage);
    LOAD_PROC(vkCmdCopyBuffer);
    LOAD_PROC(vkCmdCopyBufferToImage);
    LOAD_PROC(vkCmdCopyImage);
    LOAD_PROC(vkCmdCopyImageToBuffer);
    LOAD_PROC(vkCmdCopyQueryPoolResults);
    LOAD_PROC(vkCmdDispatch);
    LOAD_PROC(vkCmdDispatchIndirect);
    LOAD_PROC(vkCmdDraw);
    LOAD_PROC(vkCmdDrawIndexed);
    LOAD_PROC(vkCmdDrawIndexedIndirect);
    LOAD_PROC(vkCmdDrawIndirect);
    LOAD_PROC(vkCmdEndQuery);
    LOAD_PROC(vkCmdEndRenderPass);
    LOAD_PROC(vkCmdExecuteCommands);
    LOAD_PROC(vkCmdFillBuffer);
    LOAD_PROC(vkCmdNextSubpass);
    LOAD_PROC(vkCmdPipelineBarrier);
    LOAD_PROC(vkCmdPushConstants);
    LOAD_PROC(vkCmdResetEvent);
    LOAD_PROC(vkCmdResetQueryPool);
    LOAD_PROC(vkCmdResolveImage);
    LOAD_PROC(vkCmdSetBlendConstants);
    LOAD_PROC(vkCmdSetDepthBias);
    LOAD_PROC(vkCmdSetDepthBounds);
    LOAD_PROC(vkCmdSetEvent);
    LOAD_PROC(vkCmdSetLineWidth);
    LOAD_PROC(vkCmdSetScissor);
    LOAD_PROC(vkCmdSetStencilCompareMask);
    LOAD_PROC(vkCmdSetStencilReference);
    LOAD_PROC(vkCmdSetStencilWriteMask);
    LOAD_PROC(vkCmdSetViewport);
    LOAD_PROC(vkCmdUpdateBuffer);
    LOAD_PROC(vkCmdWaitEvents);
    LOAD_PROC(vkCmdWriteTimestamp);
    LOAD_PROC(vkCreateBuffer);
    LOAD_PROC(vkCreateBufferView);
    LOAD_PROC(vkCreateCommandPool);
    LOAD_PROC(vkCreateComputePipelines);
    LOAD_PROC(vkCreateDescriptorPool);
    LOAD_PROC(vkCreateDescriptorSetLayout);
    LOAD_PROC(vkCreateEvent);
    LOAD_PROC(vkCreateFence);
    LOAD_PROC(vkCreateFramebuffer);
    LOAD_PROC(vkCreateGraphicsPipelines);
    LOAD_PROC(vkCreateImage);
    LOAD_PROC(vkCreateImageView);
    LOAD_PROC(vkCreatePipelineCache);
    LOAD_PROC(vkCreatePipelineLayout);
    LOAD_PROC(vkCreateQueryPool);
    LOAD_PROC(vkCreateRenderPass);
    LOAD_PROC(vkCreateSampler);
    LOAD_PROC(vkCreateSemaphore);
    LOAD_PROC(vkCreateShaderModule);
    LOAD_PROC(vkDestroyBuffer);
    LOAD_PROC(vkDestroyBufferView);
    LOAD_PROC(vkDestroyCommandPool);
    LOAD_PROC(vkDestroyDescriptorPool);
    LOAD_PROC(vkDestroyDescriptorSetLayout);
    LOAD_PROC(vkDestroyDevice);
    LOAD_PROC(vkDestroyEvent);
    LOAD_PROC(vkDestroyFence);
    LOAD_PROC(vkDestroyFramebuffer);
    LOAD_PROC(vkDestroyImage);
    LOAD_PROC(vkDestroyImageView);
    LOAD_PROC(vkDestroyPipeline);
    LOAD_PROC(vkDestroyPipelineCache);
    LOAD_PROC(vkDestroyPipelineLayout);
    LOAD_PROC(vkDestroyQueryPool);
    LOAD_PROC(vkDestroyRenderPass);
    LOAD_PROC(vkDestroySampler);
    LOAD_PROC(vkDestroySemaphore);
    LOAD_PROC(vkDestroyShaderModule);
    LOAD_PROC(vkDeviceWaitIdle);
    LOAD_PROC(vkEndCommandBuffer);
    LOAD_PROC(vkFlushMappedMemoryRanges);
    LOAD_PROC(vkFreeCommandBuffers);
    LOAD_PROC(vkFreeDescriptorSets);
    LOAD_PROC(vkFreeMemory);
    LOAD_PROC(vkGetBufferMemoryRequirements);
    LOAD_PROC(vkGetDeviceMemoryCommitment);
    LOAD_PROC(vkGetDeviceQueue);
    LOAD_PROC(vkGetEventStatus);
    LOAD_PROC(vkGetFenceStatus);
    LOAD_PROC(vkGetImageMemoryRequirements);
    LOAD_PROC(vkGetImageSparseMemoryRequirements);
    LOAD_PROC(vkGetImageSubresourceLayout);
    LOAD_PROC(vkGetPipelineCacheData);
    LOAD_PROC(vkGetQueryPoolResults);
    LOAD_PROC(vkGetRenderAreaGranularity);
    LOAD_PROC(vkInvalidateMappedMemoryRanges);
    LOAD_PROC(vkMapMemory);
    LOAD_PROC(vkMergePipelineCaches);
    LOAD_PROC(vkQueueBindSparse);
    LOAD_PROC(vkQueueSubmit);
    LOAD_PROC(vkQueueWaitIdle);
    LOAD_PROC(vkResetCommandBuffer);
    LOAD_PROC(vkResetCommandPool);
    LOAD_PROC(vkResetDescriptorPool);
    LOAD_PROC(vkResetEvent);
    LOAD_PROC(vkResetFences);
    LOAD_PROC(vkSetEvent);
    LOAD_PROC(vkUnmapMemory);
    LOAD_PROC(vkUpdateDescriptorSets);
    LOAD_PROC(vkWaitForFences);
#if defined(VK_VERSION_1_1)
    LOAD_EXT_PROC(vkBindBufferMemory2);
    LOAD_EXT_PROC(vkBindImageMemory2);
    LOAD_EXT_PROC(vkCmdDispatchBase);
    LOAD_EXT_PROC(vkCmdSetDeviceMask);
    LOAD_EXT_PROC(vkCreateDescriptorUpdateTemplate);
    LOAD_EXT_PROC(vkCreateSamplerYcbcrConversion);
    LOAD_EXT_PROC(vkDestroyDescriptorUpdateTemplate);
    LOAD_EXT_PROC(vkDestroySamplerYcbcrConversion);
    LOAD_EXT_PROC(vkGetBufferMemoryRequirements2);
    LOAD_EXT_PROC(vkGetDescriptorSetLayoutSupport);
    LOAD_EXT_PROC(vkGetDeviceGroupPeerMemoryFeatures);
    LOAD_EXT_PROC(vkGetDeviceQueue2);
    LOAD_EXT_PROC(vkGetImageMemoryRequirements2);
    LOAD_EXT_PROC(vkGetImageSparseMemoryRequirements2);
    LOAD_EXT_PROC(vkTrimCommandPool);
    LOAD_EXT_PROC(vkUpdateDescriptorSetWithTemplate);
#endif /* defined(VK_VERSION_1_1) */
#if defined(VK_VERSION_1_2)
    LOAD_EXT_PROC(vkCmdBeginRenderPass2);
    LOAD_EXT_PROC(vkCmdDrawIndexedIndirectCount);
    LOAD_EXT_PROC(vkCmdDrawIndirectCount);
    LOAD_EXT_PROC(vkCmdEndRenderPass2);
    LOAD_EXT_PROC(vkCmdNextSubpass2);
    LOAD_EXT_PROC(vkCreateRenderPass2);
    LOAD_EXT_PROC(vkGetBufferDeviceAddress);
    LOAD_EXT_PROC(vkGetBufferOpaqueCaptureAddress);
    LOAD_EXT_PROC(vkGetDeviceMemoryOpaqueCaptureAddress);
    LOAD_EXT_PROC(vkGetSemaphoreCounterValue);
    LOAD_EXT_PROC(vkResetQueryPool);
    LOAD_EXT_PROC(vkSignalSemaphore);
    LOAD_EXT_PROC(vkWaitSemaphores);
#endif /* defined(VK_VERSION_1_2) */
#if defined(VK_VERSION_1_3)
    LOAD_EXT_PROC(vkCmdBeginRendering);
    LOAD_EXT_PROC(vkCmdBindVertexBuffers2);
    LOAD_EXT_PROC(vkCmdBlitImage2);
    LOAD_EXT_PROC(vkCmdCopyBuffer2);
    LOAD_EXT_PROC(vkCmdCopyBufferToImage2);
    LOAD_EXT_PROC(vkCmdCopyImage2);
    LOAD_EXT_PROC(vkCmdCopyImageToBuffer2);
    LOAD_EXT_PROC(vkCmdEndRendering);
    LOAD_EXT_PROC(vkCmdPipelineBarrier2);
    LOAD_EXT_PROC(vkCmdResetEvent2);
    LOAD_EXT_PROC(vkCmdResolveImage2);
    LOAD_EXT_PROC(vkCmdSetCullMode);
    LOAD_EXT_PROC(vkCmdSetDepthBiasEnable);
    LOAD_EXT_PROC(vkCmdSetDepthBoundsTestEnable);
    LOAD_EXT_PROC(vkCmdSetDepthCompareOp);
    LOAD_EXT_PROC(vkCmdSetDepthTestEnable);
    LOAD_EXT_PROC(vkCmdSetDepthWriteEnable);
    LOAD_EXT_PROC(vkCmdSetEvent2);
    LOAD_EXT_PROC(vkCmdSetFrontFace);
    LOAD_EXT_PROC(vkCmdSetPrimitiveRestartEnable);
    LOAD_EXT_PROC(vkCmdSetPrimitiveTopology);
    LOAD_EXT_PROC(vkCmdSetRasterizerDiscardEnable);
    LOAD_EXT_PROC(vkCmdSetScissorWithCount);
    LOAD_EXT_PROC(vkCmdSetStencilOp);
    LOAD_EXT_PROC(vkCmdSetStencilTestEnable);
    LOAD_EXT_PROC(vkCmdSetViewportWithCount);
    LOAD_EXT_PROC(vkCmdWaitEvents2);
    LOAD_EXT_PROC(vkCmdWriteTimestamp2);
    LOAD_EXT_PROC(vkCreatePrivateDataSlot);
    LOAD_EXT_PROC(vkDestroyPrivateDataSlot);
    LOAD_EXT_PROC(vkGetDeviceBufferMemoryRequirements);
    LOAD_EXT_PROC(vkGetDeviceImageMemoryRequirements);
    LOAD_EXT_PROC(vkGetDeviceImageSparseMemoryRequirements);
    LOAD_EXT_PROC(vkGetPrivateData);
    LOAD_EXT_PROC(vkQueueSubmit2);
    LOAD_EXT_PROC(vkSetPrivateData);
#endif /* defined(VK_VERSION_1_3) */
#if defined(VK_VERSION_1_4)
    LOAD_EXT_PROC(vkCmdBindDescriptorSets2);
    LOAD_EXT_PROC(vkCmdBindIndexBuffer2);
    LOAD_EXT_PROC(vkCmdPushConstants2);
    LOAD_EXT_PROC(vkCmdPushDescriptorSet);
    LOAD_EXT_PROC(vkCmdPushDescriptorSet2);
    LOAD_EXT_PROC(vkCmdPushDescriptorSetWithTemplate);
    LOAD_EXT_PROC(vkCmdPushDescriptorSetWithTemplate2);
    LOAD_EXT_PROC(vkCmdSetLineStipple);
    LOAD_EXT_PROC(vkCmdSetRenderingAttachmentLocations);
    LOAD_EXT_PROC(vkCmdSetRenderingInputAttachmentIndices);
    LOAD_EXT_PROC(vkCopyImageToImage);
    LOAD_EXT_PROC(vkCopyImageToMemory);
    LOAD_EXT_PROC(vkCopyMemoryToImage);
    LOAD_EXT_PROC(vkGetDeviceImageSubresourceLayout);
    LOAD_EXT_PROC(vkGetImageSubresourceLayout2);
    LOAD_EXT_PROC(vkGetRenderingAreaGranularity);
    LOAD_EXT_PROC(vkMapMemory2);
    LOAD_EXT_PROC(vkTransitionImageLayout);
    LOAD_EXT_PROC(vkUnmapMemory2);
#endif /* defined(VK_VERSION_1_4) */
#if defined(VK_AMDX_shader_enqueue)
    LOAD_EXT_PROC(vkCmdDispatchGraphAMDX);
    LOAD_EXT_PROC(vkCmdDispatchGraphIndirectAMDX);
    LOAD_EXT_PROC(vkCmdDispatchGraphIndirectCountAMDX);
    LOAD_EXT_PROC(vkCmdInitializeGraphScratchMemoryAMDX);
    LOAD_EXT_PROC(vkCreateExecutionGraphPipelinesAMDX);
    LOAD_EXT_PROC(vkGetExecutionGraphPipelineNodeIndexAMDX);
    LOAD_EXT_PROC(vkGetExecutionGraphPipelineScratchSizeAMDX);
#endif /* defined(VK_AMDX_shader_enqueue) */
#if defined(VK_AMD_anti_lag)
    LOAD_EXT_PROC(vkAntiLagUpdateAMD);
#endif /* defined(VK_AMD_anti_lag) */
#if defined(VK_AMD_buffer_marker)
    LOAD_EXT_PROC(vkCmdWriteBufferMarkerAMD);
#endif /* defined(VK_AMD_buffer_marker) */
#if defined(VK_AMD_buffer_marker) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2))
    LOAD_EXT_PROC(vkCmdWriteBufferMarker2AMD);
#endif /* defined(VK_AMD_buffer_marker) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)) */
#if defined(VK_AMD_display_native_hdr)
    LOAD_EXT_PROC(vkSetLocalDimmingAMD);
#endif /* defined(VK_AMD_display_native_hdr) */
#if defined(VK_AMD_draw_indirect_count)
    LOAD_EXT_PROC(vkCmdDrawIndexedIndirectCountAMD);
    LOAD_EXT_PROC(vkCmdDrawIndirectCountAMD);
#endif /* defined(VK_AMD_draw_indirect_count) */
#if defined(VK_AMD_shader_info)
    LOAD_EXT_PROC(vkGetShaderInfoAMD);
#endif /* defined(VK_AMD_shader_info) */
#if defined(VK_ANDROID_external_memory_android_hardware_buffer)
    LOAD_EXT_PROC(vkGetAndroidHardwareBufferPropertiesANDROID);
    LOAD_EXT_PROC(vkGetMemoryAndroidHardwareBufferANDROID);
#endif /* defined(VK_ANDROID_external_memory_android_hardware_buffer) */
#if defined(VK_ARM_data_graph)
    LOAD_EXT_PROC(vkBindDataGraphPipelineSessionMemoryARM);
    LOAD_EXT_PROC(vkCmdDispatchDataGraphARM);
    LOAD_EXT_PROC(vkCreateDataGraphPipelineSessionARM);
    LOAD_EXT_PROC(vkCreateDataGraphPipelinesARM);
    LOAD_EXT_PROC(vkDestroyDataGraphPipelineSessionARM);
    LOAD_EXT_PROC(vkGetDataGraphPipelineAvailablePropertiesARM);
    LOAD_EXT_PROC(vkGetDataGraphPipelinePropertiesARM);
    LOAD_EXT_PROC(vkGetDataGraphPipelineSessionBindPointRequirementsARM);
    LOAD_EXT_PROC(vkGetDataGraphPipelineSessionMemoryRequirementsARM);
#endif /* defined(VK_ARM_data_graph) */
#if defined(VK_ARM_tensors)
    LOAD_EXT_PROC(vkBindTensorMemoryARM);
    LOAD_EXT_PROC(vkCmdCopyTensorARM);
    LOAD_EXT_PROC(vkCreateTensorARM);
    LOAD_EXT_PROC(vkCreateTensorViewARM);
    LOAD_EXT_PROC(vkDestroyTensorARM);
    LOAD_EXT_PROC(vkDestroyTensorViewARM);
    LOAD_EXT_PROC(vkGetDeviceTensorMemoryRequirementsARM);
    LOAD_EXT_PROC(vkGetTensorMemoryRequirementsARM);
#endif /* defined(VK_ARM_tensors) */
#if defined(VK_ARM_tensors) && defined(VK_EXT_descriptor_buffer)
    LOAD_EXT_PROC(vkGetTensorOpaqueCaptureDescriptorDataARM);
    LOAD_EXT_PROC(vkGetTensorViewOpaqueCaptureDescriptorDataARM);
#endif /* defined(VK_ARM_tensors) && defined(VK_EXT_descriptor_buffer) */
#if defined(VK_EXT_attachment_feedback_loop_dynamic_state)
    LOAD_EXT_PROC(vkCmdSetAttachmentFeedbackLoopEnableEXT);
#endif /* defined(VK_EXT_attachment_feedback_loop_dynamic_state) */
#if defined(VK_EXT_buffer_device_address)
    LOAD_EXT_PROC(vkGetBufferDeviceAddressEXT);
#endif /* defined(VK_EXT_buffer_device_address) */
#if defined(VK_EXT_calibrated_timestamps)
    LOAD_EXT_PROC(vkGetCalibratedTimestampsEXT);
#endif /* defined(VK_EXT_calibrated_timestamps) */
#if defined(VK_EXT_color_write_enable)
    LOAD_EXT_PROC(vkCmdSetColorWriteEnableEXT);
#endif /* defined(VK_EXT_color_write_enable) */
#if defined(VK_EXT_conditional_rendering)
    LOAD_EXT_PROC(vkCmdBeginConditionalRenderingEXT);
    LOAD_EXT_PROC(vkCmdEndConditionalRenderingEXT);
#endif /* defined(VK_EXT_conditional_rendering) */
#if defined(VK_EXT_debug_marker)
    LOAD_EXT_PROC(vkCmdDebugMarkerBeginEXT);
    LOAD_EXT_PROC(vkCmdDebugMarkerEndEXT);
    LOAD_EXT_PROC(vkCmdDebugMarkerInsertEXT);
    LOAD_EXT_PROC(vkDebugMarkerSetObjectNameEXT);
    LOAD_EXT_PROC(vkDebugMarkerSetObjectTagEXT);
#endif /* defined(VK_EXT_debug_marker) */
#if defined(VK_EXT_depth_bias_control)
    LOAD_EXT_PROC(vkCmdSetDepthBias2EXT);
#endif /* defined(VK_EXT_depth_bias_control) */
#if defined(VK_EXT_descriptor_buffer)
    LOAD_EXT_PROC(vkCmdBindDescriptorBufferEmbeddedSamplersEXT);
    LOAD_EXT_PROC(vkCmdBindDescriptorBuffersEXT);
    LOAD_EXT_PROC(vkCmdSetDescriptorBufferOffsetsEXT);
    LOAD_EXT_PROC(vkGetBufferOpaqueCaptureDescriptorDataEXT);
    LOAD_EXT_PROC(vkGetDescriptorEXT);
    LOAD_EXT_PROC(vkGetDescriptorSetLayoutBindingOffsetEXT);
    LOAD_EXT_PROC(vkGetDescriptorSetLayoutSizeEXT);
    LOAD_EXT_PROC(vkGetImageOpaqueCaptureDescriptorDataEXT);
    LOAD_EXT_PROC(vkGetImageViewOpaqueCaptureDescriptorDataEXT);
    LOAD_EXT_PROC(vkGetSamplerOpaqueCaptureDescriptorDataEXT);
#endif /* defined(VK_EXT_descriptor_buffer) */
#if defined(VK_EXT_descriptor_buffer) && (defined(VK_KHR_acceleration_structure) || defined(VK_NV_ray_tracing))
    LOAD_EXT_PROC(vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT);
#endif /* defined(VK_EXT_descriptor_buffer) && (defined(VK_KHR_acceleration_structure) || defined(VK_NV_ray_tracing)) */
#if defined(VK_EXT_device_fault)
    LOAD_EXT_PROC(vkGetDeviceFaultInfoEXT);
#endif /* defined(VK_EXT_device_fault) */
#if defined(VK_EXT_device_generated_commands)
    LOAD_EXT_PROC(vkCmdExecuteGeneratedCommandsEXT);
    LOAD_EXT_PROC(vkCmdPreprocessGeneratedCommandsEXT);
    LOAD_EXT_PROC(vkCreateIndirectCommandsLayoutEXT);
    LOAD_EXT_PROC(vkCreateIndirectExecutionSetEXT);
    LOAD_EXT_PROC(vkDestroyIndirectCommandsLayoutEXT);
    LOAD_EXT_PROC(vkDestroyIndirectExecutionSetEXT);
    LOAD_EXT_PROC(vkGetGeneratedCommandsMemoryRequirementsEXT);
    LOAD_EXT_PROC(vkUpdateIndirectExecutionSetPipelineEXT);
    LOAD_EXT_PROC(vkUpdateIndirectExecutionSetShaderEXT);
#endif /* defined(VK_EXT_device_generated_commands) */
#if defined(VK_EXT_discard_rectangles)
    LOAD_EXT_PROC(vkCmdSetDiscardRectangleEXT);
#endif /* defined(VK_EXT_discard_rectangles) */
#if defined(VK_EXT_discard_rectangles) && VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION >= 2
    LOAD_EXT_PROC(vkCmdSetDiscardRectangleEnableEXT);
    LOAD_EXT_PROC(vkCmdSetDiscardRectangleModeEXT);
#endif /* defined(VK_EXT_discard_rectangles) && VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION >= 2 */
#if defined(VK_EXT_display_control)
    LOAD_EXT_PROC(vkDisplayPowerControlEXT);
    LOAD_EXT_PROC(vkGetSwapchainCounterEXT);
    LOAD_EXT_PROC(vkRegisterDeviceEventEXT);
    LOAD_EXT_PROC(vkRegisterDisplayEventEXT);
#endif /* defined(VK_EXT_display_control) */
#if defined(VK_EXT_external_memory_host)
    LOAD_EXT_PROC(vkGetMemoryHostPointerPropertiesEXT);
#endif /* defined(VK_EXT_external_memory_host) */
#if defined(VK_EXT_external_memory_metal)
    LOAD_EXT_PROC(vkGetMemoryMetalHandleEXT);
    LOAD_EXT_PROC(vkGetMemoryMetalHandlePropertiesEXT);
#endif /* defined(VK_EXT_external_memory_metal) */
#if defined(VK_EXT_fragment_density_map_offset)
    LOAD_EXT_PROC(vkCmdEndRendering2EXT);
#endif /* defined(VK_EXT_fragment_density_map_offset) */
#if defined(VK_EXT_full_screen_exclusive)
    LOAD_EXT_PROC(vkAcquireFullScreenExclusiveModeEXT);
    LOAD_EXT_PROC(vkReleaseFullScreenExclusiveModeEXT);
#endif /* defined(VK_EXT_full_screen_exclusive) */
#if defined(VK_EXT_full_screen_exclusive) && (defined(VK_KHR_device_group) || defined(VK_VERSION_1_1))
    LOAD_EXT_PROC(vkGetDeviceGroupSurfacePresentModes2EXT);
#endif /* defined(VK_EXT_full_screen_exclusive) && (defined(VK_KHR_device_group) || defined(VK_VERSION_1_1)) */
#if defined(VK_EXT_hdr_metadata)
    LOAD_EXT_PROC(vkSetHdrMetadataEXT);
#endif /* defined(VK_EXT_hdr_metadata) */
#if defined(VK_EXT_host_image_copy)
    LOAD_EXT_PROC(vkCopyImageToImageEXT);
    LOAD_EXT_PROC(vkCopyImageToMemoryEXT);
    LOAD_EXT_PROC(vkCopyMemoryToImageEXT);
    LOAD_EXT_PROC(vkTransitionImageLayoutEXT);
#endif /* defined(VK_EXT_host_image_copy) */
#if defined(VK_EXT_host_query_reset)
    LOAD_EXT_PROC(vkResetQueryPoolEXT);
#endif /* defined(VK_EXT_host_query_reset) */
#if defined(VK_EXT_image_drm_format_modifier)
    LOAD_EXT_PROC(vkGetImageDrmFormatModifierPropertiesEXT);
#endif /* defined(VK_EXT_image_drm_format_modifier) */
#if defined(VK_EXT_line_rasterization)
    LOAD_EXT_PROC(vkCmdSetLineStippleEXT);
#endif /* defined(VK_EXT_line_rasterization) */
#if defined(VK_EXT_memory_decompression)
    LOAD_EXT_PROC(vkCmdDecompressMemoryEXT);
    LOAD_EXT_PROC(vkCmdDecompressMemoryIndirectCountEXT);
#endif /* defined(VK_EXT_memory_decompression) */
#if defined(VK_EXT_mesh_shader)
    LOAD_EXT_PROC(vkCmdDrawMeshTasksEXT);
    LOAD_EXT_PROC(vkCmdDrawMeshTasksIndirectEXT);
#endif /* defined(VK_EXT_mesh_shader) */
#if defined(VK_EXT_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count))
    LOAD_EXT_PROC(vkCmdDrawMeshTasksIndirectCountEXT);
#endif /* defined(VK_EXT_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count)) */
#if defined(VK_EXT_metal_objects)
    LOAD_EXT_PROC(vkExportMetalObjectsEXT);
#endif /* defined(VK_EXT_metal_objects) */
#if defined(VK_EXT_multi_draw)
    LOAD_EXT_PROC(vkCmdDrawMultiEXT);
    LOAD_EXT_PROC(vkCmdDrawMultiIndexedEXT);
#endif /* defined(VK_EXT_multi_draw) */
#if defined(VK_EXT_opacity_micromap)
    LOAD_EXT_PROC(vkBuildMicromapsEXT);
    LOAD_EXT_PROC(vkCmdBuildMicromapsEXT);
    LOAD_EXT_PROC(vkCmdCopyMemoryToMicromapEXT);
    LOAD_EXT_PROC(vkCmdCopyMicromapEXT);
    LOAD_EXT_PROC(vkCmdCopyMicromapToMemoryEXT);
    LOAD_EXT_PROC(vkCmdWriteMicromapsPropertiesEXT);
    LOAD_EXT_PROC(vkCopyMemoryToMicromapEXT);
    LOAD_EXT_PROC(vkCopyMicromapEXT);
    LOAD_EXT_PROC(vkCopyMicromapToMemoryEXT);
    LOAD_EXT_PROC(vkCreateMicromapEXT);
    LOAD_EXT_PROC(vkDestroyMicromapEXT);
    LOAD_EXT_PROC(vkGetDeviceMicromapCompatibilityEXT);
    LOAD_EXT_PROC(vkGetMicromapBuildSizesEXT);
    LOAD_EXT_PROC(vkWriteMicromapsPropertiesEXT);
#endif /* defined(VK_EXT_opacity_micromap) */
#if defined(VK_EXT_pageable_device_local_memory)
    LOAD_EXT_PROC(vkSetDeviceMemoryPriorityEXT);
#endif /* defined(VK_EXT_pageable_device_local_memory) */
#if defined(VK_EXT_pipeline_properties)
    LOAD_EXT_PROC(vkGetPipelinePropertiesEXT);
#endif /* defined(VK_EXT_pipeline_properties) */
#if defined(VK_EXT_private_data)
    LOAD_EXT_PROC(vkCreatePrivateDataSlotEXT);
    LOAD_EXT_PROC(vkDestroyPrivateDataSlotEXT);
    LOAD_EXT_PROC(vkGetPrivateDataEXT);
    LOAD_EXT_PROC(vkSetPrivateDataEXT);
#endif /* defined(VK_EXT_private_data) */
#if defined(VK_EXT_sample_locations)
    LOAD_EXT_PROC(vkCmdSetSampleLocationsEXT);
#endif /* defined(VK_EXT_sample_locations) */
#if defined(VK_EXT_shader_module_identifier)
    LOAD_EXT_PROC(vkGetShaderModuleCreateInfoIdentifierEXT);
    LOAD_EXT_PROC(vkGetShaderModuleIdentifierEXT);
#endif /* defined(VK_EXT_shader_module_identifier) */
#if defined(VK_EXT_shader_object)
    LOAD_EXT_PROC(vkCmdBindShadersEXT);
    LOAD_EXT_PROC(vkCreateShadersEXT);
    LOAD_EXT_PROC(vkDestroyShaderEXT);
    LOAD_EXT_PROC(vkGetShaderBinaryDataEXT);
#endif /* defined(VK_EXT_shader_object) */
#if defined(VK_EXT_swapchain_maintenance1)
    LOAD_EXT_PROC(vkReleaseSwapchainImagesEXT);
#endif /* defined(VK_EXT_swapchain_maintenance1) */
#if defined(VK_EXT_transform_feedback)
    LOAD_EXT_PROC(vkCmdBeginQueryIndexedEXT);
    LOAD_EXT_PROC(vkCmdBeginTransformFeedbackEXT);
    LOAD_EXT_PROC(vkCmdBindTransformFeedbackBuffersEXT);
    LOAD_EXT_PROC(vkCmdDrawIndirectByteCountEXT);
    LOAD_EXT_PROC(vkCmdEndQueryIndexedEXT);
    LOAD_EXT_PROC(vkCmdEndTransformFeedbackEXT);
#endif /* defined(VK_EXT_transform_feedback) */
#if defined(VK_EXT_validation_cache)
    LOAD_EXT_PROC(vkCreateValidationCacheEXT);
    LOAD_EXT_PROC(vkDestroyValidationCacheEXT);
    LOAD_EXT_PROC(vkGetValidationCacheDataEXT);
    LOAD_EXT_PROC(vkMergeValidationCachesEXT);
#endif /* defined(VK_EXT_validation_cache) */
#if defined(VK_FUCHSIA_buffer_collection)
    LOAD_EXT_PROC(vkCreateBufferCollectionFUCHSIA);
    LOAD_EXT_PROC(vkDestroyBufferCollectionFUCHSIA);
    LOAD_EXT_PROC(vkGetBufferCollectionPropertiesFUCHSIA);
    LOAD_EXT_PROC(vkSetBufferCollectionBufferConstraintsFUCHSIA);
    LOAD_EXT_PROC(vkSetBufferCollectionImageConstraintsFUCHSIA);
#endif /* defined(VK_FUCHSIA_buffer_collection) */
#if defined(VK_FUCHSIA_external_memory)
    LOAD_EXT_PROC(vkGetMemoryZirconHandleFUCHSIA);
    LOAD_EXT_PROC(vkGetMemoryZirconHandlePropertiesFUCHSIA);
#endif /* defined(VK_FUCHSIA_external_memory) */
#if defined(VK_FUCHSIA_external_semaphore)
    LOAD_EXT_PROC(vkGetSemaphoreZirconHandleFUCHSIA);
    LOAD_EXT_PROC(vkImportSemaphoreZirconHandleFUCHSIA);
#endif /* defined(VK_FUCHSIA_external_semaphore) */
#if defined(VK_GOOGLE_display_timing)
    LOAD_EXT_PROC(vkGetPastPresentationTimingGOOGLE);
    LOAD_EXT_PROC(vkGetRefreshCycleDurationGOOGLE);
#endif /* defined(VK_GOOGLE_display_timing) */
#if defined(VK_HUAWEI_cluster_culling_shader)
    LOAD_EXT_PROC(vkCmdDrawClusterHUAWEI);
    LOAD_EXT_PROC(vkCmdDrawClusterIndirectHUAWEI);
#endif /* defined(VK_HUAWEI_cluster_culling_shader) */
#if defined(VK_HUAWEI_invocation_mask)
    LOAD_EXT_PROC(vkCmdBindInvocationMaskHUAWEI);
#endif /* defined(VK_HUAWEI_invocation_mask) */
#if defined(VK_HUAWEI_subpass_shading) && VK_HUAWEI_SUBPASS_SHADING_SPEC_VERSION >= 2
    LOAD_EXT_PROC(vkGetDeviceSubpassShadingMaxWorkgroupSizeHUAWEI);
#endif /* defined(VK_HUAWEI_subpass_shading) && VK_HUAWEI_SUBPASS_SHADING_SPEC_VERSION >= 2 */
#if defined(VK_HUAWEI_subpass_shading)
    LOAD_EXT_PROC(vkCmdSubpassShadingHUAWEI);
#endif /* defined(VK_HUAWEI_subpass_shading) */
#if defined(VK_INTEL_performance_query)
    LOAD_EXT_PROC(vkAcquirePerformanceConfigurationINTEL);
    LOAD_EXT_PROC(vkCmdSetPerformanceMarkerINTEL);
    LOAD_EXT_PROC(vkCmdSetPerformanceOverrideINTEL);
    LOAD_EXT_PROC(vkCmdSetPerformanceStreamMarkerINTEL);
    LOAD_EXT_PROC(vkGetPerformanceParameterINTEL);
    LOAD_EXT_PROC(vkInitializePerformanceApiINTEL);
    LOAD_EXT_PROC(vkQueueSetPerformanceConfigurationINTEL);
    LOAD_EXT_PROC(vkReleasePerformanceConfigurationINTEL);
    LOAD_EXT_PROC(vkUninitializePerformanceApiINTEL);
#endif /* defined(VK_INTEL_performance_query) */
#if defined(VK_KHR_acceleration_structure)
    LOAD_EXT_PROC(vkBuildAccelerationStructuresKHR);
    LOAD_EXT_PROC(vkCmdBuildAccelerationStructuresIndirectKHR);
    LOAD_EXT_PROC(vkCmdBuildAccelerationStructuresKHR);
    LOAD_EXT_PROC(vkCmdCopyAccelerationStructureKHR);
    LOAD_EXT_PROC(vkCmdCopyAccelerationStructureToMemoryKHR);
    LOAD_EXT_PROC(vkCmdCopyMemoryToAccelerationStructureKHR);
    LOAD_EXT_PROC(vkCmdWriteAccelerationStructuresPropertiesKHR);
    LOAD_EXT_PROC(vkCopyAccelerationStructureKHR);
    LOAD_EXT_PROC(vkCopyAccelerationStructureToMemoryKHR);
    LOAD_EXT_PROC(vkCopyMemoryToAccelerationStructureKHR);
    LOAD_EXT_PROC(vkCreateAccelerationStructureKHR);
    LOAD_EXT_PROC(vkDestroyAccelerationStructureKHR);
    LOAD_EXT_PROC(vkGetAccelerationStructureBuildSizesKHR);
    LOAD_EXT_PROC(vkGetAccelerationStructureDeviceAddressKHR);
    LOAD_EXT_PROC(vkGetDeviceAccelerationStructureCompatibilityKHR);
    LOAD_EXT_PROC(vkWriteAccelerationStructuresPropertiesKHR);
#endif /* defined(VK_KHR_acceleration_structure) */
#if defined(VK_KHR_bind_memory2)
    LOAD_EXT_PROC(vkBindBufferMemory2KHR);
    LOAD_EXT_PROC(vkBindImageMemory2KHR);
#endif /* defined(VK_KHR_bind_memory2) */
#if defined(VK_KHR_buffer_device_address)
    LOAD_EXT_PROC(vkGetBufferDeviceAddressKHR);
    LOAD_EXT_PROC(vkGetBufferOpaqueCaptureAddressKHR);
    LOAD_EXT_PROC(vkGetDeviceMemoryOpaqueCaptureAddressKHR);
#endif /* defined(VK_KHR_buffer_device_address) */
#if defined(VK_KHR_calibrated_timestamps)
    LOAD_EXT_PROC(vkGetCalibratedTimestampsKHR);
#endif /* defined(VK_KHR_calibrated_timestamps) */
#if defined(VK_KHR_copy_commands2)
    LOAD_EXT_PROC(vkCmdBlitImage2KHR);
    LOAD_EXT_PROC(vkCmdCopyBuffer2KHR);
    LOAD_EXT_PROC(vkCmdCopyBufferToImage2KHR);
    LOAD_EXT_PROC(vkCmdCopyImage2KHR);
    LOAD_EXT_PROC(vkCmdCopyImageToBuffer2KHR);
    LOAD_EXT_PROC(vkCmdResolveImage2KHR);
#endif /* defined(VK_KHR_copy_commands2) */
#if defined(VK_KHR_copy_memory_indirect)
    LOAD_EXT_PROC(vkCmdCopyMemoryIndirectKHR);
    LOAD_EXT_PROC(vkCmdCopyMemoryToImageIndirectKHR);
#endif /* defined(VK_KHR_copy_memory_indirect) */
#if defined(VK_KHR_create_renderpass2)
    LOAD_EXT_PROC(vkCmdBeginRenderPass2KHR);
    LOAD_EXT_PROC(vkCmdEndRenderPass2KHR);
    LOAD_EXT_PROC(vkCmdNextSubpass2KHR);
    LOAD_EXT_PROC(vkCreateRenderPass2KHR);
#endif /* defined(VK_KHR_create_renderpass2) */
#if defined(VK_KHR_deferred_host_operations)
    LOAD_EXT_PROC(vkCreateDeferredOperationKHR);
    LOAD_EXT_PROC(vkDeferredOperationJoinKHR);
    LOAD_EXT_PROC(vkDestroyDeferredOperationKHR);
    LOAD_EXT_PROC(vkGetDeferredOperationMaxConcurrencyKHR);
    LOAD_EXT_PROC(vkGetDeferredOperationResultKHR);
#endif /* defined(VK_KHR_deferred_host_operations) */
#if defined(VK_KHR_descriptor_update_template)
    LOAD_EXT_PROC(vkCreateDescriptorUpdateTemplateKHR);
    LOAD_EXT_PROC(vkDestroyDescriptorUpdateTemplateKHR);
    LOAD_EXT_PROC(vkUpdateDescriptorSetWithTemplateKHR);
#endif /* defined(VK_KHR_descriptor_update_template) */
#if defined(VK_KHR_device_group)
    LOAD_EXT_PROC(vkCmdDispatchBaseKHR);
    LOAD_EXT_PROC(vkCmdSetDeviceMaskKHR);
    LOAD_EXT_PROC(vkGetDeviceGroupPeerMemoryFeaturesKHR);
#endif /* defined(VK_KHR_device_group) */
#if defined(VK_KHR_display_swapchain)
    LOAD_EXT_PROC(vkCreateSharedSwapchainsKHR);
#endif /* defined(VK_KHR_display_swapchain) */
#if defined(VK_KHR_draw_indirect_count)
    LOAD_EXT_PROC(vkCmdDrawIndexedIndirectCountKHR);
    LOAD_EXT_PROC(vkCmdDrawIndirectCountKHR);
#endif /* defined(VK_KHR_draw_indirect_count) */
#if defined(VK_KHR_dynamic_rendering)
    LOAD_EXT_PROC(vkCmdBeginRenderingKHR);
    LOAD_EXT_PROC(vkCmdEndRenderingKHR);
#endif /* defined(VK_KHR_dynamic_rendering) */
#if defined(VK_KHR_dynamic_rendering_local_read)
    LOAD_EXT_PROC(vkCmdSetRenderingAttachmentLocationsKHR);
    LOAD_EXT_PROC(vkCmdSetRenderingInputAttachmentIndicesKHR);
#endif /* defined(VK_KHR_dynamic_rendering_local_read) */
#if defined(VK_KHR_external_fence_fd)
    LOAD_EXT_PROC(vkGetFenceFdKHR);
    LOAD_EXT_PROC(vkImportFenceFdKHR);
#endif /* defined(VK_KHR_external_fence_fd) */
#if defined(VK_KHR_external_fence_win32)
    LOAD_EXT_PROC(vkGetFenceWin32HandleKHR);
    LOAD_EXT_PROC(vkImportFenceWin32HandleKHR);
#endif /* defined(VK_KHR_external_fence_win32) */
#if defined(VK_KHR_external_memory_fd)
    LOAD_EXT_PROC(vkGetMemoryFdKHR);
    LOAD_EXT_PROC(vkGetMemoryFdPropertiesKHR);
#endif /* defined(VK_KHR_external_memory_fd) */
#if defined(VK_KHR_external_memory_win32)
    LOAD_EXT_PROC(vkGetMemoryWin32HandleKHR);
    LOAD_EXT_PROC(vkGetMemoryWin32HandlePropertiesKHR);
#endif /* defined(VK_KHR_external_memory_win32) */
#if defined(VK_KHR_external_semaphore_fd)
    LOAD_EXT_PROC(vkGetSemaphoreFdKHR);
    LOAD_EXT_PROC(vkImportSemaphoreFdKHR);
#endif /* defined(VK_KHR_external_semaphore_fd) */
#if defined(VK_KHR_external_semaphore_win32)
    LOAD_EXT_PROC(vkGetSemaphoreWin32HandleKHR);
    LOAD_EXT_PROC(vkImportSemaphoreWin32HandleKHR);
#endif /* defined(VK_KHR_external_semaphore_win32) */
#if defined(VK_KHR_fragment_shading_rate)
    LOAD_EXT_PROC(vkCmdSetFragmentShadingRateKHR);
#endif /* defined(VK_KHR_fragment_shading_rate) */
#if defined(VK_KHR_get_memory_requirements2)
    LOAD_EXT_PROC(vkGetBufferMemoryRequirements2KHR);
    LOAD_EXT_PROC(vkGetImageMemoryRequirements2KHR);
    LOAD_EXT_PROC(vkGetImageSparseMemoryRequirements2KHR);
#endif /* defined(VK_KHR_get_memory_requirements2) */
#if defined(VK_KHR_line_rasterization)
    LOAD_EXT_PROC(vkCmdSetLineStippleKHR);
#endif /* defined(VK_KHR_line_rasterization) */
#if defined(VK_KHR_maintenance1)
    LOAD_EXT_PROC(vkTrimCommandPoolKHR);
#endif /* defined(VK_KHR_maintenance1) */
#if defined(VK_KHR_maintenance10)
    LOAD_EXT_PROC(vkCmdEndRendering2KHR);
#endif /* defined(VK_KHR_maintenance10) */
#if defined(VK_KHR_maintenance3)
    LOAD_EXT_PROC(vkGetDescriptorSetLayoutSupportKHR);
#endif /* defined(VK_KHR_maintenance3) */
#if defined(VK_KHR_maintenance4)
    LOAD_EXT_PROC(vkGetDeviceBufferMemoryRequirementsKHR);
    LOAD_EXT_PROC(vkGetDeviceImageMemoryRequirementsKHR);
    LOAD_EXT_PROC(vkGetDeviceImageSparseMemoryRequirementsKHR);
#endif /* defined(VK_KHR_maintenance4) */
#if defined(VK_KHR_maintenance5)
    LOAD_EXT_PROC(vkCmdBindIndexBuffer2KHR);
    LOAD_EXT_PROC(vkGetDeviceImageSubresourceLayoutKHR);
    LOAD_EXT_PROC(vkGetImageSubresourceLayout2KHR);
    LOAD_EXT_PROC(vkGetRenderingAreaGranularityKHR);
#endif /* defined(VK_KHR_maintenance5) */
#if defined(VK_KHR_maintenance6)
    LOAD_EXT_PROC(vkCmdBindDescriptorSets2KHR);
    LOAD_EXT_PROC(vkCmdPushConstants2KHR);
#endif /* defined(VK_KHR_maintenance6) */
#if defined(VK_KHR_maintenance6) && defined(VK_KHR_push_descriptor)
    LOAD_EXT_PROC(vkCmdPushDescriptorSet2KHR);
    LOAD_EXT_PROC(vkCmdPushDescriptorSetWithTemplate2KHR);
#endif /* defined(VK_KHR_maintenance6) && defined(VK_KHR_push_descriptor) */
#if defined(VK_KHR_maintenance6) && defined(VK_EXT_descriptor_buffer)
    LOAD_EXT_PROC(vkCmdBindDescriptorBufferEmbeddedSamplers2EXT);
    LOAD_EXT_PROC(vkCmdSetDescriptorBufferOffsets2EXT);
#endif /* defined(VK_KHR_maintenance6) && defined(VK_EXT_descriptor_buffer) */
#if defined(VK_KHR_map_memory2)
    LOAD_EXT_PROC(vkMapMemory2KHR);
    LOAD_EXT_PROC(vkUnmapMemory2KHR);
#endif /* defined(VK_KHR_map_memory2) */
#if defined(VK_KHR_performance_query)
    LOAD_EXT_PROC(vkAcquireProfilingLockKHR);
    LOAD_EXT_PROC(vkReleaseProfilingLockKHR);
#endif /* defined(VK_KHR_performance_query) */
#if defined(VK_KHR_pipeline_binary)
    LOAD_EXT_PROC(vkCreatePipelineBinariesKHR);
    LOAD_EXT_PROC(vkDestroyPipelineBinaryKHR);
    LOAD_EXT_PROC(vkGetPipelineBinaryDataKHR);
    LOAD_EXT_PROC(vkGetPipelineKeyKHR);
    LOAD_EXT_PROC(vkReleaseCapturedPipelineDataKHR);
#endif /* defined(VK_KHR_pipeline_binary) */
#if defined(VK_KHR_pipeline_executable_properties)
    LOAD_EXT_PROC(vkGetPipelineExecutableInternalRepresentationsKHR);
    LOAD_EXT_PROC(vkGetPipelineExecutablePropertiesKHR);
    LOAD_EXT_PROC(vkGetPipelineExecutableStatisticsKHR);
#endif /* defined(VK_KHR_pipeline_executable_properties) */
#if defined(VK_KHR_present_wait)
    LOAD_EXT_PROC(vkWaitForPresentKHR);
#endif /* defined(VK_KHR_present_wait) */
#if defined(VK_KHR_present_wait2)
    LOAD_EXT_PROC(vkWaitForPresent2KHR);
#endif /* defined(VK_KHR_present_wait2) */
#if defined(VK_KHR_push_descriptor)
    LOAD_EXT_PROC(vkCmdPushDescriptorSetKHR);
#endif /* defined(VK_KHR_push_descriptor) */
#if defined(VK_KHR_ray_tracing_maintenance1) && defined(VK_KHR_ray_tracing_pipeline)
    LOAD_EXT_PROC(vkCmdTraceRaysIndirect2KHR);
#endif /* defined(VK_KHR_ray_tracing_maintenance1) && defined(VK_KHR_ray_tracing_pipeline) */
#if defined(VK_KHR_ray_tracing_pipeline)
    LOAD_EXT_PROC(vkCmdSetRayTracingPipelineStackSizeKHR);
    LOAD_EXT_PROC(vkCmdTraceRaysIndirectKHR);
    LOAD_EXT_PROC(vkCmdTraceRaysKHR);
    LOAD_EXT_PROC(vkCreateRayTracingPipelinesKHR);
    LOAD_EXT_PROC(vkGetRayTracingCaptureReplayShaderGroupHandlesKHR);
    LOAD_EXT_PROC(vkGetRayTracingShaderGroupHandlesKHR);
    LOAD_EXT_PROC(vkGetRayTracingShaderGroupStackSizeKHR);
#endif /* defined(VK_KHR_ray_tracing_pipeline) */
#if defined(VK_KHR_sampler_ycbcr_conversion)
    LOAD_EXT_PROC(vkCreateSamplerYcbcrConversionKHR);
    LOAD_EXT_PROC(vkDestroySamplerYcbcrConversionKHR);
#endif /* defined(VK_KHR_sampler_ycbcr_conversion) */
#if defined(VK_KHR_shared_presentable_image)
    LOAD_EXT_PROC(vkGetSwapchainStatusKHR);
#endif /* defined(VK_KHR_shared_presentable_image) */
#if defined(VK_KHR_swapchain)
    LOAD_EXT_PROC(vkAcquireNextImageKHR);
    LOAD_EXT_PROC(vkCreateSwapchainKHR);
    LOAD_EXT_PROC(vkDestroySwapchainKHR);
    LOAD_EXT_PROC(vkGetSwapchainImagesKHR);
    LOAD_EXT_PROC(vkQueuePresentKHR);
#endif /* defined(VK_KHR_swapchain) */
#if defined(VK_KHR_swapchain_maintenance1)
    LOAD_EXT_PROC(vkReleaseSwapchainImagesKHR);
#endif /* defined(VK_KHR_swapchain_maintenance1) */
#if defined(VK_KHR_synchronization2)
    LOAD_EXT_PROC(vkCmdPipelineBarrier2KHR);
    LOAD_EXT_PROC(vkCmdResetEvent2KHR);
    LOAD_EXT_PROC(vkCmdSetEvent2KHR);
    LOAD_EXT_PROC(vkCmdWaitEvents2KHR);
    LOAD_EXT_PROC(vkCmdWriteTimestamp2KHR);
    LOAD_EXT_PROC(vkQueueSubmit2KHR);
#endif /* defined(VK_KHR_synchronization2) */
#if defined(VK_KHR_timeline_semaphore)
    LOAD_EXT_PROC(vkGetSemaphoreCounterValueKHR);
    LOAD_EXT_PROC(vkSignalSemaphoreKHR);
    LOAD_EXT_PROC(vkWaitSemaphoresKHR);
#endif /* defined(VK_KHR_timeline_semaphore) */
#if defined(VK_KHR_video_decode_queue)
    LOAD_EXT_PROC(vkCmdDecodeVideoKHR);
#endif /* defined(VK_KHR_video_decode_queue) */
#if defined(VK_KHR_video_encode_queue)
    LOAD_EXT_PROC(vkCmdEncodeVideoKHR);
    LOAD_EXT_PROC(vkGetEncodedVideoSessionParametersKHR);
#endif /* defined(VK_KHR_video_encode_queue) */
#if defined(VK_KHR_video_queue)
    LOAD_EXT_PROC(vkBindVideoSessionMemoryKHR);
    LOAD_EXT_PROC(vkCmdBeginVideoCodingKHR);
    LOAD_EXT_PROC(vkCmdControlVideoCodingKHR);
    LOAD_EXT_PROC(vkCmdEndVideoCodingKHR);
    LOAD_EXT_PROC(vkCreateVideoSessionKHR);
    LOAD_EXT_PROC(vkCreateVideoSessionParametersKHR);
    LOAD_EXT_PROC(vkDestroyVideoSessionKHR);
    LOAD_EXT_PROC(vkDestroyVideoSessionParametersKHR);
    LOAD_EXT_PROC(vkGetVideoSessionMemoryRequirementsKHR);
    LOAD_EXT_PROC(vkUpdateVideoSessionParametersKHR);
#endif /* defined(VK_KHR_video_queue) */
#if defined(VK_NVX_binary_import)
    LOAD_EXT_PROC(vkCmdCuLaunchKernelNVX);
    LOAD_EXT_PROC(vkCreateCuFunctionNVX);
    LOAD_EXT_PROC(vkCreateCuModuleNVX);
    LOAD_EXT_PROC(vkDestroyCuFunctionNVX);
    LOAD_EXT_PROC(vkDestroyCuModuleNVX);
#endif /* defined(VK_NVX_binary_import) */
#if defined(VK_NVX_image_view_handle)
    LOAD_EXT_PROC(vkGetImageViewHandleNVX);
#endif /* defined(VK_NVX_image_view_handle) */
#if defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 3
    LOAD_EXT_PROC(vkGetImageViewHandle64NVX);
#endif /* defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 3 */
#if defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 2
    LOAD_EXT_PROC(vkGetImageViewAddressNVX);
#endif /* defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 2 */
#if defined(VK_NV_clip_space_w_scaling)
    LOAD_EXT_PROC(vkCmdSetViewportWScalingNV);
#endif /* defined(VK_NV_clip_space_w_scaling) */
#if defined(VK_NV_cluster_acceleration_structure)
    LOAD_EXT_PROC(vkCmdBuildClusterAccelerationStructureIndirectNV);
    LOAD_EXT_PROC(vkGetClusterAccelerationStructureBuildSizesNV);
#endif /* defined(VK_NV_cluster_acceleration_structure) */
#if defined(VK_NV_cooperative_vector)
    LOAD_EXT_PROC(vkCmdConvertCooperativeVectorMatrixNV);
    LOAD_EXT_PROC(vkConvertCooperativeVectorMatrixNV);
#endif /* defined(VK_NV_cooperative_vector) */
#if defined(VK_NV_copy_memory_indirect)
    LOAD_EXT_PROC(vkCmdCopyMemoryIndirectNV);
    LOAD_EXT_PROC(vkCmdCopyMemoryToImageIndirectNV);
#endif /* defined(VK_NV_copy_memory_indirect) */
#if defined(VK_NV_cuda_kernel_launch)
    LOAD_EXT_PROC(vkCmdCudaLaunchKernelNV);
    LOAD_EXT_PROC(vkCreateCudaFunctionNV);
    LOAD_EXT_PROC(vkCreateCudaModuleNV);
    LOAD_EXT_PROC(vkDestroyCudaFunctionNV);
    LOAD_EXT_PROC(vkDestroyCudaModuleNV);
    LOAD_EXT_PROC(vkGetCudaModuleCacheNV);
#endif /* defined(VK_NV_cuda_kernel_launch) */
#if defined(VK_NV_device_diagnostic_checkpoints)
    LOAD_EXT_PROC(vkCmdSetCheckpointNV);
    LOAD_EXT_PROC(vkGetQueueCheckpointDataNV);
#endif /* defined(VK_NV_device_diagnostic_checkpoints) */
#if defined(VK_NV_device_diagnostic_checkpoints) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2))
    LOAD_EXT_PROC(vkGetQueueCheckpointData2NV);
#endif /* defined(VK_NV_device_diagnostic_checkpoints) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)) */
#if defined(VK_NV_device_generated_commands)
    LOAD_EXT_PROC(vkCmdBindPipelineShaderGroupNV);
    LOAD_EXT_PROC(vkCmdExecuteGeneratedCommandsNV);
    LOAD_EXT_PROC(vkCmdPreprocessGeneratedCommandsNV);
    LOAD_EXT_PROC(vkCreateIndirectCommandsLayoutNV);
    LOAD_EXT_PROC(vkDestroyIndirectCommandsLayoutNV);
    LOAD_EXT_PROC(vkGetGeneratedCommandsMemoryRequirementsNV);
#endif /* defined(VK_NV_device_generated_commands) */
#if defined(VK_NV_device_generated_commands_compute)
    LOAD_EXT_PROC(vkCmdUpdatePipelineIndirectBufferNV);
    LOAD_EXT_PROC(vkGetPipelineIndirectDeviceAddressNV);
    LOAD_EXT_PROC(vkGetPipelineIndirectMemoryRequirementsNV);
#endif /* defined(VK_NV_device_generated_commands_compute) */
#if defined(VK_NV_external_compute_queue)
    LOAD_EXT_PROC(vkCreateExternalComputeQueueNV);
    LOAD_EXT_PROC(vkDestroyExternalComputeQueueNV);
    LOAD_EXT_PROC(vkGetExternalComputeQueueDataNV);
#endif /* defined(VK_NV_external_compute_queue) */
#if defined(VK_NV_external_memory_rdma)
    LOAD_EXT_PROC(vkGetMemoryRemoteAddressNV);
#endif /* defined(VK_NV_external_memory_rdma) */
#if defined(VK_NV_external_memory_win32)
    LOAD_EXT_PROC(vkGetMemoryWin32HandleNV);
#endif /* defined(VK_NV_external_memory_win32) */
#if defined(VK_NV_fragment_shading_rate_enums)
    LOAD_EXT_PROC(vkCmdSetFragmentShadingRateEnumNV);
#endif /* defined(VK_NV_fragment_shading_rate_enums) */
#if defined(VK_NV_low_latency2)
    LOAD_EXT_PROC(vkGetLatencyTimingsNV);
    LOAD_EXT_PROC(vkLatencySleepNV);
    LOAD_EXT_PROC(vkQueueNotifyOutOfBandNV);
    LOAD_EXT_PROC(vkSetLatencyMarkerNV);
    LOAD_EXT_PROC(vkSetLatencySleepModeNV);
#endif /* defined(VK_NV_low_latency2) */
#if defined(VK_NV_memory_decompression)
    LOAD_EXT_PROC(vkCmdDecompressMemoryIndirectCountNV);
    LOAD_EXT_PROC(vkCmdDecompressMemoryNV);
#endif /* defined(VK_NV_memory_decompression) */
#if defined(VK_NV_mesh_shader)
    LOAD_EXT_PROC(vkCmdDrawMeshTasksIndirectNV);
    LOAD_EXT_PROC(vkCmdDrawMeshTasksNV);
#endif /* defined(VK_NV_mesh_shader) */
#if defined(VK_NV_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count))
    LOAD_EXT_PROC(vkCmdDrawMeshTasksIndirectCountNV);
#endif /* defined(VK_NV_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count)) */
#if defined(VK_NV_optical_flow)
    LOAD_EXT_PROC(vkBindOpticalFlowSessionImageNV);
    LOAD_EXT_PROC(vkCmdOpticalFlowExecuteNV);
    LOAD_EXT_PROC(vkCreateOpticalFlowSessionNV);
    LOAD_EXT_PROC(vkDestroyOpticalFlowSessionNV);
#endif /* defined(VK_NV_optical_flow) */
#if defined(VK_NV_partitioned_acceleration_structure)
    LOAD_EXT_PROC(vkCmdBuildPartitionedAccelerationStructuresNV);
    LOAD_EXT_PROC(vkGetPartitionedAccelerationStructuresBuildSizesNV);
#endif /* defined(VK_NV_partitioned_acceleration_structure) */
#if defined(VK_NV_ray_tracing)
    LOAD_EXT_PROC(vkBindAccelerationStructureMemoryNV);
    LOAD_EXT_PROC(vkCmdBuildAccelerationStructureNV);
    LOAD_EXT_PROC(vkCmdCopyAccelerationStructureNV);
    LOAD_EXT_PROC(vkCmdTraceRaysNV);
    LOAD_EXT_PROC(vkCmdWriteAccelerationStructuresPropertiesNV);
    LOAD_EXT_PROC(vkCompileDeferredNV);
    LOAD_EXT_PROC(vkCreateAccelerationStructureNV);
    LOAD_EXT_PROC(vkCreateRayTracingPipelinesNV);
    LOAD_EXT_PROC(vkDestroyAccelerationStructureNV);
    LOAD_EXT_PROC(vkGetAccelerationStructureHandleNV);
    LOAD_EXT_PROC(vkGetAccelerationStructureMemoryRequirementsNV);
    LOAD_EXT_PROC(vkGetRayTracingShaderGroupHandlesNV);
#endif /* defined(VK_NV_ray_tracing) */
#if defined(VK_NV_scissor_exclusive) && VK_NV_SCISSOR_EXCLUSIVE_SPEC_VERSION >= 2
    LOAD_EXT_PROC(vkCmdSetExclusiveScissorEnableNV);
#endif /* defined(VK_NV_scissor_exclusive) && VK_NV_SCISSOR_EXCLUSIVE_SPEC_VERSION >= 2 */
#if defined(VK_NV_scissor_exclusive)
    LOAD_EXT_PROC(vkCmdSetExclusiveScissorNV);
#endif /* defined(VK_NV_scissor_exclusive) */
#if defined(VK_NV_shading_rate_image)
    LOAD_EXT_PROC(vkCmdBindShadingRateImageNV);
    LOAD_EXT_PROC(vkCmdSetCoarseSampleOrderNV);
    LOAD_EXT_PROC(vkCmdSetViewportShadingRatePaletteNV);
#endif /* defined(VK_NV_shading_rate_image) */
#if defined(VK_OHOS_external_memory)
    LOAD_EXT_PROC(vkGetMemoryNativeBufferOHOS);
    LOAD_EXT_PROC(vkGetNativeBufferPropertiesOHOS);
#endif /* defined(VK_OHOS_external_memory) */
#if defined(VK_OHOS_native_buffer)
    LOAD_EXT_PROC(vkAcquireImageOHOS);
    LOAD_EXT_PROC(vkGetSwapchainGrallocUsageOHOS);
    LOAD_EXT_PROC(vkQueueSignalReleaseImageOHOS);
#endif /* defined(VK_OHOS_native_buffer) */
#if defined(VK_QCOM_tile_memory_heap)
    LOAD_EXT_PROC(vkCmdBindTileMemoryQCOM);
#endif /* defined(VK_QCOM_tile_memory_heap) */
#if defined(VK_QCOM_tile_properties)
    LOAD_EXT_PROC(vkGetDynamicRenderingTilePropertiesQCOM);
    LOAD_EXT_PROC(vkGetFramebufferTilePropertiesQCOM);
#endif /* defined(VK_QCOM_tile_properties) */
#if defined(VK_QCOM_tile_shading)
    LOAD_EXT_PROC(vkCmdBeginPerTileExecutionQCOM);
    LOAD_EXT_PROC(vkCmdDispatchTileQCOM);
    LOAD_EXT_PROC(vkCmdEndPerTileExecutionQCOM);
#endif /* defined(VK_QCOM_tile_shading) */
#if defined(VK_QNX_external_memory_screen_buffer)
    LOAD_EXT_PROC(vkGetScreenBufferPropertiesQNX);
#endif /* defined(VK_QNX_external_memory_screen_buffer) */
#if defined(VK_VALVE_descriptor_set_host_mapping)
    LOAD_EXT_PROC(vkGetDescriptorSetHostMappingVALVE);
    LOAD_EXT_PROC(vkGetDescriptorSetLayoutHostMappingInfoVALVE);
#endif /* defined(VK_VALVE_descriptor_set_host_mapping) */
#if (defined(VK_EXT_depth_clamp_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clamp_control))
    LOAD_EXT_PROC(vkCmdSetDepthClampRangeEXT);
#endif /* (defined(VK_EXT_depth_clamp_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clamp_control)) */
#if (defined(VK_EXT_extended_dynamic_state)) || (defined(VK_EXT_shader_object))
    LOAD_EXT_PROC(vkCmdBindVertexBuffers2EXT);
    LOAD_EXT_PROC(vkCmdSetCullModeEXT);
    LOAD_EXT_PROC(vkCmdSetDepthBoundsTestEnableEXT);
    LOAD_EXT_PROC(vkCmdSetDepthCompareOpEXT);
    LOAD_EXT_PROC(vkCmdSetDepthTestEnableEXT);
    LOAD_EXT_PROC(vkCmdSetDepthWriteEnableEXT);
    LOAD_EXT_PROC(vkCmdSetFrontFaceEXT);
    LOAD_EXT_PROC(vkCmdSetPrimitiveTopologyEXT);
    LOAD_EXT_PROC(vkCmdSetScissorWithCountEXT);
    LOAD_EXT_PROC(vkCmdSetStencilOpEXT);
    LOAD_EXT_PROC(vkCmdSetStencilTestEnableEXT);
    LOAD_EXT_PROC(vkCmdSetViewportWithCountEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state2)) || (defined(VK_EXT_shader_object))
    LOAD_EXT_PROC(vkCmdSetDepthBiasEnableEXT);
    LOAD_EXT_PROC(vkCmdSetLogicOpEXT);
    LOAD_EXT_PROC(vkCmdSetPatchControlPointsEXT);
    LOAD_EXT_PROC(vkCmdSetPrimitiveRestartEnableEXT);
    LOAD_EXT_PROC(vkCmdSetRasterizerDiscardEnableEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state2)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3)) || (defined(VK_EXT_shader_object))
    LOAD_EXT_PROC(vkCmdSetAlphaToCoverageEnableEXT);
    LOAD_EXT_PROC(vkCmdSetAlphaToOneEnableEXT);
    LOAD_EXT_PROC(vkCmdSetColorBlendEnableEXT);
    LOAD_EXT_PROC(vkCmdSetColorBlendEquationEXT);
    LOAD_EXT_PROC(vkCmdSetColorWriteMaskEXT);
    LOAD_EXT_PROC(vkCmdSetDepthClampEnableEXT);
    LOAD_EXT_PROC(vkCmdSetLogicOpEnableEXT);
    LOAD_EXT_PROC(vkCmdSetPolygonModeEXT);
    LOAD_EXT_PROC(vkCmdSetRasterizationSamplesEXT);
    LOAD_EXT_PROC(vkCmdSetSampleMaskEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3) && (defined(VK_KHR_maintenance2) || defined(VK_VERSION_1_1))) || (defined(VK_EXT_shader_object))
    LOAD_EXT_PROC(vkCmdSetTessellationDomainOriginEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && (defined(VK_KHR_maintenance2) || defined(VK_VERSION_1_1))) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_transform_feedback)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_transform_feedback))
    LOAD_EXT_PROC(vkCmdSetRasterizationStreamEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_transform_feedback)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_transform_feedback)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_conservative_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_conservative_rasterization))
    LOAD_EXT_PROC(vkCmdSetConservativeRasterizationModeEXT);
    LOAD_EXT_PROC(vkCmdSetExtraPrimitiveOverestimationSizeEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_conservative_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_conservative_rasterization)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_enable)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_enable))
    LOAD_EXT_PROC(vkCmdSetDepthClipEnableEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_enable)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_enable)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_sample_locations)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_sample_locations))
    LOAD_EXT_PROC(vkCmdSetSampleLocationsEnableEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_sample_locations)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_sample_locations)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_blend_operation_advanced)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_blend_operation_advanced))
    LOAD_EXT_PROC(vkCmdSetColorBlendAdvancedEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_blend_operation_advanced)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_blend_operation_advanced)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_provoking_vertex)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_provoking_vertex))
    LOAD_EXT_PROC(vkCmdSetProvokingVertexModeEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_provoking_vertex)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_provoking_vertex)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_line_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_line_rasterization))
    LOAD_EXT_PROC(vkCmdSetLineRasterizationModeEXT);
    LOAD_EXT_PROC(vkCmdSetLineStippleEnableEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_line_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_line_rasterization)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_control))
    LOAD_EXT_PROC(vkCmdSetDepthClipNegativeOneToOneEXT);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_control)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_clip_space_w_scaling)) || (defined(VK_EXT_shader_object) && defined(VK_NV_clip_space_w_scaling))
    LOAD_EXT_PROC(vkCmdSetViewportWScalingEnableNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_clip_space_w_scaling)) || (defined(VK_EXT_shader_object) && defined(VK_NV_clip_space_w_scaling)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_viewport_swizzle)) || (defined(VK_EXT_shader_object) && defined(VK_NV_viewport_swizzle))
    LOAD_EXT_PROC(vkCmdSetViewportSwizzleNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_viewport_swizzle)) || (defined(VK_EXT_shader_object) && defined(VK_NV_viewport_swizzle)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_fragment_coverage_to_color)) || (defined(VK_EXT_shader_object) && defined(VK_NV_fragment_coverage_to_color))
    LOAD_EXT_PROC(vkCmdSetCoverageToColorEnableNV);
    LOAD_EXT_PROC(vkCmdSetCoverageToColorLocationNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_fragment_coverage_to_color)) || (defined(VK_EXT_shader_object) && defined(VK_NV_fragment_coverage_to_color)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_framebuffer_mixed_samples)) || (defined(VK_EXT_shader_object) && defined(VK_NV_framebuffer_mixed_samples))
    LOAD_EXT_PROC(vkCmdSetCoverageModulationModeNV);
    LOAD_EXT_PROC(vkCmdSetCoverageModulationTableEnableNV);
    LOAD_EXT_PROC(vkCmdSetCoverageModulationTableNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_framebuffer_mixed_samples)) || (defined(VK_EXT_shader_object) && defined(VK_NV_framebuffer_mixed_samples)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_shading_rate_image)) || (defined(VK_EXT_shader_object) && defined(VK_NV_shading_rate_image))
    LOAD_EXT_PROC(vkCmdSetShadingRateImageEnableNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_shading_rate_image)) || (defined(VK_EXT_shader_object) && defined(VK_NV_shading_rate_image)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_representative_fragment_test)) || (defined(VK_EXT_shader_object) && defined(VK_NV_representative_fragment_test))
    LOAD_EXT_PROC(vkCmdSetRepresentativeFragmentTestEnableNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_representative_fragment_test)) || (defined(VK_EXT_shader_object) && defined(VK_NV_representative_fragment_test)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_coverage_reduction_mode)) || (defined(VK_EXT_shader_object) && defined(VK_NV_coverage_reduction_mode))
    LOAD_EXT_PROC(vkCmdSetCoverageReductionModeNV);
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_coverage_reduction_mode)) || (defined(VK_EXT_shader_object) && defined(VK_NV_coverage_reduction_mode)) */
#if (defined(VK_EXT_host_image_copy)) || (defined(VK_EXT_image_compression_control))
    LOAD_EXT_PROC(vkGetImageSubresourceLayout2EXT);
#endif /* (defined(VK_EXT_host_image_copy)) || (defined(VK_EXT_image_compression_control)) */
#if (defined(VK_EXT_shader_object)) || (defined(VK_EXT_vertex_input_dynamic_state))
    LOAD_EXT_PROC(vkCmdSetVertexInputEXT);
#endif /* (defined(VK_EXT_shader_object)) || (defined(VK_EXT_vertex_input_dynamic_state)) */
#if (defined(VK_KHR_descriptor_update_template) && defined(VK_KHR_push_descriptor)) || (defined(VK_KHR_push_descriptor) && (defined(VK_VERSION_1_1) || defined(VK_KHR_descriptor_update_template)))
    LOAD_EXT_PROC(vkCmdPushDescriptorSetWithTemplateKHR);
#endif /* (defined(VK_KHR_descriptor_update_template) && defined(VK_KHR_push_descriptor)) || (defined(VK_KHR_push_descriptor) && (defined(VK_VERSION_1_1) || defined(VK_KHR_descriptor_update_template))) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
    LOAD_EXT_PROC(vkGetDeviceGroupPresentCapabilitiesKHR);
    LOAD_EXT_PROC(vkGetDeviceGroupSurfacePresentModesKHR);
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_swapchain)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
    LOAD_EXT_PROC(vkAcquireNextImage2KHR);
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_swapchain)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */

#undef LOAD_EXT_PROC
#undef LOAD_PROC

    return true;
}

static VkBool32 vk_on_debug_message(
    VkDebugUtilsMessageSeverityFlagBitsEXT           severity,
    VkDebugUtilsMessageTypeFlagsEXT                  type,
    const VkDebugUtilsMessengerCallbackDataEXT*      cb_data,
    void*                                            user_data)
{
    (void)type;
    (void)user_data;

    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ERR("VULKAN: %s", cb_data->pMessage);
    }
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        WARN("VULKAN: %s", cb_data->pMessage);
    }
    else {
        LOG("VULKAN: %s", cb_data->pMessage);
    }
    return VK_FALSE;
}

static VkSurfaceFormatKHR vk_choose_surface_format(const VkSurfaceFormatKHR* available_formats, uint32_t format_count)
{
    for (uint32_t i = 0; i < format_count; ++i) {
        if (available_formats[i].format == VK_FORMAT_B8G8R8A8_SRGB &&
            available_formats[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return available_formats[i];
        }
    }

    return available_formats[0];
}

static VkPresentModeKHR vk_choose_present_mode(const VkPresentModeKHR* available_present_modes, uint32_t present_mode_count)
{
    // @TODO: v-sync options
    for (uint32_t i = 0; i < present_mode_count; ++i) {
        if (available_present_modes[i] == VK_PRESENT_MODE_MAILBOX_KHR) {
            return VK_PRESENT_MODE_MAILBOX_KHR;
        }
    }

    for (uint32_t i = 0; i < present_mode_count; ++i) {
        if (available_present_modes[i] == VK_PRESENT_MODE_FIFO_KHR) {
            return VK_PRESENT_MODE_FIFO_KHR;
        }
    }

    return VK_PRESENT_MODE_IMMEDIATE_KHR;
}

static void vk_destroy_swapchain(void)
{
    if (state.swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(state.device, state.swapchain, state.alloc_cb);
        state.swapchain = VK_NULL_HANDLE;
    }

    if (state.swapchain_image_count > 0) {
        for (uint32_t i = 0; i < state.swapchain_image_count; ++i) {
            vkDestroyImageView(state.device, state.swapchain_image_views[i], state.alloc_cb);
            state.swapchain_image_views[i] = VK_NULL_HANDLE;

            vkDestroySemaphore(state.device, state.swapchain_image_present_semaphore[i], state.alloc_cb);
            state.swapchain_image_present_semaphore[i] = VK_NULL_HANDLE;
        }
        state.swapchain_image_count = 0;
    }
}

static VkImageSubresourceRange vk_make_image_subresource_range_all(VkImageAspectFlags aspect_mask)
{
    return (VkImageSubresourceRange){
        .aspectMask     = aspect_mask,
        .baseMipLevel   = 0,
        .levelCount     = VK_REMAINING_MIP_LEVELS,
        .baseArrayLayer = 0,
        .layerCount     = VK_REMAINING_ARRAY_LAYERS,
    };
}

static VkCommandPoolCreateInfo vk_make_command_pool_create_info(
    uint32_t queue_family_index,
    VkCommandPoolCreateFlags flags)
{
    return (VkCommandPoolCreateInfo){
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = flags,
        .queueFamilyIndex = queue_family_index,
    };
}

static VkCommandBufferAllocateInfo vk_make_command_buffer_allocate_info(VkCommandPool pool, uint32_t count)
{
    return (VkCommandBufferAllocateInfo){
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = count,
    };
}

static VkFenceCreateInfo vk_make_fence_create_info(VkFenceCreateFlags flags)
{
    return (VkFenceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = flags,
    };
}

static VkSemaphoreCreateInfo vk_make_semaphore_create_info(VkSemaphoreCreateFlags flags)
{
    return (VkSemaphoreCreateInfo){
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .flags = flags,
    };
}

static VkCommandBufferBeginInfo vk_make_command_buffer_begin_info(VkCommandBufferUsageFlags flags)
{
    return (VkCommandBufferBeginInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = flags,
    };
}

static VkSemaphoreSubmitInfo vk_make_semaphore_submit_info(VkSemaphore semaphore, VkPipelineStageFlags2KHR stage_mask)
{
    return (VkSemaphoreSubmitInfo){
        .sType         = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore     = semaphore,
        .stageMask     = stage_mask,
        .deviceIndex   = 0,
        .value         = 1,
    };
}

static VkCommandBufferSubmitInfo vk_make_command_buffer_submit_info(VkCommandBuffer cmd)
{
    return (VkCommandBufferSubmitInfo){
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
        .deviceMask    = 0,
    };
}

static VkSubmitInfo2 vk_make_submit_info2(
    VkCommandBufferSubmitInfo* cmd_submit_info,
    VkSemaphoreSubmitInfo* wait_semaphore_info,
    VkSemaphoreSubmitInfo* signal_semaphore_info)
{
    return (VkSubmitInfo2){
        .sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount   = wait_semaphore_info ? 1 : 0,
        .pWaitSemaphoreInfos      = wait_semaphore_info,
        .commandBufferInfoCount   = 1,
        .pCommandBufferInfos      = cmd_submit_info,
        .signalSemaphoreInfoCount = signal_semaphore_info ? 1 : 0,
        .pSignalSemaphoreInfos    = signal_semaphore_info,
    };
}

static VkPipelineShaderStageCreateInfo vk_make_pipeline_shader_module_create_info(
    VkShaderStageFlagBits stage,
    VkShaderModule shader_module)
{
    return (VkPipelineShaderStageCreateInfo){
        .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage  = stage,
        .module = shader_module,
        .pName  = "main",
    };
}

static VkRenderingAttachmentInfo vk_make_rendering_attachment_info(
    VkImageView image_view,
    VkClearValue* clear_value,
    VkImageLayout image_layout)
{
    VkRenderingAttachmentInfo info = (VkRenderingAttachmentInfo){
        .sType          = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView      = image_view,
        .imageLayout    = image_layout,
        .loadOp         = clear_value ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp        = VK_ATTACHMENT_STORE_OP_STORE,
    };
    if (clear_value) {
        info.clearValue = *clear_value;
    }
    return info;
}

static VkRenderingInfo vk_make_rendering_info(
    VkExtent2D extent,
    VkRenderingAttachmentInfo* color_attachments,
    uint32_t color_attachment_count,
    VkRenderingAttachmentInfo* depth_attachment)
{
    return (VkRenderingInfo){
        .sType                   = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea              = (VkRect2D){ .offset = {0, 0}, .extent = extent },
        .layerCount              = 1,
        .viewMask                = 0,
        .colorAttachmentCount    = color_attachment_count,
        .pColorAttachments       = color_attachments,
        .pDepthAttachment        = depth_attachment,
        .pStencilAttachment      = nullptr,
    };
}

static void vk_transition_image(VkCommandBuffer cmd, VkImage image, VkImageLayout curr_layout, VkImageLayout next_layout)
{
    // @TODO: Handle more complex layout transitions
    // @TODO: Check the new simplified synchronization model
    // @TODO: It would be nice to support transitioning multiple transitions at once instead of one at a time

    VkImageAspectFlags aspect_mask;
    switch (next_layout) {
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
            aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
            break;
        default:
            aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            break;
        }

    VkImageMemoryBarrier2 image_barrier = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask        = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask       = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask        = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask       = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout          = curr_layout,
        .newLayout          = next_layout,
        .subresourceRange   = vk_make_image_subresource_range_all(aspect_mask),
        .image              = image,
    };

    VkDependencyInfo dep_info = {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &image_barrier,
    };

    vkCmdPipelineBarrier2KHR(cmd, &dep_info);
}

static bool vk_create_swapchain(void)
{
    vkDeviceWaitIdle(state.device);

    ASSERT(state.surface != VK_NULL_HANDLE);
    ASSERT(state.physical_device != VK_NULL_HANDLE);
    ASSERT(state.device != VK_NULL_HANDLE);

    // We could try and use the old swapchain to create a new one. However,
    // that proves to be a headache on android when an application is resumed.
    // So for simplicity, we just destroy the old swapchain and make a new
    // one from scratch.
    // This is unlikely to cause any performance issues in practice and it
    // should only be changed after measuring real-world performance issues
    // and thorough testing on all platforms.
    vk_destroy_swapchain();

    VkSurfaceCapabilitiesKHR surf_caps;
    VK_CHECK_RET_FALSE(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(state.physical_device, state.surface, &surf_caps));

    uint32_t format_count = 0;
    VK_CHECK_RET_FALSE(
        vkGetPhysicalDeviceSurfaceFormatsKHR(state.physical_device, state.surface, &format_count, nullptr));
    if (format_count == 0) {
        ERR("VULKAN: No surface formats found");
        return false;
    }
    uint32_t present_mode_count = 0;
    VK_CHECK_RET_FALSE(
        vkGetPhysicalDeviceSurfacePresentModesKHR(state.physical_device, state.surface, &present_mode_count, nullptr));
    if (present_mode_count == 0) {
        ERR("VULKAN: No present modes found");
        return false;
    }

    VkSurfaceFormatKHR *formats = malloc(sizeof(VkSurfaceFormatKHR) * format_count);
    VkPresentModeKHR *present_modes = malloc(sizeof(VkSurfacePresentModeKHR) * present_mode_count);
    VK_CHECK_RET_FALSE(
        vkGetPhysicalDeviceSurfaceFormatsKHR(state.physical_device, state.surface, &format_count, formats));
    VK_CHECK_RET_FALSE(
        vkGetPhysicalDeviceSurfacePresentModesKHR(state.physical_device, state.surface, &present_mode_count, present_modes));

    VkSurfaceFormatKHR surface_format = vk_choose_surface_format(formats, format_count);
    VkPresentModeKHR present_mode = vk_choose_present_mode(present_modes, present_mode_count);
    free(formats);
    free(present_modes);

    VkExtent2D extent;
    if (surf_caps.currentExtent.width != UINT32_MAX) {
        extent = surf_caps.currentExtent;
    }
    else {
        int w, h;
        SDL_GetWindowSizeInPixels(state.window, &w, &h);
        extent.width  = CLAMP((uint32_t)w, surf_caps.minImageExtent.width, surf_caps.maxImageExtent.width);
        extent.height = CLAMP((uint32_t)h, surf_caps.minImageExtent.height, surf_caps.maxImageExtent.height);
    }

    ASSERT(MAX_SWAPCHAIN_IMAGES >= surf_caps.minImageCount + 1);
    uint32_t image_count = surf_caps.minImageCount + 1;
    image_count = MIN(image_count, MAX_SWAPCHAIN_IMAGES);
    if (surf_caps.maxImageCount > 0 && image_count > surf_caps.maxImageCount) {
        image_count = surf_caps.maxImageCount;
    }

    VkSharingMode sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
    if (state.graphics_queue_family_index != state.present_queue_family_index) {
        sharing_mode = VK_SHARING_MODE_CONCURRENT;
    }

    VkSwapchainCreateInfoKHR sc_ci = {
        .sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface          = state.surface,
        .minImageCount    = image_count,
        .imageFormat      = surface_format.format,
        .imageColorSpace  = surface_format.colorSpace,
        .imageExtent      = extent,
        .imageArrayLayers = 1,
        .imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = sharing_mode,
        .preTransform     = surf_caps.currentTransform,
        .compositeAlpha   = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode      = present_mode,
        .clipped          = VK_TRUE,
        .oldSwapchain     = VK_NULL_HANDLE,
    };

    VkSwapchainKHR new_swapchain;
    VK_CHECK_RET_FALSE(vkCreateSwapchainKHR(state.device, &sc_ci, state.alloc_cb, &new_swapchain));

    uint32_t new_image_count = 0;
    VK_CHECK_RET_FALSE(vkGetSwapchainImagesKHR(state.device, new_swapchain, &new_image_count, nullptr));
    if (new_image_count == 0) {
        ERR("VULKAN: No swapchain images found");
        vkDestroySwapchainKHR(state.device, new_swapchain, state.alloc_cb);
        return false;
    }
    if (new_image_count > MAX_SWAPCHAIN_IMAGES) {
        ERR("VULKAN: Swapchain image count exceeds maximum");
        vkDestroySwapchainKHR(state.device, new_swapchain, state.alloc_cb);
        return false;
    }

    VK_CHECK_RET_FALSE(vkGetSwapchainImagesKHR(state.device, new_swapchain, &new_image_count, state.swapchain_images));
    state.swapchain              = new_swapchain;
    state.swapchain_image_count  = new_image_count;
    state.swapchain_image_format = surface_format.format;
    state.swapchain_present_mode = present_mode;
    state.swapchain_extent       = extent;

    VkSemaphoreCreateInfo sem_ci = vk_make_semaphore_create_info(0);

    for (uint32_t i = 0; i < state.swapchain_image_count; ++i) {
        VkImageViewCreateInfo iv_ci = {
            .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image    = state.swapchain_images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format   = state.swapchain_image_format,
            .components = {
                .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                .a = VK_COMPONENT_SWIZZLE_IDENTITY,
            },
            .subresourceRange = vk_make_image_subresource_range_all(VK_IMAGE_ASPECT_COLOR_BIT),
        };

        VK_CHECK_RET_FALSE(vkCreateImageView(state.device, &iv_ci, state.alloc_cb, &state.swapchain_image_views[i]));
        VK_CHECK_RET_FALSE(vkCreateSemaphore(state.device, &sem_ci, state.alloc_cb, &state.swapchain_image_present_semaphore[i]));
    }

    return true;
}

static bool vk_check_vulkan_13_support(VkPhysicalDevice pd, VkPhysicalDeviceVulkan13Features* features)
{
    VkPhysicalDeviceVulkan13Features pd_features_13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };

    VkPhysicalDeviceFeatures2 pd_features2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &pd_features_13,
    };

    vkGetPhysicalDeviceFeatures2(pd, &pd_features2);

    if ((features->robustImageAccess                                  && !pd_features_13.robustImageAccess) ||
        (features->inlineUniformBlock                                 && !pd_features_13.inlineUniformBlock) ||
        (features->descriptorBindingInlineUniformBlockUpdateAfterBind && !pd_features_13.descriptorBindingInlineUniformBlockUpdateAfterBind) ||
        (features->pipelineCreationCacheControl                       && !pd_features_13.pipelineCreationCacheControl) ||
        (features->privateData                                        && !pd_features_13.privateData) ||
        (features->shaderDemoteToHelperInvocation                     && !pd_features_13.shaderDemoteToHelperInvocation) ||
        (features->shaderTerminateInvocation                          && !pd_features_13.shaderTerminateInvocation) ||
        (features->subgroupSizeControl                                && !pd_features_13.subgroupSizeControl) ||
        (features->computeFullSubgroups                               && !pd_features_13.computeFullSubgroups) ||
        (features->synchronization2                                   && !pd_features_13.synchronization2) ||
        (features->textureCompressionASTC_HDR                         && !pd_features_13.textureCompressionASTC_HDR) ||
        (features->shaderZeroInitializeWorkgroupMemory                && !pd_features_13.shaderZeroInitializeWorkgroupMemory) ||
        (features->dynamicRendering                                   && !pd_features_13.dynamicRendering) ||
        (features->shaderIntegerDotProduct                            && !pd_features_13.shaderIntegerDotProduct) ||
        (features->maintenance4                                       && !pd_features_13.maintenance4))
    {
        return false;
    }
    return true;
}

static bool vk_initialize(bool enable_validation)
{
    if (!vk_load_global_functions())
        return false;

    {
        // Create instance
        unsigned ext_count = 0;
        const char *const *exts = SDL_Vulkan_GetInstanceExtensions(&ext_count);

        VkApplicationInfo ai = {
            .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName   = APP_NAME,
            .applicationVersion = VK_MAKE_API_VERSION(0, APP_VERSION_MAJOR, APP_VERSION_MINOR, APP_VERSION_PATCH),
            .pEngineName        = ENGINE_NAME,
            .engineVersion      = VK_MAKE_API_VERSION(0, 1, 0, 0),
            .apiVersion         = VK_API_VERSION_1_3,
        };

        VkInstanceCreateInfo ci = {
            .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo        = &ai,
            .enabledExtensionCount   = ext_count,
            .ppEnabledExtensionNames = exts,
        };

        const char *layer_names[] = { "VK_LAYER_KHRONOS_validation" };
        if (enable_validation) {
            uint32_t layer_count = 0;
            VK_CHECK(vkEnumerateInstanceLayerProperties(&layer_count, nullptr));
            VkLayerProperties* layers = malloc(sizeof(VkLayerProperties) * layer_count);
            VK_CHECK(vkEnumerateInstanceLayerProperties(&layer_count, layers));

            bool found = false;
            for (uint32_t i = 0; i < layer_count; ++i) {
                if (strcmp(layers[i].layerName, layer_names[0]) == 0) {
                    found = true;
                    break;
                }
            }
            free(layers);
            if (found) {
                ci.enabledLayerCount   = 1;
                ci.ppEnabledLayerNames = layer_names;
            }
            else {
                WARN("VULKAN: Validation layer not found, disabling validation");
                enable_validation = false;
            }
        }

        if (enable_validation) {
            const char** new_exts = malloc(sizeof(char*) * (ext_count + 1));
            memcpy(new_exts, exts, sizeof(char*) * ext_count);
            new_exts[ext_count++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
            ci.ppEnabledExtensionNames = new_exts;
            ci.enabledExtensionCount += 1;
        }

        VK_CHECK(vkCreateInstance(&ci, state.alloc_cb, &state.instance));
        if (!vk_load_instance_functions(state.instance)) {
            return false;
        }

        if (enable_validation) {
            free((const char **)ci.ppEnabledExtensionNames);

            if (vkCreateDebugUtilsMessengerEXT && vkDestroyDebugUtilsMessengerEXT) {
                VkDebugUtilsMessengerCreateInfoEXT dbgmsg_ci = {
                    .sType           = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
                    .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                    .messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
                    .pfnUserCallback = vk_on_debug_message,
                };

                VkResult res = vkCreateDebugUtilsMessengerEXT(
                    state.instance, &dbgmsg_ci, state.alloc_cb, &state.debug_messenger);
                if (res != VK_SUCCESS) {
                    WARN("VULKAN: Failed to create debug utils messenger");
                    enable_validation = false;
                }
            }
            else {
                WARN("VULKAN: Debug utils functions couldn't be loaded. Validation will be disabled");
                enable_validation = false;
            }
        }
    }

    {
        // Create surface
        if (!SDL_Vulkan_CreateSurface(state.window, state.instance, state.alloc_cb, &state.surface)) {
            ERR("VULKAN: Failed to create Vulkan surface");
            return false;
        }
    }

    uint32_t device_min_api_version = VK_API_VERSION_1_3;
    VkPhysicalDeviceVulkan13Features physical_device_vulkan_1_3_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .dynamicRendering = VK_TRUE,
        .synchronization2 = VK_TRUE,
    };

    {
        // Pick physical device
        uint32_t gpu_count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(state.instance, &gpu_count, nullptr));
        if (gpu_count == 0) {
            ERR("VULKAN: No Vulkan-compatible GPU found");
            return false;
        }

        VkPhysicalDevice* gpus = malloc(sizeof(VkPhysicalDevice) * gpu_count);
        VK_CHECK(vkEnumeratePhysicalDevices(state.instance, &gpu_count, gpus));

        for (uint32_t i = 0; i < gpu_count; ++i) {
            vkGetPhysicalDeviceProperties(gpus[i], &state.physical_device_properties);
            LOG("VULKAN: Found GPU: %s", state.physical_device_properties.deviceName);
            if (state.physical_device_properties.apiVersion < device_min_api_version) {
                LOG(
                    "VULKAN: Skipping GPU %s due to insufficient API version. Requested: %u.%u.%u - Found: %u.%u.%u",
                    state.physical_device_properties.deviceName,
                    VK_API_VERSION_MAJOR(device_min_api_version),
                    VK_API_VERSION_MINOR(device_min_api_version),
                    VK_API_VERSION_PATCH(device_min_api_version),
                    VK_API_VERSION_MAJOR(state.physical_device_properties.apiVersion),
                    VK_API_VERSION_MINOR(state.physical_device_properties.apiVersion),
                    VK_API_VERSION_PATCH(state.physical_device_properties.apiVersion));
                continue;
            }

            if (!vk_check_vulkan_13_support(gpus[i], &physical_device_vulkan_1_3_features)) {
                LOG(
                    "VULKAN: Skipping GPU %s due to missing required Vulkan 1.3 features",
                    state.physical_device_properties.deviceName);
                continue;
            }

            if (state.physical_device_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                state.physical_device = gpus[i];
                LOG("VULKAN: Selected discrete GPU: %s", state.physical_device_properties.deviceName);
                break;
            }
            else if (state.physical_device == VK_NULL_HANDLE) {
                // Fallback to first available non-discrete GPU
                state.physical_device = gpus[i];
            }
        }
        if (state.physical_device == VK_NULL_HANDLE) {
            state.physical_device = gpus[0];
            vkGetPhysicalDeviceProperties(state.physical_device, &state.physical_device_properties);
            LOG("VULKAN: No discrete GPU found, selected default GPU: %s", state.physical_device_properties.deviceName);
        }
        free(gpus);
    }

    {
        // Find a queue family that supports graphics, compute and presentation
        uint32_t queue_family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(state.physical_device, &queue_family_count, nullptr);
        if (queue_family_count == 0) {
            ERR("VULKAN: No queue families found");
            return false;
        }
        VkQueueFamilyProperties* queue_families = malloc(sizeof(VkQueueFamilyProperties) * queue_family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(state.physical_device, &queue_family_count, queue_families);
        bool found = false;
        for (uint32_t i = 0; i < queue_family_count; ++i) {
            if (SDL_Vulkan_GetPresentationSupport(state.instance, state.physical_device, i) &&
                (queue_families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
            {
                state.graphics_queue_family_index = i;
                found = true;
            }
        }
        free(queue_families);
        if (!found) {
            ERR("VULKAN: Failed to find a suitable queue family");
            return false;
        }
    }

    {
        // Create logical device
        float queue_priority = 1.0f;
        VkDeviceQueueCreateInfo queue_ci = {
            .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = state.graphics_queue_family_index,
            .queueCount       = 1,
            .pQueuePriorities = &queue_priority,
        };

        const char *const device_extensions[] = {
            VK_KHR_SWAPCHAIN_EXTENSION_NAME,
            VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
        };

        VkDeviceCreateInfo device_ci = {
            .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext                   = &physical_device_vulkan_1_3_features,
            .queueCreateInfoCount    = 1,
            .pQueueCreateInfos       = &queue_ci,
            .enabledExtensionCount   = COUNTOF(device_extensions),
            .ppEnabledExtensionNames = device_extensions,
            .pEnabledFeatures        = nullptr,
        };

        VkResult res = vkCreateDevice(state.physical_device, &device_ci, state.alloc_cb, &state.device);
        if (res != VK_SUCCESS || !state.device) {
            ERR("VULKAN: Failed to create logical device");
            return false;
        }

        if (!vk_load_device_functions(state.device)) {
            return false;
        }

        vkGetDeviceQueue(state.device, state.graphics_queue_family_index, 0, &state.graphics_queue);
        state.present_queue = state.compute_queue = state.graphics_queue;
    }

    if (!vk_create_swapchain()) {
        return false;
    }

    {
        // Create a command pool and initialize frame data
        VkCommandPoolCreateInfo cp_ci = vk_make_command_pool_create_info(
            state.graphics_queue_family_index,
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
        VK_CHECK_RET_FALSE(vkCreateCommandPool(state.device, &cp_ci, state.alloc_cb, &state.command_pool));

        VkCommandBufferAllocateInfo cb_ai = vk_make_command_buffer_allocate_info(
            state.command_pool,
            MAX_FRAMES_IN_FLIGHT);
        VkCommandBuffer command_buffers[MAX_FRAMES_IN_FLIGHT];
        VK_CHECK_RET_FALSE(vkAllocateCommandBuffers(state.device, &cb_ai, command_buffers));
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            state.frames[i].command_buffer = command_buffers[i];
        }
    }

    {
        // Create synchronization objects
        VkFenceCreateInfo fence_ci = vk_make_fence_create_info(VK_FENCE_CREATE_SIGNALED_BIT);
        VkSemaphoreCreateInfo semaphore_ci = vk_make_semaphore_create_info(0);

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            VK_CHECK_RET_FALSE(vkCreateFence(state.device, &fence_ci, state.alloc_cb, &state.frames[i].render_fence));
            VK_CHECK_RET_FALSE(
                vkCreateSemaphore(
                    state.device, &semaphore_ci, state.alloc_cb, &state.frames[i].swapchain_image_acquired_semaphore));
        }
    }

    return true;
}

static void vk_shutdown(void) {
    if (state.device) {
        vkDeviceWaitIdle(state.device);
    }

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        if (state.frames[i].render_fence) {
            vkDestroyFence(state.device, state.frames[i].render_fence, state.alloc_cb);
            vkDestroySemaphore(state.device, state.frames[i].swapchain_image_acquired_semaphore, state.alloc_cb);
            state.frames[i].render_fence = VK_NULL_HANDLE;
        }
    }

    vkDestroyCommandPool(state.device, state.command_pool, state.alloc_cb);
    vk_destroy_swapchain();

    if (state.device) {
        vkDestroyDevice(state.device, state.alloc_cb);
    }

    if (state.surface) {
        vkDestroySurfaceKHR(state.instance, state.surface, state.alloc_cb);
    }

    if (state.debug_messenger) {
        vkDestroyDebugUtilsMessengerEXT(state.instance, state.debug_messenger, state.alloc_cb);
    }

    if (state.instance) {
        vkDestroyInstance(state.instance, state.alloc_cb);
    }
}

static Frame_Result vk_begin_frame(void)
{
    uint64_t frame_index = state.frame_count++ % MAX_FRAMES_IN_FLIGHT;
    Vk_Frame_Data *frame = &state.frames[frame_index];

    VK_CHECK_RET(vkWaitForFences(state.device, 1, &frame->render_fence, VK_TRUE, UINT64_MAX), FRAME_RESULT_ERROR);
    VK_CHECK_RET(vkResetFences(state.device, 1, &frame->render_fence), FRAME_RESULT_ERROR);

    static const uint32_t one_second = 1'000'000'000;

    VkResult res = vkAcquireNextImageKHR(
        state.device,
        state.swapchain,
        one_second,
        frame->swapchain_image_acquired_semaphore,
        VK_NULL_HANDLE,
        &frame->image_index);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        vk_create_swapchain();
        return FRAME_RESULT_SKIP;
    }
    else if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        ERR("VULKAN: Failed to acquire swapchain image");
        return FRAME_RESULT_ERROR;
    }

    VK_CHECK_RET(vkResetCommandBuffer(frame->command_buffer, 0), FRAME_RESULT_ERROR);
    VkCommandBufferBeginInfo cb_bi = vk_make_command_buffer_begin_info(0);
    VK_CHECK_RET(vkBeginCommandBuffer(frame->command_buffer, &cb_bi), FRAME_RESULT_ERROR);

    // @TODO: In a more general scenario, we wouldn't need to transition or clear
    // the image at the beginning of the frame. If we have a different image
    // we render to first, we could just blit the image and do the transitions
    // at the end of the frame.
    // For now, we simply render and present directly on the swapchain image.

    vk_transition_image(
        frame->command_buffer,
        state.swapchain_images[frame->image_index],
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL);

    Vec4 clear_color = coloru_to_vec4(coloru(0x03, 0x36, 0x56, 0xFF));

    VkImageSubresourceRange clear_range = vk_make_image_subresource_range_all(VK_IMAGE_ASPECT_COLOR_BIT);
    vkCmdClearColorImage(
        frame->command_buffer,
        state.swapchain_images[frame->image_index],
        VK_IMAGE_LAYOUT_GENERAL,
        &(VkClearColorValue){ .float32 = { clear_color.x, clear_color.y, clear_color.z, clear_color.w } },
        1,
        &clear_range);

    return FRAME_RESULT_SUCCESS;
}

static void vk_end_frame(void)
{
    uint64_t frame_index = (state.frame_count - 1) % MAX_FRAMES_IN_FLIGHT;
    Vk_Frame_Data *frame = &state.frames[frame_index];

    // Transition the swapchain image to PRESENT_SRC layout
    vk_transition_image(
        frame->command_buffer,
        state.swapchain_images[frame->image_index],
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    VK_CHECK(vkEndCommandBuffer(frame->command_buffer));

    // Submit command buffer
    //
    VkCommandBufferSubmitInfo cmd_submit_info = vk_make_command_buffer_submit_info(frame->command_buffer);
    VkSemaphoreSubmitInfo wait_semaphore_info = vk_make_semaphore_submit_info(
        frame->swapchain_image_acquired_semaphore,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
    VkSemaphoreSubmitInfo signal_semaphore_info = vk_make_semaphore_submit_info(
        state.swapchain_image_present_semaphore[frame->image_index],
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);

    VkSubmitInfo2 submit_info = vk_make_submit_info2(&cmd_submit_info, &wait_semaphore_info, &signal_semaphore_info);
    VK_CHECK(vkQueueSubmit2KHR(state.graphics_queue, 1, &submit_info, frame->render_fence));

    // Present swapchain image
    //
    VkPresentInfoKHR present_info = {
        .sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores    = &state.swapchain_image_present_semaphore[frame->image_index],
        .swapchainCount     = 1,
        .pSwapchains        = &state.swapchain,
        .pImageIndices      = &frame->image_index,
    };
    VkResult res = vkQueuePresentKHR(state.present_queue, &present_info);
    if (res == VK_ERROR_OUT_OF_DATE_KHR || res == VK_SUBOPTIMAL_KHR) {
        vk_create_swapchain();
    }
}

static void vk_draw_geometry(VkPipeline pipeline)
{
    uint64_t frame_index = (state.frame_count - 1) % MAX_FRAMES_IN_FLIGHT;
    Vk_Frame_Data *frame = &state.frames[frame_index];
    VkCommandBuffer cmd = frame->command_buffer;

    VkRenderingAttachmentInfo color_attachment = vk_make_rendering_attachment_info(
        state.swapchain_image_views[frame->image_index],
        nullptr,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingInfo rendering_info = vk_make_rendering_info(state.swapchain_extent, &color_attachment, 1, nullptr);
    vkCmdBeginRendering(cmd, &rendering_info);

    VkViewport viewport = (VkViewport){
        .x        = 0.0f,
        .y        = (float)state.swapchain_extent.height,
        .width    = (float)state.swapchain_extent.width,
        .height   = -(float)state.swapchain_extent.height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor = (VkRect2D){
        .offset = { 0, 0 },
        .extent = state.swapchain_extent,
    };
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    vkCmdEndRendering(cmd);
}

static VkPipelineLayout pipeline_layout_create(VkDevice device)
{
    VkPipelineLayoutCreateInfo layout_ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 0,
        .pSetLayouts            = nullptr,
        .pushConstantRangeCount = 0,
        .pPushConstantRanges    = nullptr,
    };

    VkPipelineLayout layout;
    if (vkCreatePipelineLayout(device, &layout_ci, nullptr, &layout) != VK_SUCCESS) {
        ERR("VULKAN: Failed to create pipeline layout");
        return VK_NULL_HANDLE;
    }

    return layout;
}

static void pipeline_layout_destroy(VkDevice device, VkPipelineLayout layout)
{
    vkQueueWaitIdle(state.graphics_queue);
    vkDestroyPipelineLayout(device, layout, nullptr);
}

static void pipeline_builder_init(Pipeline_Builder *builder)
{
    memset(builder, 0, sizeof(Pipeline_Builder));
    builder->input_assembly.sType                  = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    builder->input_assembly.topology               = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    builder->input_assembly.primitiveRestartEnable = VK_FALSE;
    builder->rasterization.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    builder->rasterization.cullMode                = VK_CULL_MODE_BACK_BIT;
    builder->rasterization.frontFace               = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    builder->multisample.sType                     = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    builder->depth_stencil.sType                   = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    builder->rendering.sType                       = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
}

static VkPipeline pipeline_builder_build(const Pipeline_Builder *builder, VkDevice device)
{
    VkPipelineViewportStateCreateInfo viewport_state = {
        .sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount  = 1,
    };

    VkPipelineColorBlendStateCreateInfo color_blend =  {
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .logicOpEnable   = VK_FALSE,
        .logicOp         = VK_LOGIC_OP_COPY,
        .attachmentCount = 1,
        .pAttachments    = &builder->color_blend_attachment,
    };

    VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };

    VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = COUNTOF(dynamic_states),
        .pDynamicStates    = dynamic_states,
    };

    VkGraphicsPipelineCreateInfo pipeline_ci = {
        .sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount          = builder->stage_count,
        .pStages             = builder->stages,
        .pVertexInputState   = &vertex_input,
        .pInputAssemblyState = &builder->input_assembly,
        .pViewportState      = &viewport_state,
        .pRasterizationState = &builder->rasterization,
        .pMultisampleState   = &builder->multisample,
        .pDepthStencilState  = &builder->depth_stencil,
        .pColorBlendState    = &color_blend,
        .pDynamicState       = &dynamic_state,
        .layout              = builder->layout,
        .renderPass          = VK_NULL_HANDLE,
        .subpass             = 0,
        .pNext               = &builder->rendering,
    };

    // @TODO: Pipeline cache
    VkPipeline pipeline;
    if (vkCreateGraphicsPipelines(
            device,
            VK_NULL_HANDLE,
            1,
            &pipeline_ci,
            state.alloc_cb,
            &pipeline) != VK_SUCCESS)
    {
        ERR("VULKAN: Failed to create graphics pipeline");
        return VK_NULL_HANDLE;
    }

    return pipeline;
}

static void pipeline_builder_set_graphics_shader_stages(
    Pipeline_Builder *builder,
    VkShaderModule vert_shader,
    VkShaderModule frag_shader)
{
    builder->stages[0] = vk_make_pipeline_shader_module_create_info(VK_SHADER_STAGE_VERTEX_BIT, vert_shader);
    builder->stages[1] = vk_make_pipeline_shader_module_create_info(VK_SHADER_STAGE_FRAGMENT_BIT, frag_shader);
    builder->stage_count = 2;
}

static void pipeline_builder_set_layout(Pipeline_Builder *builder, VkPipelineLayout layout)
{
    builder->layout = layout;
}

static void pipeline_builder_set_input_topology(Pipeline_Builder *builder, VkPrimitiveTopology topology)
{
    builder->input_assembly.topology = topology;
    builder->input_assembly.primitiveRestartEnable = VK_FALSE;
}

static void pipeline_builder_set_polygon_mode(Pipeline_Builder *builder, VkPolygonMode polygon_mode)
{
    builder->rasterization.polygonMode = polygon_mode;
    builder->rasterization.lineWidth   = 1.0f;
}

static void pipeline_builder_set_cull_mode(Pipeline_Builder *builder, VkCullModeFlags cull_mode, VkFrontFace front_face)
{
    builder->rasterization.cullMode  = cull_mode;
    builder->rasterization.frontFace = front_face;
}

static void pipeline_builder_set_multisampline_none(Pipeline_Builder *builder)
{
    builder->multisample.rasterizationSamples   = VK_SAMPLE_COUNT_1_BIT;
    builder->multisample.sampleShadingEnable    = VK_FALSE;
    builder->multisample.minSampleShading       = 1.0f;
    builder->multisample.pSampleMask            = nullptr;
    builder->multisample.alphaToCoverageEnable  = VK_FALSE;
    builder->multisample.alphaToOneEnable       = VK_FALSE;
}

static void pipeline_builder_disable_blending(Pipeline_Builder *builder)
{
    builder->color_blend_attachment.blendEnable         = VK_FALSE;
    builder->color_blend_attachment.colorWriteMask      =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;
}

static void pipeline_builder_set_color_attachment_format(Pipeline_Builder *builder, VkFormat format)
{
    builder->color_attachment_format           = format;
    builder->rendering.colorAttachmentCount    = 1;
    builder->rendering.pColorAttachmentFormats = &builder->color_attachment_format;
}

static void pipeline_builder_set_depth_format(Pipeline_Builder *builder, VkFormat format)
{
    builder->rendering.depthAttachmentFormat = format;
}

static void pipeline_builder_disable_depth_test(Pipeline_Builder *builder)
{
    builder->depth_stencil.depthTestEnable       = VK_FALSE;
    builder->depth_stencil.depthWriteEnable      = VK_FALSE;
    builder->depth_stencil.depthCompareOp        = VK_COMPARE_OP_ALWAYS;
    builder->depth_stencil.depthBoundsTestEnable = VK_FALSE;
    builder->depth_stencil.stencilTestEnable     = VK_FALSE;
    builder->depth_stencil.front                 = (VkStencilOpState){0};
    builder->depth_stencil.back                  = (VkStencilOpState){0};
    builder->depth_stencil.minDepthBounds       = 0.0f;
    builder->depth_stencil.maxDepthBounds       = 1.0f;
}

static void pipeline_destroy(VkDevice device, VkPipeline pipeline)
{
    vkQueueWaitIdle(state.graphics_queue);
    vkDestroyPipeline(device, pipeline, state.alloc_cb);
}

static VkShaderModule shader_module_create(VkDevice device, const char *shader_name)
{
    // @TODO: We could be caching those. For simplicity, just re-read them every
    // time (which - in this example - should be once).
    size_t code_size = 0;
    char filepath[2048];
    snprintf(filepath, sizeof(filepath), "data/shader/%s.spv", shader_name);
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        ERR("VULKAN: Failed to open shader file: %s", filepath);
        return VK_NULL_HANDLE;
    }

    fseek(f, 0, SEEK_END);
    code_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    ASSERT(code_size % 4 == 0);

    char* code_buffer = malloc(code_size);
    fread(code_buffer, 1, code_size, f);
    fclose(f);


    VkShaderModuleCreateInfo sm_ci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code_size,
        .pCode    = (const uint32_t*)code_buffer,
    };

    VkShaderModule shader_module;
    if (vkCreateShaderModule(device, &sm_ci, nullptr, &shader_module) != VK_SUCCESS) {
        ERR("VULKAN: Failed to create shader module for file: %s", filepath);
    }

    free(code_buffer);
    return shader_module;
}

static void shader_module_destroy(VkDevice device, VkShaderModule shader_module)
{
    vkDestroyShaderModule(device, shader_module, nullptr);
}

