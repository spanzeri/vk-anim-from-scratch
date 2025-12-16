#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdbool.h>
#include <math.h>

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
#define WIN_WIDTH               1600
#define WIN_HEIGHT              900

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

typedef struct String {
    char    *ptr;
    size_t  len;
} String;

#define string_from_lit(lit) string_from_buff((lit), sizeof(lit) - 1)

static String string_from_cstr(const char* cstr);
static String string_from_buff(const char* buff, size_t len);
static String string_substring(String str, size_t start, size_t len);
static String string_from_range(const char* start, const char* end);

static bool string_eql(String a, String b);
static int  string_cmp(String a, String b);

#define MAX_SWAPCHAIN_IMAGES 4
#define MAX_FRAMES_IN_FLIGHT 3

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

typedef union Mat4 {
    struct {
        Vec4 i, j, k, t;
    };
    struct {
        float m00, m01, m02, m03;
        float m10, m11, m12, m13;
        float m20, m21, m22, m23;
        float m30, m31, m32, m33;
    };
    float m[4][4];
    float c[16];
} Mat4;

typedef union Quat {
    struct { float x, y, z, w; };
    float c[4];
} Quat;

static float    deg_to_rad(float degrees);

static Vec2     vec2(float x, float y);
static Vec3     vec3(float x, float y, float z);
static Vec4     vec4(float x, float y, float z, float w);
static Quat     quat(float x, float y, float z, float w);

static float    vec2_length(Vec2 v);
static float    vec3_length(Vec3 v);
static float    vec4_length(Vec4 v);

#define vec_length(v) _Generic((v), \
    Vec2: vec2_length,          \
    Vec3: vec3_length,          \
    Vec4: vec4_length           \
)(v)

static float    vec3_dot(Vec3 a, Vec3 b);
static Vec3     vec3_cross(Vec3 a, Vec3 b);
static Vec3     vec3_normalize(Vec3 v);
static Vec3     vec3_add(Vec3 a, Vec3 b);
static Vec3     vec3_sub(Vec3 a, Vec3 b);
static Vec3     vec3_mul(Vec3 v, float s);
static Vec3     vec3_div(Vec3 v, float s);

static ColorU   coloru(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
static Vec3     coloru_to_vec3(ColorU c);
static Vec4     coloru_to_vec4(ColorU c);
static Mat4     mat4_identity(void);
static Mat4     mat4_perspective(float fov_y_radians, float aspect, float z_near);
static Mat4     mat4_look_at(Vec3 from, Vec3 to, Vec3 up);
static Mat4     mat4_from_quat(Quat q);
static Mat4     mat4_from_trs(Vec3 translation, Quat rotation, Vec3 scale);
static Mat4     mat4_mul_mat4(const Mat4 *a, const Mat4 *b);
static Vec4     mat4_mul_vec4(const Mat4 *m, Vec4 v);
static Mat4     mat4_transpose(const Mat4 *m);
static Mat4     mat4_invert_affine(const Mat4 *m);
static Mat4     mat4_invert(const Mat4 *m);
static Quat     quat_identity(void);
static Quat     quat_normalize(Quat q);
static Quat     quat_from_axis_angle(Vec3 axis, float angle_radians);

#define mat4_mul(a, b) _Generic((b), \
    Mat4*: mat4_mul_mat4,         \
    Vec4: mat4_mul_vec4           \
)(a, b)

typedef struct Vk_Frame_Data {
    VkCommandBuffer command_buffer;
    VkFence         render_fence;
    VkSemaphore     swapchain_image_acquired_semaphore;
    uint32_t        image_index;
    VkDescriptorSet scene_descriptor_set;
} Vk_Frame_Data;

typedef enum GPU_Buffer_Usage {
    GPU_BUFFER_USAGE_VERTEX_BUFFER    = 1 << 0,
    GPU_BUFFER_USAGE_INDEX_BUFFER     = 1 << 1,
    GPU_BUFFER_USAGE_UNIFORM_BUFFER   = 1 << 2,
    GPU_BUFFER_USAGE_TRANSFER_SRC     = 1 << 3,
    GPU_BUFFER_USAGE_STORAGE_BUFFER   = 1 << 4,
} GPU_Buffer_Usage;
typedef int32_t GPU_Buffer_Usage_Flags;

typedef enum GPU_Buffer_Memory_Usage {
    GPU_BUFFER_MEMORY_USAGE_GPU_ONLY       = 0,
    GPU_BUFFER_MEMORY_USAGE_CPU_TO_GPU     = 1,
    GPU_BUFFER_MEMORY_USAGE_GPU_TO_CPU     = 2,
    GPU_BUFFER_MEMORY_USAGE_CPU_READ_WRITE = 3,
} GPU_Buffer_Memory_Usage;

typedef struct GPU_Buffer {
    VkBuffer        buffer;
    VkDeviceMemory  memory;
    VkDeviceSize    size;
} GPU_Buffer;

typedef struct GPU_Image {
    VkImage         handle;
    VkDeviceMemory  memory;
    VkImageView     view;
    VkFormat        format;
    int32_t         width;
    int32_t         height;
    int32_t         depth;
} GPU_Image;

typedef struct Vertex {
    Vec3    position;
    Vec3    color;
} Vertex;

typedef struct Skinned_Vertex {
    Vertex   base;
    float    joint_weights[4];
    uint16_t joint_indices[4];
} Skinned_Vertex;

typedef struct Skin {
    Mat4        *inverse_bind_matrices;
    Mat4        *joint_matrices;
    size_t      joint_count;
} Skin;

typedef struct Mesh {
    GPU_Buffer  vertex_buffer;
    GPU_Buffer  index_buffer;
    uint32_t    vertex_count;
    uint32_t    index_count;
    Mat4        model_matrix;
} Mesh;

typedef struct Skinned_Mesh_Push_Constant {
    Mat4     model_matrix;
    uint32_t joint_offset;
} Skinned_Mesh_Push_Constant;

typedef struct Scene_Info {
    Mat4    view_matrix;
    Mat4    proj_matrix;
    Mat4    vp_matrix;
} Scene_Info;

typedef struct GPU_Pipeline {
    VkPipeline          handle;
    VkPipelineLayout    layout;
} GPU_Pipeline;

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
    GPU_Image                   depth_image;
    VkCommandPool               command_pool;
    Vk_Frame_Data               frames[MAX_FRAMES_IN_FLIGHT];
    VkDescriptorSetLayout       scene_descriptor_set_layout;
    VkDescriptorSetLayout       joints_descriptor_set_layout;
    VkDescriptorSet             joints_descriptor_set;
    VkDescriptorPool            descriptor_pool;
    GPU_Buffer                  scene_info_buffer;
    GPU_Buffer                  mesh_staging_buffer;
    GPU_Buffer                  joint_matrix_buffer;
    Mesh                        meshes[32];
    Mesh                        skinned_meshes[32];
    Skin                        skins[32];
    size_t                      mesh_count;
    size_t                      skinned_mesh_count;
    GPU_Pipeline                triangle_pipeline;
    GPU_Pipeline                mesh_pipeline;
    GPU_Pipeline                skinned_mesh_pipeline;
    Mat4                        proj_matrix;
    Mat4                        view_matrix;
} state;

typedef enum {
    FRAME_RESULT_SUCCESS = 0,
    FRAME_RESULT_SKIP,
    FRAME_RESULT_ERROR,
} Frame_Result;

#define PIPELINE_MAX_SHADER_STAGES     5
#define PIPELINE_MAX_VERTEX_BINDINGS   8
#define PIPELINE_MAX_VERTEX_ATTRIBUTES PIPELINE_MAX_VERTEX_BINDINGS * 4

typedef struct Pipeline_Builder {
    VkPipelineShaderStageCreateInfo         stages[PIPELINE_MAX_SHADER_STAGES];
    uint32_t                                stage_count;
    VkPipelineLayout                        layout;
    VkPipelineInputAssemblyStateCreateInfo  input_assembly;
    VkVertexInputBindingDescription         vertex_binding[PIPELINE_MAX_VERTEX_BINDINGS];
    uint32_t                                vertex_binding_count;
    VkVertexInputAttributeDescription       vertex_attributes[PIPELINE_MAX_VERTEX_ATTRIBUTES];
    uint32_t                                vertex_attribute_count;
    VkPipelineRasterizationStateCreateInfo  rasterization;
    VkPipelineColorBlendAttachmentState     color_blend_attachment;
    VkPipelineMultisampleStateCreateInfo    multisample;
    VkPipelineDepthStencilStateCreateInfo   depth_stencil;
    VkPipelineRenderingCreateInfo           rendering;
    VkFormat                                color_attachment_format;
} Pipeline_Builder;

static bool         vk_initialize(bool enable_validation);
static void         vk_shutdown(void);
static Frame_Result vk_begin_frame(void);
static void         vk_end_frame(void);
static void         vk_draw_geometry(void);

static bool         file_read_all(const char *filename, uint8_t **data, size_t *out_size);
static void         file_free_data(uint8_t *data);

static void         pipeline_builder_init(Pipeline_Builder *builder);
static VkPipeline   pipeline_builder_build(const Pipeline_Builder *builder, VkDevice device);

static void         pipeline_destroy(VkDevice device, VkPipeline pipeline);
static void         pipeline_builder_set_graphics_shader_stages(Pipeline_Builder *builder,
                                                                VkShaderModule vert_shader,
                                                                VkShaderModule frag_shader);
static void         pipeline_builder_set_layout(Pipeline_Builder *builder, VkPipelineLayout layout);
static void         pipeline_builder_add_vertex_input(Pipeline_Builder *builder,
                                                      VkVertexInputBindingDescription binding_desc,
                                                      VkVertexInputAttributeDescription* attribute_descs,
                                                      uint32_t attribute_count);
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

static GPU_Buffer   gpu_buffer_create(size_t size, GPU_Buffer_Usage_Flags usage, GPU_Buffer_Memory_Usage memory_usage);
static void         gpu_buffer_destroy(GPU_Buffer *buffer);
static void         *gpu_buffer_map(GPU_Buffer *buffer);
static void         gpu_buffer_unmap(GPU_Buffer *buffer);

static GPU_Image    gpu_image_create_2d(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage);
static void         gpu_image_destroy(GPU_Image *image);

static bool         pipelines_init(void);
static void         pipelines_shutdown(void);

static bool         create_gpu_mesh(size_t vertex_size,
                                    const Vertex *vertices, size_t vertex_count,
                                    const uint32_t *indices, size_t index_count,
                                    Mesh *out_mesh);
static bool         init_quad_mesh(void);
static bool         init_meshes_from_gltf(const char *gltf_filename);
static void         meshes_shutdown(void);

typedef enum {
    JSON_TOK_INVALID,
    JSON_TOK_OBJECT,
    JSON_TOK_ARRAY,
    JSON_TOK_STRING,
    JSON_TOK_INTEGER,
    JSON_TOK_FLOAT,
    JSON_TOK_TRUE,
    JSON_TOK_FALSE,
    JSON_TOK_NULL,
} JSON_Token_Kind;

typedef struct JSON_Token JSON_Token;

struct JSON_Token {
    JSON_Token_Kind kind;
    int             size;
    const char      *start;
    const char      *end;
    JSON_Token      *parent;
};

typedef struct GLTF_Node {
    int32_t     flags;
    String      name;
    int32_t     *children;
    size_t      child_count;
    int32_t     camera;
    int32_t     skin;
    int32_t     mesh;
    int32_t     parent;
    union {
        Mat4    matrix;
        struct {
            Vec3    translation;
            Quat    rotation;
            Vec3    scale;
        };
    };
} GLTF_Node;

typedef struct GLTF_Scene {
    int         *nodes;
    size_t      node_count;
    String      name;
} GLTF_Scene;

typedef enum GLTF_Attribute_Semantic {
    GLTF_ATTRIBUTE_SEMANTIC_INVALID = 0,
    GLTF_ATTRIBUTE_SEMANTIC_POSITION,
    GLTF_ATTRIBUTE_SEMANTIC_NORMAL,
    GLTF_ATTRIBUTE_SEMANTIC_TANGENT,
    GLTF_ATTRIBUTE_SEMANTIC_TEXCOORD,
    GLTF_ATTRIBUTE_SEMANTIC_COLOR,
    GLTF_ATTRIBUTE_SEMANTIC_JOINTS,
    GLTF_ATTRIBUTE_SEMANTIC_WEIGHTS,
} GLTF_Attribute_Semantic;

typedef struct GLTF_Attribute {
    GLTF_Attribute_Semantic semantic;
    int32_t                 index;
    int32_t                 accessor;
} GLTF_Attribute;

typedef struct GLTF_Primitive {
    GLTF_Attribute  *attributes;
    size_t          attribute_count;
    int32_t         indices;
    int32_t         material;
    int32_t         mode;
} GLTF_Primitive;

typedef struct GLTF_Mesh {
    String          name;
    GLTF_Primitive  *primitives;
    size_t          primitive_count;
} GLTF_Mesh;

typedef enum GLTF_Component_Type {
    GLTF_COMPONENT_TYPE_INVALID        = 0,
    GLTF_COMPONENT_TYPE_BYTE           = 5120,
    GLTF_COMPONENT_TYPE_UNSIGNED_BYTE  = 5121,
    GLTF_COMPONENT_TYPE_SHORT          = 5122,
    GLTF_COMPONENT_TYPE_UNSIGNED_SHORT = 5123,
    GLTF_COMPONENT_TYPE_UNSIGNED_INT   = 5125,
    GLTF_COMPONENT_TYPE_FLOAT          = 5126,
} GLTF_Component_Type;

typedef enum GLTF_Accessor_Type {
    GLTF_ACCESSOR_TYPE_INVALID     = 0,
    GLTF_ACCESSOR_TYPE_SCALAR      = 1,
    GLTF_ACCESSOR_TYPE_VEC2        = 2,
    GLTF_ACCESSOR_TYPE_VEC3        = 3,
    GLTF_ACCESSOR_TYPE_VEC4        = 4,
    GLTF_ACCESSOR_TYPE_MAT2        = 5,
    GLTF_ACCESSOR_TYPE_MAT3        = 6,
    GLTF_ACCESSOR_TYPE_MAT4        = 7,
} GLTF_Accessor_Type;

typedef struct GLTF_Accessor {
    String              name;
    int32_t             buffer_view;
    size_t              byte_offset;
    GLTF_Component_Type component_type;
    GLTF_Accessor_Type  type;
    bool                normalized;
    size_t              count;
    float               min[16];
    float               max[16];
    size_t              min_count;
    size_t              max_count;
} GLTF_Accessor;

typedef struct GLTF_Buffer_View {
    String      name;
    int32_t     buffer;
    size_t      byte_offset;
    size_t      byte_length;
    size_t      byte_stride;
    uint32_t    target;
} GLTF_Buffer_View;

typedef enum GLTF_SKin_Flags {
    GLTF_SKIN_FLAG_NONE                      = 0,
    GLTF_SKIN_FLAG_HAS_INVERSE_BIND_MATRICES = 1 << 0,
    GLTF_SKIN_FLAG_HAS_SKELETON              = 1 << 1,
} GLTF_Skin_Flags;

typedef struct GLTF_Skin {
    String          name;
    GLTF_Skin_Flags flags;
    int32_t         inverse_bind_matrices;
    int32_t         *joints;
    size_t          joint_count;
    int32_t         skeleton;
} GLTF_Skin;

typedef struct GLTF_Buffer {
    String      name;
    size_t      byte_length;
    String      uri;
} GLTF_Buffer;

typedef struct GLTF_JSON_Data {
    JSON_Token* toks;
    int         tok_count;
} GLTF_JSON_Data;

typedef struct GLTF_Asset {
    GLTF_JSON_Data      json;
    String              version;
    String              min_version;
    int                 scene;
    GLTF_Node           *nodes;
    size_t              node_count;
    GLTF_Scene          *scenes;
    size_t              scene_count;
    GLTF_Mesh           *meshes;
    size_t              mesh_count;
    GLTF_Accessor       *accessors;
    size_t              accessor_count;
    GLTF_Buffer         *buffers;
    size_t              buffer_count;
    GLTF_Buffer_View    *buffer_views;
    size_t              buffer_view_count;
    GLTF_Skin           *skins;
    size_t              skin_count;

    size_t              bin_size;
    uint8_t             *bin_data;
} GLTF_Asset;

typedef enum GLTF_Node_Flags {
    GLTF_NODE_FLAG_NONE             = 0,
    GLTF_NODE_FLAG_HAS_MESH         = 1 << 0,
    GLTF_NODE_FLAG_HAS_CAMERA       = 1 << 1,
    GLTF_NODE_FLAG_HAS_SKIN         = 1 << 2,
    GLTF_NODE_FLAG_HAS_WEIGHTS      = 1 << 3,
    GLTF_NODE_FLAG_HAS_MATRIX       = 1 << 4,
    GLTF_NODE_FLAG_HAS_TRANSLATION  = 1 << 5,
    GLTF_NODE_FLAG_HAS_ROTATION     = 1 << 6,
    GLTF_NODE_FLAG_HAS_SCALE        = 1 << 7,
} GLTF_Node_Flags;

static bool             gltf_load                       (GLTF_Asset* asset, const char *filename);
static void             gltf_free                       (GLTF_Asset* asset);
static GLTF_Accessor*   gltf_get_index_accessor         (const GLTF_Asset* asset, GLTF_Primitive* primitive);
static GLTF_Accessor*   gltf_find_accessor              (const GLTF_Asset* asset, GLTF_Primitive* primitive,
                                                         GLTF_Attribute_Semantic semantic, int32_t index);
static size_t           gltf_get_component_type_size    (GLTF_Component_Type component_type);
static size_t           gltf_get_accessor_type_count    (GLTF_Accessor_Type type);
static size_t           gltf_get_accessor_element_size  (const GLTF_Accessor* accessor);
static bool             gltf_read_accessor_floats       (const GLTF_Asset* asset, const GLTF_Accessor* accessor,
                                                         float* out_floats, size_t max_float_count);
static bool             gltf_read_accessor_raw          (const GLTF_Asset* asset, const GLTF_Accessor* accessor,
                                                         void* out_data, size_t data_size);
static bool             gltf_node_transform_local       (const GLTF_Asset* asset, int32_t node_index, Mat4* out_matrix);
static bool             gltf_node_transform_global      (const GLTF_Asset* asset, int32_t node_index, Mat4* out_matrix);

int main(int argc, char **argv)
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

    if (!pipelines_init()) {
        ERR("pipelines_init failed");
        exit(1);
    }

        if (!init_quad_mesh()) {
        ERR("mesh_init failed");
        exit(1);
    }

    char gltf_filename[1024] = "data/assets/CesiumMan.glb";
    if (argc >= 2) {
        snprintf(gltf_filename, sizeof(gltf_filename), "data/assets/%s.glb", argv[1]);
    }

    if (!init_meshes_from_gltf(gltf_filename)) {
        ERR("init_meshes_from_gltf failed");
        exit(1);
    }

    bool should_quit = false;
        for (;;) {
            for (SDL_Event e; SDL_PollEvent(&e);) {
            if ((e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && e.window.windowID == SDL_GetWindowID(state.window)) ||
                (e.type == SDL_EVENT_QUIT))
            {
                should_quit = true;
            }

            if (e.type == SDL_EVENT_KEY_DOWN && e.key.scancode == SDL_SCANCODE_ESCAPE) {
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

        int w, h;
        SDL_GetWindowSizeInPixels(state.window, &w, &h);

        state.proj_matrix = mat4_perspective(deg_to_rad(45.0f), (float)w / (float)h, 0.1f);
        state.view_matrix = mat4_look_at(
            vec3(0.0f, -3.0f, 6.0f), // eye
            vec3(0.0f,  1.0f, 0.0f), // center
            vec3(0.0f,  0.0f, 1.0f)  // up
        );

        vk_draw_geometry();

        vk_end_frame();
    }

    pipelines_shutdown();
    meshes_shutdown();

    vk_shutdown();

    SDL_DestroyWindow(state.window);
    SDL_Quit();

    return 0;
}

// =====================================
// String functions
// =====================================

static String string_from_cstr(const char* cstr)
{
    size_t len = strlen(cstr);
    return string_from_buff(cstr, len);
}

static String string_from_buff(const char* buff, size_t len)
{
    return (String){ .ptr = (char*)buff, .len = len };
}

static String string_substring(String str, size_t start, size_t len)
{
    ASSERT(start + len <= str.len);
    return (String){ .ptr = str.ptr + start, .len = len };
}

static String string_from_range(const char* start, const char* end)
{
    ASSERT(end >= start);
    return (String){ .ptr = (char*)start, .len = (size_t)(end - start) };
}

static bool string_eql(String a, String b)
{
    if (a.len != b.len) {
        return false;
    }
    return memcmp(a.ptr, b.ptr, a.len) == 0;
}

static int string_cmp(String a, String b)
{
    size_t min_len = MIN(a.len, b.len);
    int cmp = memcmp(a.ptr, b.ptr, min_len);
    if (cmp != 0) {
        return cmp;
    }
    if (a.len < b.len) { return -1; }
    if (a.len > b.len) { return  1; }
    return 0;
}

// =====================================
// Math functions
// =====================================

static float deg_to_rad(float degrees)
{
    return degrees * (3.14159265358979323846f / 180.0f);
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

static Quat quat(float x, float y, float z, float w)
{
    return (Quat){ .x = x, .y = y, .z = z, .w = w };
}

static float vec2_length(Vec2 v)
{
    return sqrtf(v.x * v.x + v.y * v.y);
}

static float vec3_length(Vec3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

static float vec4_length(Vec4 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

static float vec3_dot(Vec3 a, Vec3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static Vec3 vec3_cross(Vec3 a, Vec3 b)
{
    return vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

static Vec3 vec3_normalize(Vec3 v)
{
    float len = vec3_length(v);
    if (fabsf(len) < 1e-8f) {
        return vec3(0.0f, 0.0f, 0.0f);
    }
    return vec3(v.x / len, v.y / len, v.z / len);
}

static Vec3 vec3_add(Vec3 a, Vec3 b)
{
    return vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static Vec3 vec3_sub(Vec3 a, Vec3 b)
{
    return vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static Vec3 vec3_mul(Vec3 v, float s)
{
    return vec3(v.x * s, v.y * s, v.z * s);
}

static Vec3 vec3_div(Vec3 v, float s)
{
    return vec3(v.x / s, v.y / s, v.z / s);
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

static Mat4 mat4_identity(void)
{
    Mat4 m = { 0 };
    m.m00 = 1.0f; m.m11 = 1.0f; m.m22 = 1.0f; m.m33 = 1.0f;
    return m;
}

static Mat4 mat4_perspective(float fov_y_radians, float aspect, float z_near)
{
    float f = 1.0f / tanf(fov_y_radians * 0.5f);
    float a = aspect;
    float n = z_near;

    return (Mat4){
        .i = vec4(f / a, 0.0f, 0.0f, 0.0f),
        .j = vec4(0.0f, f, 0.0f, 0.0f),
        .k = vec4(0.0f, 0.0f, 0.0f, -1.0f),
        .t = vec4(0.0f, 0.0f, n, 0.0f),
    };
}

static Mat4 mat4_look_at(Vec3 eye, Vec3 center, Vec3 up)
{
    Vec3 f = vec3_normalize(vec3_sub(eye, center));
    Vec3 r = vec3_normalize(vec3_cross(up, f));
    Vec3 u = vec3_cross(f, r);
    Vec3 t = vec3(
        -vec3_dot(r, eye),
        -vec3_dot(u, eye),
        -vec3_dot(f, eye)
    );

    return (Mat4){
        .i = vec4(r.x, u.x, f.x, 0.0f),
        .j = vec4(r.y, u.y, f.y, 0.0f),
        .k = vec4(r.z, u.z, f.z, 0.0f),
        .t = vec4(t.x, t.y, t.z, 1.0f),
    };
}

static Mat4 mat4_from_quat(Quat q)
{
    return mat4_from_trs(vec3(0.0f, 0.0f, 0.0f), q, vec3(1.0f, 1.0f, 1.0f));
}

static Mat4 mat4_from_trs(Vec3 translation, Quat rotation, Vec3 scale)
{
    Quat q = quat_normalize(rotation);
    float xx = q.x * q.x;
    float yy = q.y * q.y;
    float zz = q.z * q.z;
    float xy = q.x * q.y;
    float xz = q.x * q.z;
    float yz = q.y * q.z;
    float wx = q.w * q.x;
    float wy = q.w * q.y;
    float wz = q.w * q.z;

    // Column major right-hand matrix
    float r00 = 1.0f - 2.0f * (yy + zz);
    float r01 = 2.0f * (xy + wz);
    float r02 = 2.0f * (xz - wy);
    float r10 = 2.0f * (xy - wz);
    float r11 = 1.0f - 2.0f * (xx + zz);
    float r12 = 2.0f * (yz + wx);
    float r20 = 2.0f * (xz + wy);
    float r21 = 2.0f * (yz - wx);
    float r22 = 1.0f - 2.0f * (xx + yy);

    return (Mat4){
        .i = vec4(r00 * scale.x, r10 * scale.x, r20 * scale.x, 0.0f),
        .j = vec4(r01 * scale.y, r11 * scale.y, r21 * scale.y, 0.0f),
        .k = vec4(r02 * scale.z, r12 * scale.z, r22 * scale.z, 0.0f),
        .t = vec4(translation.x, translation.y, translation.z, 1.0f),
    };
}

static Mat4 mat4_mul_mat4(const Mat4 *a, const Mat4 *b)
{
    Mat4 r = { 0 };
    r.i = mat4_mul(a, b->i);
    r.j = mat4_mul(a, b->j);
    r.k = mat4_mul(a, b->k);
    r.t = mat4_mul(a, b->t);
    return r;
}

static Vec4 mat4_mul_vec4(const Mat4 *m, Vec4 v)
{
    return vec4(
        m->i.x * v.x + m->j.x * v.y + m->k.x * v.z + m->t.x * v.w,
        m->i.y * v.x + m->j.y * v.y + m->k.y * v.z + m->t.y * v.w,
        m->i.z * v.x + m->j.z * v.y + m->k.z * v.z + m->t.z * v.w,
        m->i.w * v.x + m->j.w * v.y + m->k.w * v.z + m->t.w * v.w);
}

static Mat4 mat4_transpose(const Mat4 *m)
{
    return (Mat4){
        .i = vec4(m->i.x, m->j.x, m->k.x, m->t.x),
        .j = vec4(m->i.y, m->j.y, m->k.y, m->t.y),
        .k = vec4(m->i.z, m->j.z, m->k.z, m->t.z),
        .t = vec4(m->i.w, m->j.w, m->k.w, m->t.w),
    };
}

static Mat4 mat4_invert_affine(const Mat4 *m)
{
    Mat4 r = { 0 };
    // Invert rotation/scale part (upper-left 3x3)
    Mat4 rot_scale = {
        .i = vec4(m->i.x, m->i.y, m->i.z, 0.0f),
        .j = vec4(m->j.x, m->j.y, m->j.z, 0.0f),
        .k = vec4(m->k.x, m->k.y, m->k.z, 0.0f),
        .t = vec4(0.0f, 0.0f, 0.0f, 1.0f),
    };
    rot_scale = mat4_transpose(&rot_scale); // Assuming orthogonal matrix (no scaling)
    // Invert translation
    r.t = vec4(
        -(rot_scale.i.x * m->t.x + rot_scale.j.x * m->t.y + rot_scale.k.x * m->t.z),
        -(rot_scale.i.y * m->t.x + rot_scale.j.y * m->t.y + rot_scale.k.y * m->t.z),
        -(rot_scale.i.z * m->t.x + rot_scale.j.z * m->t.y + rot_scale.k.z * m->t.z),
        1.0f);
    r.i = rot_scale.i;
    r.j = rot_scale.j;
    r.k = rot_scale.k;
    return r;
}

static Mat4 mat4_invert(const Mat4 *m)
{
    // Extract matrix elements for readability
    float m00 = m->i.x, m01 = m->j.x, m02 = m->k.x, m03 = m->t.x;
    float m10 = m->i.y, m11 = m->j.y, m12 = m->k.y, m13 = m->t.y;
    float m20 = m->i.z, m21 = m->j.z, m22 = m->k.z, m23 = m->t.z;
    float m30 = m->i.w, m31 = m->j.w, m32 = m->k.w, m33 = m->t.w;

    // Pre-compute common 2x2 determinants to reduce operations
    float s0 = m00 * m11 - m10 * m01;
    float s1 = m00 * m12 - m10 * m02;
    float s2 = m00 * m13 - m10 * m03;
    float s3 = m01 * m12 - m11 * m02;
    float s4 = m01 * m13 - m11 * m03;
    float s5 = m02 * m13 - m12 * m03;

    float c0 = m20 * m31 - m30 * m21;
    float c1 = m20 * m32 - m30 * m22;
    float c2 = m20 * m33 - m30 * m23;
    float c3 = m21 * m32 - m31 * m22;
    float c4 = m21 * m33 - m31 * m23;
    float c5 = m22 * m33 - m32 * m23;

    // Compute determinant
    float det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;

    // Check for singularity with appropriate epsilon
    if (fabsf(det) < 1e-8f) {
        return mat4_identity(); // Singular matrix
    }

    float inv_det = 1.0f / det;

    // Compute adjugate matrix and multiply by inverse determinant
    Mat4 r;
    r.i.x = ( m11 * c5 - m12 * c4 + m13 * c3) * inv_det;
    r.i.y = (-m10 * c5 + m12 * c2 - m13 * c1) * inv_det;
    r.i.z = ( m10 * c4 - m11 * c2 + m13 * c0) * inv_det;
    r.i.w = (-m10 * c3 + m11 * c1 - m12 * c0) * inv_det;

    r.j.x = (-m01 * c5 + m02 * c4 - m03 * c3) * inv_det;
    r.j.y = ( m00 * c5 - m02 * c2 + m03 * c1) * inv_det;
    r.j.z = (-m00 * c4 + m01 * c2 - m03 * c0) * inv_det;
    r.j.w = ( m00 * c3 - m01 * c1 + m02 * c0) * inv_det;

    r.k.x = ( m31 * s5 - m32 * s4 + m33 * s3) * inv_det;
    r.k.y = (-m30 * s5 + m32 * s2 - m33 * s1) * inv_det;
    r.k.z = ( m30 * s4 - m31 * s2 + m33 * s0) * inv_det;
    r.k.w = (-m30 * s3 + m31 * s1 - m32 * s0) * inv_det;

    r.t.x = (-m21 * s5 + m22 * s4 - m23 * s3) * inv_det;
    r.t.y = ( m20 * s5 - m22 * s2 + m23 * s1) * inv_det;
    r.t.z = (-m20 * s4 + m21 * s2 - m23 * s0) * inv_det;
    r.t.w = ( m20 * s3 - m21 * s1 + m22 * s0) * inv_det;

    return r;
}

static Quat quat_identity(void)
{
    return quat(0.0f, 0.0f, 0.0f, 1.0f);
}

static Quat quat_normalize(Quat q)
{
    float len = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (len < 1e-8f) {
        return quat_identity();
    }
    return quat(q.x / len, q.y / len, q.z / len, q.w / len);
}

static Quat quat_from_axis_angle(Vec3 axis, float angle_radians)
{
    Vec3 norm_axis = vec3_normalize(axis);
    float half_angle = angle_radians * 0.5f;
    float s = sinf(half_angle);
    Quat res = quat(
        norm_axis.x * s,
        norm_axis.y * s,
        norm_axis.z * s,
        cosf(half_angle));
    return quat_normalize(res);
}

// Global functions
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = NULL;

PFN_vkCreateInstance                       vkCreateInstance                       = NULL;
PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties = NULL;
PFN_vkEnumerateInstanceLayerProperties     vkEnumerateInstanceLayerProperties     = NULL;
#if defined(VK_VERSION_1_1)
PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = NULL;
#endif /* defined(VK_VERSION_1_1) */

// Instance functions
PFN_vkCreateDevice                                 vkCreateDevice                                 = NULL;
PFN_vkDestroyInstance                              vkDestroyInstance                              = NULL;
PFN_vkEnumerateDeviceExtensionProperties           vkEnumerateDeviceExtensionProperties           = NULL;
PFN_vkEnumerateDeviceLayerProperties               vkEnumerateDeviceLayerProperties               = NULL;
PFN_vkEnumeratePhysicalDevices                     vkEnumeratePhysicalDevices                     = NULL;
PFN_vkGetDeviceProcAddr                            vkGetDeviceProcAddr                            = NULL;
PFN_vkGetPhysicalDeviceFeatures                    vkGetPhysicalDeviceFeatures                    = NULL;
PFN_vkGetPhysicalDeviceFormatProperties            vkGetPhysicalDeviceFormatProperties            = NULL;
PFN_vkGetPhysicalDeviceImageFormatProperties       vkGetPhysicalDeviceImageFormatProperties       = NULL;
PFN_vkGetPhysicalDeviceMemoryProperties            vkGetPhysicalDeviceMemoryProperties            = NULL;
PFN_vkGetPhysicalDeviceProperties                  vkGetPhysicalDeviceProperties                  = NULL;
PFN_vkGetPhysicalDeviceQueueFamilyProperties       vkGetPhysicalDeviceQueueFamilyProperties       = NULL;
PFN_vkGetPhysicalDeviceSparseImageFormatProperties vkGetPhysicalDeviceSparseImageFormatProperties = NULL;
#if defined(VK_VERSION_1_1)
PFN_vkEnumeratePhysicalDeviceGroups                 vkEnumeratePhysicalDeviceGroups                 = NULL;
PFN_vkGetPhysicalDeviceExternalBufferProperties     vkGetPhysicalDeviceExternalBufferProperties     = NULL;
PFN_vkGetPhysicalDeviceExternalFenceProperties      vkGetPhysicalDeviceExternalFenceProperties      = NULL;
PFN_vkGetPhysicalDeviceExternalSemaphoreProperties  vkGetPhysicalDeviceExternalSemaphoreProperties  = NULL;
PFN_vkGetPhysicalDeviceFeatures2                    vkGetPhysicalDeviceFeatures2                    = NULL;
PFN_vkGetPhysicalDeviceFormatProperties2            vkGetPhysicalDeviceFormatProperties2            = NULL;
PFN_vkGetPhysicalDeviceImageFormatProperties2       vkGetPhysicalDeviceImageFormatProperties2       = NULL;
PFN_vkGetPhysicalDeviceMemoryProperties2            vkGetPhysicalDeviceMemoryProperties2            = NULL;
PFN_vkGetPhysicalDeviceProperties2                  vkGetPhysicalDeviceProperties2                  = NULL;
PFN_vkGetPhysicalDeviceQueueFamilyProperties2       vkGetPhysicalDeviceQueueFamilyProperties2       = NULL;
PFN_vkGetPhysicalDeviceSparseImageFormatProperties2 vkGetPhysicalDeviceSparseImageFormatProperties2 = NULL;
#endif /* defined(VK_VERSION_1_1) */
#if defined(VK_VERSION_1_3)
PFN_vkGetPhysicalDeviceToolProperties vkGetPhysicalDeviceToolProperties = NULL;
#endif /* defined(VK_VERSION_1_3) */
#if defined(VK_ARM_data_graph)
PFN_vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM = NULL;
PFN_vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM                 vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM                 = NULL;
#endif /* defined(VK_ARM_data_graph) */
#if defined(VK_ARM_performance_counters_by_region)
PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceCountersByRegionARM vkEnumeratePhysicalDeviceQueueFamilyPerformanceCountersByRegionARM = NULL;
#endif /* defined(VK_ARM_performance_counters_by_region) */
#if defined(VK_ARM_tensors)
PFN_vkGetPhysicalDeviceExternalTensorPropertiesARM vkGetPhysicalDeviceExternalTensorPropertiesARM = NULL;
#endif /* defined(VK_ARM_tensors) */
#if defined(VK_EXT_acquire_drm_display)
PFN_vkAcquireDrmDisplayEXT vkAcquireDrmDisplayEXT = NULL;
PFN_vkGetDrmDisplayEXT     vkGetDrmDisplayEXT     = NULL;
#endif /* defined(VK_EXT_acquire_drm_display) */
#if defined(VK_EXT_acquire_xlib_display)
PFN_vkAcquireXlibDisplayEXT    vkAcquireXlibDisplayEXT    = NULL;
PFN_vkGetRandROutputDisplayEXT vkGetRandROutputDisplayEXT = NULL;
#endif /* defined(VK_EXT_acquire_xlib_display) */
#if defined(VK_EXT_calibrated_timestamps)
PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT vkGetPhysicalDeviceCalibrateableTimeDomainsEXT = NULL;
#endif /* defined(VK_EXT_calibrated_timestamps) */
#if defined(VK_EXT_debug_report)
PFN_vkCreateDebugReportCallbackEXT  vkCreateDebugReportCallbackEXT  = NULL;
PFN_vkDebugReportMessageEXT         vkDebugReportMessageEXT         = NULL;
PFN_vkDestroyDebugReportCallbackEXT vkDestroyDebugReportCallbackEXT = NULL;
#endif /* defined(VK_EXT_debug_report) */
#if defined(VK_EXT_debug_utils)
PFN_vkCmdBeginDebugUtilsLabelEXT    vkCmdBeginDebugUtilsLabelEXT    = NULL;
PFN_vkCmdEndDebugUtilsLabelEXT      vkCmdEndDebugUtilsLabelEXT      = NULL;
PFN_vkCmdInsertDebugUtilsLabelEXT   vkCmdInsertDebugUtilsLabelEXT   = NULL;
PFN_vkCreateDebugUtilsMessengerEXT  vkCreateDebugUtilsMessengerEXT  = NULL;
PFN_vkDestroyDebugUtilsMessengerEXT vkDestroyDebugUtilsMessengerEXT = NULL;
PFN_vkQueueBeginDebugUtilsLabelEXT  vkQueueBeginDebugUtilsLabelEXT  = NULL;
PFN_vkQueueEndDebugUtilsLabelEXT    vkQueueEndDebugUtilsLabelEXT    = NULL;
PFN_vkQueueInsertDebugUtilsLabelEXT vkQueueInsertDebugUtilsLabelEXT = NULL;
PFN_vkSetDebugUtilsObjectNameEXT    vkSetDebugUtilsObjectNameEXT    = NULL;
PFN_vkSetDebugUtilsObjectTagEXT     vkSetDebugUtilsObjectTagEXT     = NULL;
PFN_vkSubmitDebugUtilsMessageEXT    vkSubmitDebugUtilsMessageEXT    = NULL;
#endif /* defined(VK_EXT_debug_utils) */
#if defined(VK_EXT_direct_mode_display)
PFN_vkReleaseDisplayEXT vkReleaseDisplayEXT = NULL;
#endif /* defined(VK_EXT_direct_mode_display) */
#if defined(VK_EXT_directfb_surface)
PFN_vkCreateDirectFBSurfaceEXT vkCreateDirectFBSurfaceEXT                                               = NULL;
PFN_vkGetPhysicalDeviceDirectFBPresentationSupportEXT vkGetPhysicalDeviceDirectFBPresentationSupportEXT = NULL;
#endif /* defined(VK_EXT_directfb_surface) */
#if defined(VK_EXT_display_surface_counter)
PFN_vkGetPhysicalDeviceSurfaceCapabilities2EXT vkGetPhysicalDeviceSurfaceCapabilities2EXT = NULL;
#endif /* defined(VK_EXT_display_surface_counter) */
#if defined(VK_EXT_full_screen_exclusive)
PFN_vkGetPhysicalDeviceSurfacePresentModes2EXT vkGetPhysicalDeviceSurfacePresentModes2EXT = NULL;
#endif /* defined(VK_EXT_full_screen_exclusive) */
#if defined(VK_EXT_headless_surface)
PFN_vkCreateHeadlessSurfaceEXT vkCreateHeadlessSurfaceEXT = NULL;
#endif /* defined(VK_EXT_headless_surface) */
#if defined(VK_EXT_metal_surface)
PFN_vkCreateMetalSurfaceEXT vkCreateMetalSurfaceEXT = NULL;
#endif /* defined(VK_EXT_metal_surface) */
#if defined(VK_EXT_sample_locations)
PFN_vkGetPhysicalDeviceMultisamplePropertiesEXT vkGetPhysicalDeviceMultisamplePropertiesEXT = NULL;
#endif /* defined(VK_EXT_sample_locations) */
#if defined(VK_EXT_tooling_info)
PFN_vkGetPhysicalDeviceToolPropertiesEXT vkGetPhysicalDeviceToolPropertiesEXT = NULL;
#endif /* defined(VK_EXT_tooling_info) */
#if defined(VK_FUCHSIA_imagepipe_surface)
PFN_vkCreateImagePipeSurfaceFUCHSIA vkCreateImagePipeSurfaceFUCHSIA = NULL;
#endif /* defined(VK_FUCHSIA_imagepipe_surface) */
#if defined(VK_GGP_stream_descriptor_surface)
PFN_vkCreateStreamDescriptorSurfaceGGP vkCreateStreamDescriptorSurfaceGGP = NULL;
#endif /* defined(VK_GGP_stream_descriptor_surface) */
#if defined(VK_KHR_android_surface)
PFN_vkCreateAndroidSurfaceKHR vkCreateAndroidSurfaceKHR = NULL;
#endif /* defined(VK_KHR_android_surface) */
#if defined(VK_KHR_calibrated_timestamps)
PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR vkGetPhysicalDeviceCalibrateableTimeDomainsKHR = NULL;
#endif /* defined(VK_KHR_calibrated_timestamps) */
#if defined(VK_KHR_cooperative_matrix)
PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = NULL;
#endif /* defined(VK_KHR_cooperative_matrix) */
#if defined(VK_KHR_device_group_creation)
PFN_vkEnumeratePhysicalDeviceGroupsKHR vkEnumeratePhysicalDeviceGroupsKHR = NULL;
#endif /* defined(VK_KHR_device_group_creation) */
#if defined(VK_KHR_display)
PFN_vkCreateDisplayModeKHR                       vkCreateDisplayModeKHR                       = NULL;
PFN_vkCreateDisplayPlaneSurfaceKHR               vkCreateDisplayPlaneSurfaceKHR               = NULL;
PFN_vkGetDisplayModePropertiesKHR                vkGetDisplayModePropertiesKHR                = NULL;
PFN_vkGetDisplayPlaneCapabilitiesKHR             vkGetDisplayPlaneCapabilitiesKHR             = NULL;
PFN_vkGetDisplayPlaneSupportedDisplaysKHR        vkGetDisplayPlaneSupportedDisplaysKHR        = NULL;
PFN_vkGetPhysicalDeviceDisplayPlanePropertiesKHR vkGetPhysicalDeviceDisplayPlanePropertiesKHR = NULL;
PFN_vkGetPhysicalDeviceDisplayPropertiesKHR      vkGetPhysicalDeviceDisplayPropertiesKHR      = NULL;
#endif /* defined(VK_KHR_display) */
#if defined(VK_KHR_external_fence_capabilities)
PFN_vkGetPhysicalDeviceExternalFencePropertiesKHR vkGetPhysicalDeviceExternalFencePropertiesKHR = NULL;
#endif /* defined(VK_KHR_external_fence_capabilities) */
#if defined(VK_KHR_external_memory_capabilities)
PFN_vkGetPhysicalDeviceExternalBufferPropertiesKHR vkGetPhysicalDeviceExternalBufferPropertiesKHR = NULL;
#endif /* defined(VK_KHR_external_memory_capabilities) */
#if defined(VK_KHR_external_semaphore_capabilities)
PFN_vkGetPhysicalDeviceExternalSemaphorePropertiesKHR vkGetPhysicalDeviceExternalSemaphorePropertiesKHR = NULL;
#endif /* defined(VK_KHR_external_semaphore_capabilities) */
#if defined(VK_KHR_fragment_shading_rate)
PFN_vkGetPhysicalDeviceFragmentShadingRatesKHR vkGetPhysicalDeviceFragmentShadingRatesKHR = NULL;
#endif /* defined(VK_KHR_fragment_shading_rate) */
#if defined(VK_KHR_get_display_properties2)
PFN_vkGetDisplayModeProperties2KHR                vkGetDisplayModeProperties2KHR                = NULL;
PFN_vkGetDisplayPlaneCapabilities2KHR             vkGetDisplayPlaneCapabilities2KHR             = NULL;
PFN_vkGetPhysicalDeviceDisplayPlaneProperties2KHR vkGetPhysicalDeviceDisplayPlaneProperties2KHR = NULL;
PFN_vkGetPhysicalDeviceDisplayProperties2KHR      vkGetPhysicalDeviceDisplayProperties2KHR      = NULL;
#endif /* defined(VK_KHR_get_display_properties2) */
#if defined(VK_KHR_get_physical_device_properties2)
PFN_vkGetPhysicalDeviceFeatures2KHR                    vkGetPhysicalDeviceFeatures2KHR                    = NULL;
PFN_vkGetPhysicalDeviceFormatProperties2KHR            vkGetPhysicalDeviceFormatProperties2KHR            = NULL;
PFN_vkGetPhysicalDeviceImageFormatProperties2KHR       vkGetPhysicalDeviceImageFormatProperties2KHR       = NULL;
PFN_vkGetPhysicalDeviceMemoryProperties2KHR            vkGetPhysicalDeviceMemoryProperties2KHR            = NULL;
PFN_vkGetPhysicalDeviceProperties2KHR                  vkGetPhysicalDeviceProperties2KHR                  = NULL;
PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR       vkGetPhysicalDeviceQueueFamilyProperties2KHR       = NULL;
PFN_vkGetPhysicalDeviceSparseImageFormatProperties2KHR vkGetPhysicalDeviceSparseImageFormatProperties2KHR = NULL;
#endif /* defined(VK_KHR_get_physical_device_properties2) */
#if defined(VK_KHR_get_surface_capabilities2)
PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR vkGetPhysicalDeviceSurfaceCapabilities2KHR = NULL;
PFN_vkGetPhysicalDeviceSurfaceFormats2KHR      vkGetPhysicalDeviceSurfaceFormats2KHR      = NULL;
#endif /* defined(VK_KHR_get_surface_capabilities2) */
#if defined(VK_KHR_performance_query)
PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR = NULL;
PFN_vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR         vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR         = NULL;
#endif /* defined(VK_KHR_performance_query) */
#if defined(VK_KHR_surface)
PFN_vkDestroySurfaceKHR                       vkDestroySurfaceKHR                       = NULL;
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR vkGetPhysicalDeviceSurfaceCapabilitiesKHR = NULL;
PFN_vkGetPhysicalDeviceSurfaceFormatsKHR      vkGetPhysicalDeviceSurfaceFormatsKHR      = NULL;
PFN_vkGetPhysicalDeviceSurfacePresentModesKHR vkGetPhysicalDeviceSurfacePresentModesKHR = NULL;
PFN_vkGetPhysicalDeviceSurfaceSupportKHR      vkGetPhysicalDeviceSurfaceSupportKHR      = NULL;
#endif /* defined(VK_KHR_surface) */
#if defined(VK_KHR_video_encode_queue)
PFN_vkGetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR vkGetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR = NULL;
#endif /* defined(VK_KHR_video_encode_queue) */
#if defined(VK_KHR_video_queue)
PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR     vkGetPhysicalDeviceVideoCapabilitiesKHR     = NULL;
PFN_vkGetPhysicalDeviceVideoFormatPropertiesKHR vkGetPhysicalDeviceVideoFormatPropertiesKHR = NULL;
#endif /* defined(VK_KHR_video_queue) */
#if defined(VK_KHR_wayland_surface)
PFN_vkCreateWaylandSurfaceKHR                        vkCreateWaylandSurfaceKHR                        = NULL;
PFN_vkGetPhysicalDeviceWaylandPresentationSupportKHR vkGetPhysicalDeviceWaylandPresentationSupportKHR = NULL;
#endif /* defined(VK_KHR_wayland_surface) */
#if defined(VK_KHR_win32_surface)
PFN_vkCreateWin32SurfaceKHR                        vkCreateWin32SurfaceKHR                        = NULL;
PFN_vkGetPhysicalDeviceWin32PresentationSupportKHR vkGetPhysicalDeviceWin32PresentationSupportKHR = NULL;
#endif /* defined(VK_KHR_win32_surface) */
#if defined(VK_KHR_xcb_surface)
PFN_vkCreateXcbSurfaceKHR                        vkCreateXcbSurfaceKHR                        = NULL;
PFN_vkGetPhysicalDeviceXcbPresentationSupportKHR vkGetPhysicalDeviceXcbPresentationSupportKHR = NULL;
#endif /* defined(VK_KHR_xcb_surface) */
#if defined(VK_KHR_xlib_surface)
PFN_vkCreateXlibSurfaceKHR                        vkCreateXlibSurfaceKHR                        = NULL;
PFN_vkGetPhysicalDeviceXlibPresentationSupportKHR vkGetPhysicalDeviceXlibPresentationSupportKHR = NULL;
#endif /* defined(VK_KHR_xlib_surface) */
#if defined(VK_MVK_ios_surface)
PFN_vkCreateIOSSurfaceMVK vkCreateIOSSurfaceMVK = NULL;
#endif /* defined(VK_MVK_ios_surface) */
#if defined(VK_MVK_macos_surface)
PFN_vkCreateMacOSSurfaceMVK vkCreateMacOSSurfaceMVK = NULL;
#endif /* defined(VK_MVK_macos_surface) */
#if defined(VK_NN_vi_surface)
PFN_vkCreateViSurfaceNN vkCreateViSurfaceNN = NULL;
#endif /* defined(VK_NN_vi_surface) */
#if defined(VK_NV_acquire_winrt_display)
PFN_vkAcquireWinrtDisplayNV vkAcquireWinrtDisplayNV = NULL;
PFN_vkGetWinrtDisplayNV     vkGetWinrtDisplayNV     = NULL;
#endif /* defined(VK_NV_acquire_winrt_display) */
#if defined(VK_NV_cooperative_matrix)
PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV vkGetPhysicalDeviceCooperativeMatrixPropertiesNV = NULL;
#endif /* defined(VK_NV_cooperative_matrix) */
#if defined(VK_NV_cooperative_matrix2)
PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV = NULL;
#endif /* defined(VK_NV_cooperative_matrix2) */
#if defined(VK_NV_cooperative_vector)
PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV vkGetPhysicalDeviceCooperativeVectorPropertiesNV = NULL;
#endif /* defined(VK_NV_cooperative_vector) */
#if defined(VK_NV_coverage_reduction_mode)
PFN_vkGetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV vkGetPhysicalDeviceSupportedFramebufferMixedSamplesCombinationsNV = NULL;
#endif /* defined(VK_NV_coverage_reduction_mode) */
#if defined(VK_NV_external_memory_capabilities)
PFN_vkGetPhysicalDeviceExternalImageFormatPropertiesNV vkGetPhysicalDeviceExternalImageFormatPropertiesNV = NULL;
#endif /* defined(VK_NV_external_memory_capabilities) */
#if defined(VK_NV_optical_flow)
PFN_vkGetPhysicalDeviceOpticalFlowImageFormatsNV vkGetPhysicalDeviceOpticalFlowImageFormatsNV = NULL;
#endif /* defined(VK_NV_optical_flow) */
#if defined(VK_OHOS_surface)
PFN_vkCreateSurfaceOHOS vkCreateSurfaceOHOS = NULL;
#endif /* defined(VK_OHOS_surface) */
#if defined(VK_QNX_screen_surface)
PFN_vkCreateScreenSurfaceQNX                        vkCreateScreenSurfaceQNX                        = NULL;
PFN_vkGetPhysicalDeviceScreenPresentationSupportQNX vkGetPhysicalDeviceScreenPresentationSupportQNX = NULL;
#endif /* defined(VK_QNX_screen_surface) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
PFN_vkGetPhysicalDevicePresentRectanglesKHR vkGetPhysicalDevicePresentRectanglesKHR = NULL;
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */

// Device functions
PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = NULL;
PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = NULL;
PFN_vkAllocateMemory vkAllocateMemory = NULL;
PFN_vkBeginCommandBuffer vkBeginCommandBuffer = NULL;
PFN_vkBindBufferMemory vkBindBufferMemory = NULL;
PFN_vkBindImageMemory vkBindImageMemory = NULL;
PFN_vkCmdBeginQuery vkCmdBeginQuery = NULL;
PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass = NULL;
PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = NULL;
PFN_vkCmdBindIndexBuffer vkCmdBindIndexBuffer = NULL;
PFN_vkCmdBindPipeline vkCmdBindPipeline = NULL;
PFN_vkCmdBindVertexBuffers vkCmdBindVertexBuffers = NULL;
PFN_vkCmdBlitImage vkCmdBlitImage = NULL;
PFN_vkCmdClearAttachments vkCmdClearAttachments = NULL;
PFN_vkCmdClearColorImage vkCmdClearColorImage = NULL;
PFN_vkCmdClearDepthStencilImage vkCmdClearDepthStencilImage = NULL;
PFN_vkCmdCopyBuffer vkCmdCopyBuffer = NULL;
PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage = NULL;
PFN_vkCmdCopyImage vkCmdCopyImage = NULL;
PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer = NULL;
PFN_vkCmdCopyQueryPoolResults vkCmdCopyQueryPoolResults = NULL;
PFN_vkCmdDispatch vkCmdDispatch = NULL;
PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect = NULL;
PFN_vkCmdDraw vkCmdDraw = NULL;
PFN_vkCmdDrawIndexed vkCmdDrawIndexed = NULL;
PFN_vkCmdDrawIndexedIndirect vkCmdDrawIndexedIndirect = NULL;
PFN_vkCmdDrawIndirect vkCmdDrawIndirect = NULL;
PFN_vkCmdEndQuery vkCmdEndQuery = NULL;
PFN_vkCmdEndRenderPass vkCmdEndRenderPass = NULL;
PFN_vkCmdExecuteCommands vkCmdExecuteCommands = NULL;
PFN_vkCmdFillBuffer vkCmdFillBuffer = NULL;
PFN_vkCmdNextSubpass vkCmdNextSubpass = NULL;
PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = NULL;
PFN_vkCmdPushConstants vkCmdPushConstants = NULL;
PFN_vkCmdResetEvent vkCmdResetEvent = NULL;
PFN_vkCmdResetQueryPool vkCmdResetQueryPool = NULL;
PFN_vkCmdResolveImage vkCmdResolveImage = NULL;
PFN_vkCmdSetBlendConstants vkCmdSetBlendConstants = NULL;
PFN_vkCmdSetDepthBias vkCmdSetDepthBias = NULL;
PFN_vkCmdSetDepthBounds vkCmdSetDepthBounds = NULL;
PFN_vkCmdSetEvent vkCmdSetEvent = NULL;
PFN_vkCmdSetLineWidth vkCmdSetLineWidth = NULL;
PFN_vkCmdSetScissor vkCmdSetScissor = NULL;
PFN_vkCmdSetStencilCompareMask vkCmdSetStencilCompareMask = NULL;
PFN_vkCmdSetStencilReference vkCmdSetStencilReference = NULL;
PFN_vkCmdSetStencilWriteMask vkCmdSetStencilWriteMask = NULL;
PFN_vkCmdSetViewport vkCmdSetViewport = NULL;
PFN_vkCmdUpdateBuffer vkCmdUpdateBuffer = NULL;
PFN_vkCmdWaitEvents vkCmdWaitEvents = NULL;
PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = NULL;
PFN_vkCreateBuffer vkCreateBuffer = NULL;
PFN_vkCreateBufferView vkCreateBufferView = NULL;
PFN_vkCreateCommandPool vkCreateCommandPool = NULL;
PFN_vkCreateComputePipelines vkCreateComputePipelines = NULL;
PFN_vkCreateDescriptorPool vkCreateDescriptorPool = NULL;
PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = NULL;
PFN_vkCreateEvent vkCreateEvent = NULL;
PFN_vkCreateFence vkCreateFence = NULL;
PFN_vkCreateFramebuffer vkCreateFramebuffer = NULL;
PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines = NULL;
PFN_vkCreateImage vkCreateImage = NULL;
PFN_vkCreateImageView vkCreateImageView = NULL;
PFN_vkCreatePipelineCache vkCreatePipelineCache = NULL;
PFN_vkCreatePipelineLayout vkCreatePipelineLayout = NULL;
PFN_vkCreateQueryPool vkCreateQueryPool = NULL;
PFN_vkCreateRenderPass vkCreateRenderPass = NULL;
PFN_vkCreateSampler vkCreateSampler = NULL;
PFN_vkCreateSemaphore vkCreateSemaphore = NULL;
PFN_vkCreateShaderModule vkCreateShaderModule = NULL;
PFN_vkDestroyBuffer vkDestroyBuffer = NULL;
PFN_vkDestroyBufferView vkDestroyBufferView = NULL;
PFN_vkDestroyCommandPool vkDestroyCommandPool = NULL;
PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = NULL;
PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = NULL;
PFN_vkDestroyDevice vkDestroyDevice = NULL;
PFN_vkDestroyEvent vkDestroyEvent = NULL;
PFN_vkDestroyFence vkDestroyFence = NULL;
PFN_vkDestroyFramebuffer vkDestroyFramebuffer = NULL;
PFN_vkDestroyImage vkDestroyImage = NULL;
PFN_vkDestroyImageView vkDestroyImageView = NULL;
PFN_vkDestroyPipeline vkDestroyPipeline = NULL;
PFN_vkDestroyPipelineCache vkDestroyPipelineCache = NULL;
PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = NULL;
PFN_vkDestroyQueryPool vkDestroyQueryPool = NULL;
PFN_vkDestroyRenderPass vkDestroyRenderPass = NULL;
PFN_vkDestroySampler vkDestroySampler = NULL;
PFN_vkDestroySemaphore vkDestroySemaphore = NULL;
PFN_vkDestroyShaderModule vkDestroyShaderModule = NULL;
PFN_vkDeviceWaitIdle vkDeviceWaitIdle = NULL;
PFN_vkEndCommandBuffer vkEndCommandBuffer = NULL;
PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges = NULL;
PFN_vkFreeCommandBuffers vkFreeCommandBuffers = NULL;
PFN_vkFreeDescriptorSets vkFreeDescriptorSets = NULL;
PFN_vkFreeMemory vkFreeMemory = NULL;
PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = NULL;
PFN_vkGetDeviceMemoryCommitment vkGetDeviceMemoryCommitment = NULL;
PFN_vkGetDeviceQueue vkGetDeviceQueue = NULL;
PFN_vkGetEventStatus vkGetEventStatus = NULL;
PFN_vkGetFenceStatus vkGetFenceStatus = NULL;
PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements = NULL;
PFN_vkGetImageSparseMemoryRequirements vkGetImageSparseMemoryRequirements = NULL;
PFN_vkGetImageSubresourceLayout vkGetImageSubresourceLayout = NULL;
PFN_vkGetPipelineCacheData vkGetPipelineCacheData = NULL;
PFN_vkGetQueryPoolResults vkGetQueryPoolResults = NULL;
PFN_vkGetRenderAreaGranularity vkGetRenderAreaGranularity = NULL;
PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges = NULL;
PFN_vkMapMemory vkMapMemory = NULL;
PFN_vkMergePipelineCaches vkMergePipelineCaches = NULL;
PFN_vkQueueBindSparse vkQueueBindSparse = NULL;
PFN_vkQueueSubmit vkQueueSubmit = NULL;
PFN_vkQueueWaitIdle vkQueueWaitIdle = NULL;
PFN_vkResetCommandBuffer vkResetCommandBuffer = NULL;
PFN_vkResetCommandPool vkResetCommandPool = NULL;
PFN_vkResetDescriptorPool vkResetDescriptorPool = NULL;
PFN_vkResetEvent vkResetEvent = NULL;
PFN_vkResetFences vkResetFences = NULL;
PFN_vkSetEvent vkSetEvent = NULL;
PFN_vkUnmapMemory vkUnmapMemory = NULL;
PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = NULL;
PFN_vkWaitForFences vkWaitForFences = NULL;
#if defined(VK_VERSION_1_1)
PFN_vkBindBufferMemory2 vkBindBufferMemory2 = NULL;
PFN_vkBindImageMemory2 vkBindImageMemory2 = NULL;
PFN_vkCmdDispatchBase vkCmdDispatchBase = NULL;
PFN_vkCmdSetDeviceMask vkCmdSetDeviceMask = NULL;
PFN_vkCreateDescriptorUpdateTemplate vkCreateDescriptorUpdateTemplate = NULL;
PFN_vkCreateSamplerYcbcrConversion vkCreateSamplerYcbcrConversion = NULL;
PFN_vkDestroyDescriptorUpdateTemplate vkDestroyDescriptorUpdateTemplate = NULL;
PFN_vkDestroySamplerYcbcrConversion vkDestroySamplerYcbcrConversion = NULL;
PFN_vkGetBufferMemoryRequirements2 vkGetBufferMemoryRequirements2 = NULL;
PFN_vkGetDescriptorSetLayoutSupport vkGetDescriptorSetLayoutSupport = NULL;
PFN_vkGetDeviceGroupPeerMemoryFeatures vkGetDeviceGroupPeerMemoryFeatures = NULL;
PFN_vkGetDeviceQueue2 vkGetDeviceQueue2 = NULL;
PFN_vkGetImageMemoryRequirements2 vkGetImageMemoryRequirements2 = NULL;
PFN_vkGetImageSparseMemoryRequirements2 vkGetImageSparseMemoryRequirements2 = NULL;
PFN_vkTrimCommandPool vkTrimCommandPool = NULL;
PFN_vkUpdateDescriptorSetWithTemplate vkUpdateDescriptorSetWithTemplate = NULL;
#endif /* defined(VK_VERSION_1_1) */
#if defined(VK_VERSION_1_2)
PFN_vkCmdBeginRenderPass2 vkCmdBeginRenderPass2 = NULL;
PFN_vkCmdDrawIndexedIndirectCount vkCmdDrawIndexedIndirectCount = NULL;
PFN_vkCmdDrawIndirectCount vkCmdDrawIndirectCount = NULL;
PFN_vkCmdEndRenderPass2 vkCmdEndRenderPass2 = NULL;
PFN_vkCmdNextSubpass2 vkCmdNextSubpass2 = NULL;
PFN_vkCreateRenderPass2 vkCreateRenderPass2 = NULL;
PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress = NULL;
PFN_vkGetBufferOpaqueCaptureAddress vkGetBufferOpaqueCaptureAddress = NULL;
PFN_vkGetDeviceMemoryOpaqueCaptureAddress vkGetDeviceMemoryOpaqueCaptureAddress = NULL;
PFN_vkGetSemaphoreCounterValue vkGetSemaphoreCounterValue = NULL;
PFN_vkResetQueryPool vkResetQueryPool = NULL;
PFN_vkSignalSemaphore vkSignalSemaphore = NULL;
PFN_vkWaitSemaphores vkWaitSemaphores = NULL;
#endif /* defined(VK_VERSION_1_2) */
#if defined(VK_VERSION_1_3)
PFN_vkCmdBeginRendering vkCmdBeginRendering = NULL;
PFN_vkCmdBindVertexBuffers2 vkCmdBindVertexBuffers2 = NULL;
PFN_vkCmdBlitImage2 vkCmdBlitImage2 = NULL;
PFN_vkCmdCopyBuffer2 vkCmdCopyBuffer2 = NULL;
PFN_vkCmdCopyBufferToImage2 vkCmdCopyBufferToImage2 = NULL;
PFN_vkCmdCopyImage2 vkCmdCopyImage2 = NULL;
PFN_vkCmdCopyImageToBuffer2 vkCmdCopyImageToBuffer2 = NULL;
PFN_vkCmdEndRendering vkCmdEndRendering = NULL;
PFN_vkCmdPipelineBarrier2 vkCmdPipelineBarrier2 = NULL;
PFN_vkCmdResetEvent2 vkCmdResetEvent2 = NULL;
PFN_vkCmdResolveImage2 vkCmdResolveImage2 = NULL;
PFN_vkCmdSetCullMode vkCmdSetCullMode = NULL;
PFN_vkCmdSetDepthBiasEnable vkCmdSetDepthBiasEnable = NULL;
PFN_vkCmdSetDepthBoundsTestEnable vkCmdSetDepthBoundsTestEnable = NULL;
PFN_vkCmdSetDepthCompareOp vkCmdSetDepthCompareOp = NULL;
PFN_vkCmdSetDepthTestEnable vkCmdSetDepthTestEnable = NULL;
PFN_vkCmdSetDepthWriteEnable vkCmdSetDepthWriteEnable = NULL;
PFN_vkCmdSetEvent2 vkCmdSetEvent2 = NULL;
PFN_vkCmdSetFrontFace vkCmdSetFrontFace = NULL;
PFN_vkCmdSetPrimitiveRestartEnable vkCmdSetPrimitiveRestartEnable = NULL;
PFN_vkCmdSetPrimitiveTopology vkCmdSetPrimitiveTopology = NULL;
PFN_vkCmdSetRasterizerDiscardEnable vkCmdSetRasterizerDiscardEnable = NULL;
PFN_vkCmdSetScissorWithCount vkCmdSetScissorWithCount = NULL;
PFN_vkCmdSetStencilOp vkCmdSetStencilOp = NULL;
PFN_vkCmdSetStencilTestEnable vkCmdSetStencilTestEnable = NULL;
PFN_vkCmdSetViewportWithCount vkCmdSetViewportWithCount = NULL;
PFN_vkCmdWaitEvents2 vkCmdWaitEvents2 = NULL;
PFN_vkCmdWriteTimestamp2 vkCmdWriteTimestamp2 = NULL;
PFN_vkCreatePrivateDataSlot vkCreatePrivateDataSlot = NULL;
PFN_vkDestroyPrivateDataSlot vkDestroyPrivateDataSlot = NULL;
PFN_vkGetDeviceBufferMemoryRequirements vkGetDeviceBufferMemoryRequirements = NULL;
PFN_vkGetDeviceImageMemoryRequirements vkGetDeviceImageMemoryRequirements = NULL;
PFN_vkGetDeviceImageSparseMemoryRequirements vkGetDeviceImageSparseMemoryRequirements = NULL;
PFN_vkGetPrivateData vkGetPrivateData = NULL;
PFN_vkQueueSubmit2 vkQueueSubmit2 = NULL;
PFN_vkSetPrivateData vkSetPrivateData = NULL;
#endif /* defined(VK_VERSION_1_3) */
#if defined(VK_VERSION_1_4)
PFN_vkCmdBindDescriptorSets2 vkCmdBindDescriptorSets2 = NULL;
PFN_vkCmdBindIndexBuffer2 vkCmdBindIndexBuffer2 = NULL;
PFN_vkCmdPushConstants2 vkCmdPushConstants2 = NULL;
PFN_vkCmdPushDescriptorSet vkCmdPushDescriptorSet = NULL;
PFN_vkCmdPushDescriptorSet2 vkCmdPushDescriptorSet2 = NULL;
PFN_vkCmdPushDescriptorSetWithTemplate vkCmdPushDescriptorSetWithTemplate = NULL;
PFN_vkCmdPushDescriptorSetWithTemplate2 vkCmdPushDescriptorSetWithTemplate2 = NULL;
PFN_vkCmdSetLineStipple vkCmdSetLineStipple = NULL;
PFN_vkCmdSetRenderingAttachmentLocations vkCmdSetRenderingAttachmentLocations = NULL;
PFN_vkCmdSetRenderingInputAttachmentIndices vkCmdSetRenderingInputAttachmentIndices = NULL;
PFN_vkCopyImageToImage vkCopyImageToImage = NULL;
PFN_vkCopyImageToMemory vkCopyImageToMemory = NULL;
PFN_vkCopyMemoryToImage vkCopyMemoryToImage = NULL;
PFN_vkGetDeviceImageSubresourceLayout vkGetDeviceImageSubresourceLayout = NULL;
PFN_vkGetImageSubresourceLayout2 vkGetImageSubresourceLayout2 = NULL;
PFN_vkGetRenderingAreaGranularity vkGetRenderingAreaGranularity = NULL;
PFN_vkMapMemory2 vkMapMemory2 = NULL;
PFN_vkTransitionImageLayout vkTransitionImageLayout = NULL;
PFN_vkUnmapMemory2 vkUnmapMemory2 = NULL;
#endif /* defined(VK_VERSION_1_4) */
#if defined(VK_AMDX_shader_enqueue)
PFN_vkCmdDispatchGraphAMDX vkCmdDispatchGraphAMDX = NULL;
PFN_vkCmdDispatchGraphIndirectAMDX vkCmdDispatchGraphIndirectAMDX = NULL;
PFN_vkCmdDispatchGraphIndirectCountAMDX vkCmdDispatchGraphIndirectCountAMDX = NULL;
PFN_vkCmdInitializeGraphScratchMemoryAMDX vkCmdInitializeGraphScratchMemoryAMDX = NULL;
PFN_vkCreateExecutionGraphPipelinesAMDX vkCreateExecutionGraphPipelinesAMDX = NULL;
PFN_vkGetExecutionGraphPipelineNodeIndexAMDX vkGetExecutionGraphPipelineNodeIndexAMDX = NULL;
PFN_vkGetExecutionGraphPipelineScratchSizeAMDX vkGetExecutionGraphPipelineScratchSizeAMDX = NULL;
#endif /* defined(VK_AMDX_shader_enqueue) */
#if defined(VK_AMD_anti_lag)
PFN_vkAntiLagUpdateAMD vkAntiLagUpdateAMD = NULL;
#endif /* defined(VK_AMD_anti_lag) */
#if defined(VK_AMD_buffer_marker)
PFN_vkCmdWriteBufferMarkerAMD vkCmdWriteBufferMarkerAMD = NULL;
#endif /* defined(VK_AMD_buffer_marker) */
#if defined(VK_AMD_buffer_marker) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2))
PFN_vkCmdWriteBufferMarker2AMD vkCmdWriteBufferMarker2AMD = NULL;
#endif /* defined(VK_AMD_buffer_marker) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)) */
#if defined(VK_AMD_display_native_hdr)
PFN_vkSetLocalDimmingAMD vkSetLocalDimmingAMD = NULL;
#endif /* defined(VK_AMD_display_native_hdr) */
#if defined(VK_AMD_draw_indirect_count)
PFN_vkCmdDrawIndexedIndirectCountAMD vkCmdDrawIndexedIndirectCountAMD = NULL;
PFN_vkCmdDrawIndirectCountAMD vkCmdDrawIndirectCountAMD = NULL;
#endif /* defined(VK_AMD_draw_indirect_count) */
#if defined(VK_AMD_shader_info)
PFN_vkGetShaderInfoAMD vkGetShaderInfoAMD = NULL;
#endif /* defined(VK_AMD_shader_info) */
#if defined(VK_ANDROID_external_memory_android_hardware_buffer)
PFN_vkGetAndroidHardwareBufferPropertiesANDROID vkGetAndroidHardwareBufferPropertiesANDROID = NULL;
PFN_vkGetMemoryAndroidHardwareBufferANDROID vkGetMemoryAndroidHardwareBufferANDROID = NULL;
#endif /* defined(VK_ANDROID_external_memory_android_hardware_buffer) */
#if defined(VK_ARM_data_graph)
PFN_vkBindDataGraphPipelineSessionMemoryARM vkBindDataGraphPipelineSessionMemoryARM = NULL;
PFN_vkCmdDispatchDataGraphARM vkCmdDispatchDataGraphARM = NULL;
PFN_vkCreateDataGraphPipelineSessionARM vkCreateDataGraphPipelineSessionARM = NULL;
PFN_vkCreateDataGraphPipelinesARM vkCreateDataGraphPipelinesARM = NULL;
PFN_vkDestroyDataGraphPipelineSessionARM vkDestroyDataGraphPipelineSessionARM = NULL;
PFN_vkGetDataGraphPipelineAvailablePropertiesARM vkGetDataGraphPipelineAvailablePropertiesARM = NULL;
PFN_vkGetDataGraphPipelinePropertiesARM vkGetDataGraphPipelinePropertiesARM = NULL;
PFN_vkGetDataGraphPipelineSessionBindPointRequirementsARM vkGetDataGraphPipelineSessionBindPointRequirementsARM = NULL;
PFN_vkGetDataGraphPipelineSessionMemoryRequirementsARM vkGetDataGraphPipelineSessionMemoryRequirementsARM = NULL;
#endif /* defined(VK_ARM_data_graph) */
#if defined(VK_ARM_tensors)
PFN_vkBindTensorMemoryARM vkBindTensorMemoryARM = NULL;
PFN_vkCmdCopyTensorARM vkCmdCopyTensorARM = NULL;
PFN_vkCreateTensorARM vkCreateTensorARM = NULL;
PFN_vkCreateTensorViewARM vkCreateTensorViewARM = NULL;
PFN_vkDestroyTensorARM vkDestroyTensorARM = NULL;
PFN_vkDestroyTensorViewARM vkDestroyTensorViewARM = NULL;
PFN_vkGetDeviceTensorMemoryRequirementsARM vkGetDeviceTensorMemoryRequirementsARM = NULL;
PFN_vkGetTensorMemoryRequirementsARM vkGetTensorMemoryRequirementsARM = NULL;
#endif /* defined(VK_ARM_tensors) */
#if defined(VK_ARM_tensors) && defined(VK_EXT_descriptor_buffer)
PFN_vkGetTensorOpaqueCaptureDescriptorDataARM vkGetTensorOpaqueCaptureDescriptorDataARM = NULL;
PFN_vkGetTensorViewOpaqueCaptureDescriptorDataARM vkGetTensorViewOpaqueCaptureDescriptorDataARM = NULL;
#endif /* defined(VK_ARM_tensors) && defined(VK_EXT_descriptor_buffer) */
#if defined(VK_EXT_attachment_feedback_loop_dynamic_state)
PFN_vkCmdSetAttachmentFeedbackLoopEnableEXT vkCmdSetAttachmentFeedbackLoopEnableEXT = NULL;
#endif /* defined(VK_EXT_attachment_feedback_loop_dynamic_state) */
#if defined(VK_EXT_buffer_device_address)
PFN_vkGetBufferDeviceAddressEXT vkGetBufferDeviceAddressEXT = NULL;
#endif /* defined(VK_EXT_buffer_device_address) */
#if defined(VK_EXT_calibrated_timestamps)
PFN_vkGetCalibratedTimestampsEXT vkGetCalibratedTimestampsEXT = NULL;
#endif /* defined(VK_EXT_calibrated_timestamps) */
#if defined(VK_EXT_color_write_enable)
PFN_vkCmdSetColorWriteEnableEXT vkCmdSetColorWriteEnableEXT = NULL;
#endif /* defined(VK_EXT_color_write_enable) */
#if defined(VK_EXT_conditional_rendering)
PFN_vkCmdBeginConditionalRenderingEXT vkCmdBeginConditionalRenderingEXT = NULL;
PFN_vkCmdEndConditionalRenderingEXT vkCmdEndConditionalRenderingEXT = NULL;
#endif /* defined(VK_EXT_conditional_rendering) */
#if defined(VK_EXT_debug_marker)
PFN_vkCmdDebugMarkerBeginEXT vkCmdDebugMarkerBeginEXT = NULL;
PFN_vkCmdDebugMarkerEndEXT vkCmdDebugMarkerEndEXT = NULL;
PFN_vkCmdDebugMarkerInsertEXT vkCmdDebugMarkerInsertEXT = NULL;
PFN_vkDebugMarkerSetObjectNameEXT vkDebugMarkerSetObjectNameEXT = NULL;
PFN_vkDebugMarkerSetObjectTagEXT vkDebugMarkerSetObjectTagEXT = NULL;
#endif /* defined(VK_EXT_debug_marker) */
#if defined(VK_EXT_depth_bias_control)
PFN_vkCmdSetDepthBias2EXT vkCmdSetDepthBias2EXT = NULL;
#endif /* defined(VK_EXT_depth_bias_control) */
#if defined(VK_EXT_descriptor_buffer)
PFN_vkCmdBindDescriptorBufferEmbeddedSamplersEXT vkCmdBindDescriptorBufferEmbeddedSamplersEXT = NULL;
PFN_vkCmdBindDescriptorBuffersEXT vkCmdBindDescriptorBuffersEXT = NULL;
PFN_vkCmdSetDescriptorBufferOffsetsEXT vkCmdSetDescriptorBufferOffsetsEXT = NULL;
PFN_vkGetBufferOpaqueCaptureDescriptorDataEXT vkGetBufferOpaqueCaptureDescriptorDataEXT = NULL;
PFN_vkGetDescriptorEXT vkGetDescriptorEXT = NULL;
PFN_vkGetDescriptorSetLayoutBindingOffsetEXT vkGetDescriptorSetLayoutBindingOffsetEXT = NULL;
PFN_vkGetDescriptorSetLayoutSizeEXT vkGetDescriptorSetLayoutSizeEXT = NULL;
PFN_vkGetImageOpaqueCaptureDescriptorDataEXT vkGetImageOpaqueCaptureDescriptorDataEXT = NULL;
PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT vkGetImageViewOpaqueCaptureDescriptorDataEXT = NULL;
PFN_vkGetSamplerOpaqueCaptureDescriptorDataEXT vkGetSamplerOpaqueCaptureDescriptorDataEXT = NULL;
#endif /* defined(VK_EXT_descriptor_buffer) */
#if defined(VK_EXT_descriptor_buffer) && (defined(VK_KHR_acceleration_structure) || defined(VK_NV_ray_tracing))
PFN_vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT = NULL;
#endif /* defined(VK_EXT_descriptor_buffer) && (defined(VK_KHR_acceleration_structure) || defined(VK_NV_ray_tracing)) */
#if defined(VK_EXT_device_fault)
PFN_vkGetDeviceFaultInfoEXT vkGetDeviceFaultInfoEXT = NULL;
#endif /* defined(VK_EXT_device_fault) */
#if defined(VK_EXT_device_generated_commands)
PFN_vkCmdExecuteGeneratedCommandsEXT vkCmdExecuteGeneratedCommandsEXT = NULL;
PFN_vkCmdPreprocessGeneratedCommandsEXT vkCmdPreprocessGeneratedCommandsEXT = NULL;
PFN_vkCreateIndirectCommandsLayoutEXT vkCreateIndirectCommandsLayoutEXT = NULL;
PFN_vkCreateIndirectExecutionSetEXT vkCreateIndirectExecutionSetEXT = NULL;
PFN_vkDestroyIndirectCommandsLayoutEXT vkDestroyIndirectCommandsLayoutEXT = NULL;
PFN_vkDestroyIndirectExecutionSetEXT vkDestroyIndirectExecutionSetEXT = NULL;
PFN_vkGetGeneratedCommandsMemoryRequirementsEXT vkGetGeneratedCommandsMemoryRequirementsEXT = NULL;
PFN_vkUpdateIndirectExecutionSetPipelineEXT vkUpdateIndirectExecutionSetPipelineEXT = NULL;
PFN_vkUpdateIndirectExecutionSetShaderEXT vkUpdateIndirectExecutionSetShaderEXT = NULL;
#endif /* defined(VK_EXT_device_generated_commands) */
#if defined(VK_EXT_discard_rectangles)
PFN_vkCmdSetDiscardRectangleEXT vkCmdSetDiscardRectangleEXT = NULL;
#endif /* defined(VK_EXT_discard_rectangles) */
#if defined(VK_EXT_discard_rectangles) && VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION >= 2
PFN_vkCmdSetDiscardRectangleEnableEXT vkCmdSetDiscardRectangleEnableEXT = NULL;
PFN_vkCmdSetDiscardRectangleModeEXT vkCmdSetDiscardRectangleModeEXT = NULL;
#endif /* defined(VK_EXT_discard_rectangles) && VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION >= 2 */
#if defined(VK_EXT_display_control)
PFN_vkDisplayPowerControlEXT vkDisplayPowerControlEXT = NULL;
PFN_vkGetSwapchainCounterEXT vkGetSwapchainCounterEXT = NULL;
PFN_vkRegisterDeviceEventEXT vkRegisterDeviceEventEXT = NULL;
PFN_vkRegisterDisplayEventEXT vkRegisterDisplayEventEXT = NULL;
#endif /* defined(VK_EXT_display_control) */
#if defined(VK_EXT_external_memory_host)
PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT = NULL;
#endif /* defined(VK_EXT_external_memory_host) */
#if defined(VK_EXT_external_memory_metal)
PFN_vkGetMemoryMetalHandleEXT vkGetMemoryMetalHandleEXT = NULL;
PFN_vkGetMemoryMetalHandlePropertiesEXT vkGetMemoryMetalHandlePropertiesEXT = NULL;
#endif /* defined(VK_EXT_external_memory_metal) */
#if defined(VK_EXT_fragment_density_map_offset)
PFN_vkCmdEndRendering2EXT vkCmdEndRendering2EXT = NULL;
#endif /* defined(VK_EXT_fragment_density_map_offset) */
#if defined(VK_EXT_full_screen_exclusive)
PFN_vkAcquireFullScreenExclusiveModeEXT vkAcquireFullScreenExclusiveModeEXT = NULL;
PFN_vkReleaseFullScreenExclusiveModeEXT vkReleaseFullScreenExclusiveModeEXT = NULL;
#endif /* defined(VK_EXT_full_screen_exclusive) */
#if defined(VK_EXT_full_screen_exclusive) && (defined(VK_KHR_device_group) || defined(VK_VERSION_1_1))
PFN_vkGetDeviceGroupSurfacePresentModes2EXT vkGetDeviceGroupSurfacePresentModes2EXT = NULL;
#endif /* defined(VK_EXT_full_screen_exclusive) && (defined(VK_KHR_device_group) || defined(VK_VERSION_1_1)) */
#if defined(VK_EXT_hdr_metadata)
PFN_vkSetHdrMetadataEXT vkSetHdrMetadataEXT = NULL;
#endif /* defined(VK_EXT_hdr_metadata) */
#if defined(VK_EXT_host_image_copy)
PFN_vkCopyImageToImageEXT vkCopyImageToImageEXT = NULL;
PFN_vkCopyImageToMemoryEXT vkCopyImageToMemoryEXT = NULL;
PFN_vkCopyMemoryToImageEXT vkCopyMemoryToImageEXT = NULL;
PFN_vkTransitionImageLayoutEXT vkTransitionImageLayoutEXT = NULL;
#endif /* defined(VK_EXT_host_image_copy) */
#if defined(VK_EXT_host_query_reset)
PFN_vkResetQueryPoolEXT vkResetQueryPoolEXT = NULL;
#endif /* defined(VK_EXT_host_query_reset) */
#if defined(VK_EXT_image_drm_format_modifier)
PFN_vkGetImageDrmFormatModifierPropertiesEXT vkGetImageDrmFormatModifierPropertiesEXT = NULL;
#endif /* defined(VK_EXT_image_drm_format_modifier) */
#if defined(VK_EXT_line_rasterization)
PFN_vkCmdSetLineStippleEXT vkCmdSetLineStippleEXT = NULL;
#endif /* defined(VK_EXT_line_rasterization) */
#if defined(VK_EXT_memory_decompression)
PFN_vkCmdDecompressMemoryEXT vkCmdDecompressMemoryEXT = NULL;
PFN_vkCmdDecompressMemoryIndirectCountEXT vkCmdDecompressMemoryIndirectCountEXT = NULL;
#endif /* defined(VK_EXT_memory_decompression) */
#if defined(VK_EXT_mesh_shader)
PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT = NULL;
PFN_vkCmdDrawMeshTasksIndirectEXT vkCmdDrawMeshTasksIndirectEXT = NULL;
#endif /* defined(VK_EXT_mesh_shader) */
#if defined(VK_EXT_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count))
PFN_vkCmdDrawMeshTasksIndirectCountEXT vkCmdDrawMeshTasksIndirectCountEXT = NULL;
#endif /* defined(VK_EXT_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count)) */
#if defined(VK_EXT_metal_objects)
PFN_vkExportMetalObjectsEXT vkExportMetalObjectsEXT = NULL;
#endif /* defined(VK_EXT_metal_objects) */
#if defined(VK_EXT_multi_draw)
PFN_vkCmdDrawMultiEXT vkCmdDrawMultiEXT = NULL;
PFN_vkCmdDrawMultiIndexedEXT vkCmdDrawMultiIndexedEXT = NULL;
#endif /* defined(VK_EXT_multi_draw) */
#if defined(VK_EXT_opacity_micromap)
PFN_vkBuildMicromapsEXT vkBuildMicromapsEXT = NULL;
PFN_vkCmdBuildMicromapsEXT vkCmdBuildMicromapsEXT = NULL;
PFN_vkCmdCopyMemoryToMicromapEXT vkCmdCopyMemoryToMicromapEXT = NULL;
PFN_vkCmdCopyMicromapEXT vkCmdCopyMicromapEXT = NULL;
PFN_vkCmdCopyMicromapToMemoryEXT vkCmdCopyMicromapToMemoryEXT = NULL;
PFN_vkCmdWriteMicromapsPropertiesEXT vkCmdWriteMicromapsPropertiesEXT = NULL;
PFN_vkCopyMemoryToMicromapEXT vkCopyMemoryToMicromapEXT = NULL;
PFN_vkCopyMicromapEXT vkCopyMicromapEXT = NULL;
PFN_vkCopyMicromapToMemoryEXT vkCopyMicromapToMemoryEXT = NULL;
PFN_vkCreateMicromapEXT vkCreateMicromapEXT = NULL;
PFN_vkDestroyMicromapEXT vkDestroyMicromapEXT = NULL;
PFN_vkGetDeviceMicromapCompatibilityEXT vkGetDeviceMicromapCompatibilityEXT = NULL;
PFN_vkGetMicromapBuildSizesEXT vkGetMicromapBuildSizesEXT = NULL;
PFN_vkWriteMicromapsPropertiesEXT vkWriteMicromapsPropertiesEXT = NULL;
#endif /* defined(VK_EXT_opacity_micromap) */
#if defined(VK_EXT_pageable_device_local_memory)
PFN_vkSetDeviceMemoryPriorityEXT vkSetDeviceMemoryPriorityEXT = NULL;
#endif /* defined(VK_EXT_pageable_device_local_memory) */
#if defined(VK_EXT_pipeline_properties)
PFN_vkGetPipelinePropertiesEXT vkGetPipelinePropertiesEXT = NULL;
#endif /* defined(VK_EXT_pipeline_properties) */
#if defined(VK_EXT_private_data)
PFN_vkCreatePrivateDataSlotEXT vkCreatePrivateDataSlotEXT = NULL;
PFN_vkDestroyPrivateDataSlotEXT vkDestroyPrivateDataSlotEXT = NULL;
PFN_vkGetPrivateDataEXT vkGetPrivateDataEXT = NULL;
PFN_vkSetPrivateDataEXT vkSetPrivateDataEXT = NULL;
#endif /* defined(VK_EXT_private_data) */
#if defined(VK_EXT_sample_locations)
PFN_vkCmdSetSampleLocationsEXT vkCmdSetSampleLocationsEXT = NULL;
#endif /* defined(VK_EXT_sample_locations) */
#if defined(VK_EXT_shader_module_identifier)
PFN_vkGetShaderModuleCreateInfoIdentifierEXT vkGetShaderModuleCreateInfoIdentifierEXT = NULL;
PFN_vkGetShaderModuleIdentifierEXT vkGetShaderModuleIdentifierEXT = NULL;
#endif /* defined(VK_EXT_shader_module_identifier) */
#if defined(VK_EXT_shader_object)
PFN_vkCmdBindShadersEXT vkCmdBindShadersEXT = NULL;
PFN_vkCreateShadersEXT vkCreateShadersEXT = NULL;
PFN_vkDestroyShaderEXT vkDestroyShaderEXT = NULL;
PFN_vkGetShaderBinaryDataEXT vkGetShaderBinaryDataEXT = NULL;
#endif /* defined(VK_EXT_shader_object) */
#if defined(VK_EXT_swapchain_maintenance1)
PFN_vkReleaseSwapchainImagesEXT vkReleaseSwapchainImagesEXT = NULL;
#endif /* defined(VK_EXT_swapchain_maintenance1) */
#if defined(VK_EXT_transform_feedback)
PFN_vkCmdBeginQueryIndexedEXT vkCmdBeginQueryIndexedEXT = NULL;
PFN_vkCmdBeginTransformFeedbackEXT vkCmdBeginTransformFeedbackEXT = NULL;
PFN_vkCmdBindTransformFeedbackBuffersEXT vkCmdBindTransformFeedbackBuffersEXT = NULL;
PFN_vkCmdDrawIndirectByteCountEXT vkCmdDrawIndirectByteCountEXT = NULL;
PFN_vkCmdEndQueryIndexedEXT vkCmdEndQueryIndexedEXT = NULL;
PFN_vkCmdEndTransformFeedbackEXT vkCmdEndTransformFeedbackEXT = NULL;
#endif /* defined(VK_EXT_transform_feedback) */
#if defined(VK_EXT_validation_cache)
PFN_vkCreateValidationCacheEXT vkCreateValidationCacheEXT = NULL;
PFN_vkDestroyValidationCacheEXT vkDestroyValidationCacheEXT = NULL;
PFN_vkGetValidationCacheDataEXT vkGetValidationCacheDataEXT = NULL;
PFN_vkMergeValidationCachesEXT vkMergeValidationCachesEXT = NULL;
#endif /* defined(VK_EXT_validation_cache) */
#if defined(VK_FUCHSIA_buffer_collection)
PFN_vkCreateBufferCollectionFUCHSIA vkCreateBufferCollectionFUCHSIA = NULL;
PFN_vkDestroyBufferCollectionFUCHSIA vkDestroyBufferCollectionFUCHSIA = NULL;
PFN_vkGetBufferCollectionPropertiesFUCHSIA vkGetBufferCollectionPropertiesFUCHSIA = NULL;
PFN_vkSetBufferCollectionBufferConstraintsFUCHSIA vkSetBufferCollectionBufferConstraintsFUCHSIA = NULL;
PFN_vkSetBufferCollectionImageConstraintsFUCHSIA vkSetBufferCollectionImageConstraintsFUCHSIA = NULL;
#endif /* defined(VK_FUCHSIA_buffer_collection) */
#if defined(VK_FUCHSIA_external_memory)
PFN_vkGetMemoryZirconHandleFUCHSIA vkGetMemoryZirconHandleFUCHSIA = NULL;
PFN_vkGetMemoryZirconHandlePropertiesFUCHSIA vkGetMemoryZirconHandlePropertiesFUCHSIA = NULL;
#endif /* defined(VK_FUCHSIA_external_memory) */
#if defined(VK_FUCHSIA_external_semaphore)
PFN_vkGetSemaphoreZirconHandleFUCHSIA vkGetSemaphoreZirconHandleFUCHSIA = NULL;
PFN_vkImportSemaphoreZirconHandleFUCHSIA vkImportSemaphoreZirconHandleFUCHSIA = NULL;
#endif /* defined(VK_FUCHSIA_external_semaphore) */
#if defined(VK_GOOGLE_display_timing)
PFN_vkGetPastPresentationTimingGOOGLE vkGetPastPresentationTimingGOOGLE = NULL;
PFN_vkGetRefreshCycleDurationGOOGLE vkGetRefreshCycleDurationGOOGLE = NULL;
#endif /* defined(VK_GOOGLE_display_timing) */
#if defined(VK_HUAWEI_cluster_culling_shader)
PFN_vkCmdDrawClusterHUAWEI vkCmdDrawClusterHUAWEI = NULL;
PFN_vkCmdDrawClusterIndirectHUAWEI vkCmdDrawClusterIndirectHUAWEI = NULL;
#endif /* defined(VK_HUAWEI_cluster_culling_shader) */
#if defined(VK_HUAWEI_invocation_mask)
PFN_vkCmdBindInvocationMaskHUAWEI vkCmdBindInvocationMaskHUAWEI = NULL;
#endif /* defined(VK_HUAWEI_invocation_mask) */
#if defined(VK_HUAWEI_subpass_shading) && VK_HUAWEI_SUBPASS_SHADING_SPEC_VERSION >= 2
PFN_vkGetDeviceSubpassShadingMaxWorkgroupSizeHUAWEI vkGetDeviceSubpassShadingMaxWorkgroupSizeHUAWEI = NULL;
#endif /* defined(VK_HUAWEI_subpass_shading) && VK_HUAWEI_SUBPASS_SHADING_SPEC_VERSION >= 2 */
#if defined(VK_HUAWEI_subpass_shading)
PFN_vkCmdSubpassShadingHUAWEI vkCmdSubpassShadingHUAWEI = NULL;
#endif /* defined(VK_HUAWEI_subpass_shading) */
#if defined(VK_INTEL_performance_query)
PFN_vkAcquirePerformanceConfigurationINTEL vkAcquirePerformanceConfigurationINTEL = NULL;
PFN_vkCmdSetPerformanceMarkerINTEL vkCmdSetPerformanceMarkerINTEL = NULL;
PFN_vkCmdSetPerformanceOverrideINTEL vkCmdSetPerformanceOverrideINTEL = NULL;
PFN_vkCmdSetPerformanceStreamMarkerINTEL vkCmdSetPerformanceStreamMarkerINTEL = NULL;
PFN_vkGetPerformanceParameterINTEL vkGetPerformanceParameterINTEL = NULL;
PFN_vkInitializePerformanceApiINTEL vkInitializePerformanceApiINTEL = NULL;
PFN_vkQueueSetPerformanceConfigurationINTEL vkQueueSetPerformanceConfigurationINTEL = NULL;
PFN_vkReleasePerformanceConfigurationINTEL vkReleasePerformanceConfigurationINTEL = NULL;
PFN_vkUninitializePerformanceApiINTEL vkUninitializePerformanceApiINTEL = NULL;
#endif /* defined(VK_INTEL_performance_query) */
#if defined(VK_KHR_acceleration_structure)
PFN_vkBuildAccelerationStructuresKHR vkBuildAccelerationStructuresKHR = NULL;
PFN_vkCmdBuildAccelerationStructuresIndirectKHR vkCmdBuildAccelerationStructuresIndirectKHR = NULL;
PFN_vkCmdBuildAccelerationStructuresKHR vkCmdBuildAccelerationStructuresKHR = NULL;
PFN_vkCmdCopyAccelerationStructureKHR vkCmdCopyAccelerationStructureKHR = NULL;
PFN_vkCmdCopyAccelerationStructureToMemoryKHR vkCmdCopyAccelerationStructureToMemoryKHR = NULL;
PFN_vkCmdCopyMemoryToAccelerationStructureKHR vkCmdCopyMemoryToAccelerationStructureKHR = NULL;
PFN_vkCmdWriteAccelerationStructuresPropertiesKHR vkCmdWriteAccelerationStructuresPropertiesKHR = NULL;
PFN_vkCopyAccelerationStructureKHR vkCopyAccelerationStructureKHR = NULL;
PFN_vkCopyAccelerationStructureToMemoryKHR vkCopyAccelerationStructureToMemoryKHR = NULL;
PFN_vkCopyMemoryToAccelerationStructureKHR vkCopyMemoryToAccelerationStructureKHR = NULL;
PFN_vkCreateAccelerationStructureKHR vkCreateAccelerationStructureKHR = NULL;
PFN_vkDestroyAccelerationStructureKHR vkDestroyAccelerationStructureKHR = NULL;
PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR = NULL;
PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR = NULL;
PFN_vkGetDeviceAccelerationStructureCompatibilityKHR vkGetDeviceAccelerationStructureCompatibilityKHR = NULL;
PFN_vkWriteAccelerationStructuresPropertiesKHR vkWriteAccelerationStructuresPropertiesKHR = NULL;
#endif /* defined(VK_KHR_acceleration_structure) */
#if defined(VK_KHR_bind_memory2)
PFN_vkBindBufferMemory2KHR vkBindBufferMemory2KHR = NULL;
PFN_vkBindImageMemory2KHR vkBindImageMemory2KHR = NULL;
#endif /* defined(VK_KHR_bind_memory2) */
#if defined(VK_KHR_buffer_device_address)
PFN_vkGetBufferDeviceAddressKHR vkGetBufferDeviceAddressKHR = NULL;
PFN_vkGetBufferOpaqueCaptureAddressKHR vkGetBufferOpaqueCaptureAddressKHR = NULL;
PFN_vkGetDeviceMemoryOpaqueCaptureAddressKHR vkGetDeviceMemoryOpaqueCaptureAddressKHR = NULL;
#endif /* defined(VK_KHR_buffer_device_address) */
#if defined(VK_KHR_calibrated_timestamps)
PFN_vkGetCalibratedTimestampsKHR vkGetCalibratedTimestampsKHR = NULL;
#endif /* defined(VK_KHR_calibrated_timestamps) */
#if defined(VK_KHR_copy_commands2)
PFN_vkCmdBlitImage2KHR vkCmdBlitImage2KHR = NULL;
PFN_vkCmdCopyBuffer2KHR vkCmdCopyBuffer2KHR = NULL;
PFN_vkCmdCopyBufferToImage2KHR vkCmdCopyBufferToImage2KHR = NULL;
PFN_vkCmdCopyImage2KHR vkCmdCopyImage2KHR = NULL;
PFN_vkCmdCopyImageToBuffer2KHR vkCmdCopyImageToBuffer2KHR = NULL;
PFN_vkCmdResolveImage2KHR vkCmdResolveImage2KHR = NULL;
#endif /* defined(VK_KHR_copy_commands2) */
#if defined(VK_KHR_copy_memory_indirect)
PFN_vkCmdCopyMemoryIndirectKHR vkCmdCopyMemoryIndirectKHR = NULL;
PFN_vkCmdCopyMemoryToImageIndirectKHR vkCmdCopyMemoryToImageIndirectKHR = NULL;
#endif /* defined(VK_KHR_copy_memory_indirect) */
#if defined(VK_KHR_create_renderpass2)
PFN_vkCmdBeginRenderPass2KHR vkCmdBeginRenderPass2KHR = NULL;
PFN_vkCmdEndRenderPass2KHR vkCmdEndRenderPass2KHR = NULL;
PFN_vkCmdNextSubpass2KHR vkCmdNextSubpass2KHR = NULL;
PFN_vkCreateRenderPass2KHR vkCreateRenderPass2KHR = NULL;
#endif /* defined(VK_KHR_create_renderpass2) */
#if defined(VK_KHR_deferred_host_operations)
PFN_vkCreateDeferredOperationKHR vkCreateDeferredOperationKHR = NULL;
PFN_vkDeferredOperationJoinKHR vkDeferredOperationJoinKHR = NULL;
PFN_vkDestroyDeferredOperationKHR vkDestroyDeferredOperationKHR = NULL;
PFN_vkGetDeferredOperationMaxConcurrencyKHR vkGetDeferredOperationMaxConcurrencyKHR = NULL;
PFN_vkGetDeferredOperationResultKHR vkGetDeferredOperationResultKHR = NULL;
#endif /* defined(VK_KHR_deferred_host_operations) */
#if defined(VK_KHR_descriptor_update_template)
PFN_vkCreateDescriptorUpdateTemplateKHR vkCreateDescriptorUpdateTemplateKHR = NULL;
PFN_vkDestroyDescriptorUpdateTemplateKHR vkDestroyDescriptorUpdateTemplateKHR = NULL;
PFN_vkUpdateDescriptorSetWithTemplateKHR vkUpdateDescriptorSetWithTemplateKHR = NULL;
#endif /* defined(VK_KHR_descriptor_update_template) */
#if defined(VK_KHR_device_group)
PFN_vkCmdDispatchBaseKHR vkCmdDispatchBaseKHR = NULL;
PFN_vkCmdSetDeviceMaskKHR vkCmdSetDeviceMaskKHR = NULL;
PFN_vkGetDeviceGroupPeerMemoryFeaturesKHR vkGetDeviceGroupPeerMemoryFeaturesKHR = NULL;
#endif /* defined(VK_KHR_device_group) */
#if defined(VK_KHR_display_swapchain)
PFN_vkCreateSharedSwapchainsKHR vkCreateSharedSwapchainsKHR = NULL;
#endif /* defined(VK_KHR_display_swapchain) */
#if defined(VK_KHR_draw_indirect_count)
PFN_vkCmdDrawIndexedIndirectCountKHR vkCmdDrawIndexedIndirectCountKHR = NULL;
PFN_vkCmdDrawIndirectCountKHR vkCmdDrawIndirectCountKHR = NULL;
#endif /* defined(VK_KHR_draw_indirect_count) */
#if defined(VK_KHR_dynamic_rendering)
PFN_vkCmdBeginRenderingKHR vkCmdBeginRenderingKHR = NULL;
PFN_vkCmdEndRenderingKHR vkCmdEndRenderingKHR = NULL;
#endif /* defined(VK_KHR_dynamic_rendering) */
#if defined(VK_KHR_dynamic_rendering_local_read)
PFN_vkCmdSetRenderingAttachmentLocationsKHR vkCmdSetRenderingAttachmentLocationsKHR = NULL;
PFN_vkCmdSetRenderingInputAttachmentIndicesKHR vkCmdSetRenderingInputAttachmentIndicesKHR = NULL;
#endif /* defined(VK_KHR_dynamic_rendering_local_read) */
#if defined(VK_KHR_external_fence_fd)
PFN_vkGetFenceFdKHR vkGetFenceFdKHR = NULL;
PFN_vkImportFenceFdKHR vkImportFenceFdKHR = NULL;
#endif /* defined(VK_KHR_external_fence_fd) */
#if defined(VK_KHR_external_fence_win32)
PFN_vkGetFenceWin32HandleKHR vkGetFenceWin32HandleKHR = NULL;
PFN_vkImportFenceWin32HandleKHR vkImportFenceWin32HandleKHR = NULL;
#endif /* defined(VK_KHR_external_fence_win32) */
#if defined(VK_KHR_external_memory_fd)
PFN_vkGetMemoryFdKHR vkGetMemoryFdKHR = NULL;
PFN_vkGetMemoryFdPropertiesKHR vkGetMemoryFdPropertiesKHR = NULL;
#endif /* defined(VK_KHR_external_memory_fd) */
#if defined(VK_KHR_external_memory_win32)
PFN_vkGetMemoryWin32HandleKHR vkGetMemoryWin32HandleKHR = NULL;
PFN_vkGetMemoryWin32HandlePropertiesKHR vkGetMemoryWin32HandlePropertiesKHR = NULL;
#endif /* defined(VK_KHR_external_memory_win32) */
#if defined(VK_KHR_external_semaphore_fd)
PFN_vkGetSemaphoreFdKHR vkGetSemaphoreFdKHR = NULL;
PFN_vkImportSemaphoreFdKHR vkImportSemaphoreFdKHR = NULL;
#endif /* defined(VK_KHR_external_semaphore_fd) */
#if defined(VK_KHR_external_semaphore_win32)
PFN_vkGetSemaphoreWin32HandleKHR vkGetSemaphoreWin32HandleKHR = NULL;
PFN_vkImportSemaphoreWin32HandleKHR vkImportSemaphoreWin32HandleKHR = NULL;
#endif /* defined(VK_KHR_external_semaphore_win32) */
#if defined(VK_KHR_fragment_shading_rate)
PFN_vkCmdSetFragmentShadingRateKHR vkCmdSetFragmentShadingRateKHR = NULL;
#endif /* defined(VK_KHR_fragment_shading_rate) */
#if defined(VK_KHR_get_memory_requirements2)
PFN_vkGetBufferMemoryRequirements2KHR vkGetBufferMemoryRequirements2KHR = NULL;
PFN_vkGetImageMemoryRequirements2KHR vkGetImageMemoryRequirements2KHR = NULL;
PFN_vkGetImageSparseMemoryRequirements2KHR vkGetImageSparseMemoryRequirements2KHR = NULL;
#endif /* defined(VK_KHR_get_memory_requirements2) */
#if defined(VK_KHR_line_rasterization)
PFN_vkCmdSetLineStippleKHR vkCmdSetLineStippleKHR = NULL;
#endif /* defined(VK_KHR_line_rasterization) */
#if defined(VK_KHR_maintenance1)
PFN_vkTrimCommandPoolKHR vkTrimCommandPoolKHR = NULL;
#endif /* defined(VK_KHR_maintenance1) */
#if defined(VK_KHR_maintenance10)
PFN_vkCmdEndRendering2KHR vkCmdEndRendering2KHR = NULL;
#endif /* defined(VK_KHR_maintenance10) */
#if defined(VK_KHR_maintenance3)
PFN_vkGetDescriptorSetLayoutSupportKHR vkGetDescriptorSetLayoutSupportKHR = NULL;
#endif /* defined(VK_KHR_maintenance3) */
#if defined(VK_KHR_maintenance4)
PFN_vkGetDeviceBufferMemoryRequirementsKHR vkGetDeviceBufferMemoryRequirementsKHR = NULL;
PFN_vkGetDeviceImageMemoryRequirementsKHR vkGetDeviceImageMemoryRequirementsKHR = NULL;
PFN_vkGetDeviceImageSparseMemoryRequirementsKHR vkGetDeviceImageSparseMemoryRequirementsKHR = NULL;
#endif /* defined(VK_KHR_maintenance4) */
#if defined(VK_KHR_maintenance5)
PFN_vkCmdBindIndexBuffer2KHR vkCmdBindIndexBuffer2KHR = NULL;
PFN_vkGetDeviceImageSubresourceLayoutKHR vkGetDeviceImageSubresourceLayoutKHR = NULL;
PFN_vkGetImageSubresourceLayout2KHR vkGetImageSubresourceLayout2KHR = NULL;
PFN_vkGetRenderingAreaGranularityKHR vkGetRenderingAreaGranularityKHR = NULL;
#endif /* defined(VK_KHR_maintenance5) */
#if defined(VK_KHR_maintenance6)
PFN_vkCmdBindDescriptorSets2KHR vkCmdBindDescriptorSets2KHR = NULL;
PFN_vkCmdPushConstants2KHR vkCmdPushConstants2KHR = NULL;
#endif /* defined(VK_KHR_maintenance6) */
#if defined(VK_KHR_maintenance6) && defined(VK_KHR_push_descriptor)
PFN_vkCmdPushDescriptorSet2KHR vkCmdPushDescriptorSet2KHR = NULL;
PFN_vkCmdPushDescriptorSetWithTemplate2KHR vkCmdPushDescriptorSetWithTemplate2KHR = NULL;
#endif /* defined(VK_KHR_maintenance6) && defined(VK_KHR_push_descriptor) */
#if defined(VK_KHR_maintenance6) && defined(VK_EXT_descriptor_buffer)
PFN_vkCmdBindDescriptorBufferEmbeddedSamplers2EXT vkCmdBindDescriptorBufferEmbeddedSamplers2EXT = NULL;
PFN_vkCmdSetDescriptorBufferOffsets2EXT vkCmdSetDescriptorBufferOffsets2EXT = NULL;
#endif /* defined(VK_KHR_maintenance6) && defined(VK_EXT_descriptor_buffer) */
#if defined(VK_KHR_map_memory2)
PFN_vkMapMemory2KHR vkMapMemory2KHR = NULL;
PFN_vkUnmapMemory2KHR vkUnmapMemory2KHR = NULL;
#endif /* defined(VK_KHR_map_memory2) */
#if defined(VK_KHR_performance_query)
PFN_vkAcquireProfilingLockKHR vkAcquireProfilingLockKHR = NULL;
PFN_vkReleaseProfilingLockKHR vkReleaseProfilingLockKHR = NULL;
#endif /* defined(VK_KHR_performance_query) */
#if defined(VK_KHR_pipeline_binary)
PFN_vkCreatePipelineBinariesKHR vkCreatePipelineBinariesKHR = NULL;
PFN_vkDestroyPipelineBinaryKHR vkDestroyPipelineBinaryKHR = NULL;
PFN_vkGetPipelineBinaryDataKHR vkGetPipelineBinaryDataKHR = NULL;
PFN_vkGetPipelineKeyKHR vkGetPipelineKeyKHR = NULL;
PFN_vkReleaseCapturedPipelineDataKHR vkReleaseCapturedPipelineDataKHR = NULL;
#endif /* defined(VK_KHR_pipeline_binary) */
#if defined(VK_KHR_pipeline_executable_properties)
PFN_vkGetPipelineExecutableInternalRepresentationsKHR vkGetPipelineExecutableInternalRepresentationsKHR = NULL;
PFN_vkGetPipelineExecutablePropertiesKHR vkGetPipelineExecutablePropertiesKHR = NULL;
PFN_vkGetPipelineExecutableStatisticsKHR vkGetPipelineExecutableStatisticsKHR = NULL;
#endif /* defined(VK_KHR_pipeline_executable_properties) */
#if defined(VK_KHR_present_wait)
PFN_vkWaitForPresentKHR vkWaitForPresentKHR = NULL;
#endif /* defined(VK_KHR_present_wait) */
#if defined(VK_KHR_present_wait2)
PFN_vkWaitForPresent2KHR vkWaitForPresent2KHR = NULL;
#endif /* defined(VK_KHR_present_wait2) */
#if defined(VK_KHR_push_descriptor)
PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR = NULL;
#endif /* defined(VK_KHR_push_descriptor) */
#if defined(VK_KHR_ray_tracing_maintenance1) && defined(VK_KHR_ray_tracing_pipeline)
PFN_vkCmdTraceRaysIndirect2KHR vkCmdTraceRaysIndirect2KHR = NULL;
#endif /* defined(VK_KHR_ray_tracing_maintenance1) && defined(VK_KHR_ray_tracing_pipeline) */
#if defined(VK_KHR_ray_tracing_pipeline)
PFN_vkCmdSetRayTracingPipelineStackSizeKHR vkCmdSetRayTracingPipelineStackSizeKHR = NULL;
PFN_vkCmdTraceRaysIndirectKHR vkCmdTraceRaysIndirectKHR = NULL;
PFN_vkCmdTraceRaysKHR vkCmdTraceRaysKHR = NULL;
PFN_vkCreateRayTracingPipelinesKHR vkCreateRayTracingPipelinesKHR = NULL;
PFN_vkGetRayTracingCaptureReplayShaderGroupHandlesKHR vkGetRayTracingCaptureReplayShaderGroupHandlesKHR = NULL;
PFN_vkGetRayTracingShaderGroupHandlesKHR vkGetRayTracingShaderGroupHandlesKHR = NULL;
PFN_vkGetRayTracingShaderGroupStackSizeKHR vkGetRayTracingShaderGroupStackSizeKHR = NULL;
#endif /* defined(VK_KHR_ray_tracing_pipeline) */
#if defined(VK_KHR_sampler_ycbcr_conversion)
PFN_vkCreateSamplerYcbcrConversionKHR vkCreateSamplerYcbcrConversionKHR = NULL;
PFN_vkDestroySamplerYcbcrConversionKHR vkDestroySamplerYcbcrConversionKHR = NULL;
#endif /* defined(VK_KHR_sampler_ycbcr_conversion) */
#if defined(VK_KHR_shared_presentable_image)
PFN_vkGetSwapchainStatusKHR vkGetSwapchainStatusKHR = NULL;
#endif /* defined(VK_KHR_shared_presentable_image) */
#if defined(VK_KHR_swapchain)
PFN_vkAcquireNextImageKHR vkAcquireNextImageKHR = NULL;
PFN_vkCreateSwapchainKHR vkCreateSwapchainKHR = NULL;
PFN_vkDestroySwapchainKHR vkDestroySwapchainKHR = NULL;
PFN_vkGetSwapchainImagesKHR vkGetSwapchainImagesKHR = NULL;
PFN_vkQueuePresentKHR vkQueuePresentKHR = NULL;
#endif /* defined(VK_KHR_swapchain) */
#if defined(VK_KHR_swapchain_maintenance1)
PFN_vkReleaseSwapchainImagesKHR vkReleaseSwapchainImagesKHR = NULL;
#endif /* defined(VK_KHR_swapchain_maintenance1) */
#if defined(VK_KHR_synchronization2)
PFN_vkCmdPipelineBarrier2KHR vkCmdPipelineBarrier2KHR = NULL;
PFN_vkCmdResetEvent2KHR vkCmdResetEvent2KHR = NULL;
PFN_vkCmdSetEvent2KHR vkCmdSetEvent2KHR = NULL;
PFN_vkCmdWaitEvents2KHR vkCmdWaitEvents2KHR = NULL;
PFN_vkCmdWriteTimestamp2KHR vkCmdWriteTimestamp2KHR = NULL;
PFN_vkQueueSubmit2KHR vkQueueSubmit2KHR = NULL;
#endif /* defined(VK_KHR_synchronization2) */
#if defined(VK_KHR_timeline_semaphore)
PFN_vkGetSemaphoreCounterValueKHR vkGetSemaphoreCounterValueKHR = NULL;
PFN_vkSignalSemaphoreKHR vkSignalSemaphoreKHR = NULL;
PFN_vkWaitSemaphoresKHR vkWaitSemaphoresKHR = NULL;
#endif /* defined(VK_KHR_timeline_semaphore) */
#if defined(VK_KHR_video_decode_queue)
PFN_vkCmdDecodeVideoKHR vkCmdDecodeVideoKHR = NULL;
#endif /* defined(VK_KHR_video_decode_queue) */
#if defined(VK_KHR_video_encode_queue)
PFN_vkCmdEncodeVideoKHR vkCmdEncodeVideoKHR = NULL;
PFN_vkGetEncodedVideoSessionParametersKHR vkGetEncodedVideoSessionParametersKHR = NULL;
#endif /* defined(VK_KHR_video_encode_queue) */
#if defined(VK_KHR_video_queue)
PFN_vkBindVideoSessionMemoryKHR vkBindVideoSessionMemoryKHR = NULL;
PFN_vkCmdBeginVideoCodingKHR vkCmdBeginVideoCodingKHR = NULL;
PFN_vkCmdControlVideoCodingKHR vkCmdControlVideoCodingKHR = NULL;
PFN_vkCmdEndVideoCodingKHR vkCmdEndVideoCodingKHR = NULL;
PFN_vkCreateVideoSessionKHR vkCreateVideoSessionKHR = NULL;
PFN_vkCreateVideoSessionParametersKHR vkCreateVideoSessionParametersKHR = NULL;
PFN_vkDestroyVideoSessionKHR vkDestroyVideoSessionKHR = NULL;
PFN_vkDestroyVideoSessionParametersKHR vkDestroyVideoSessionParametersKHR = NULL;
PFN_vkGetVideoSessionMemoryRequirementsKHR vkGetVideoSessionMemoryRequirementsKHR = NULL;
PFN_vkUpdateVideoSessionParametersKHR vkUpdateVideoSessionParametersKHR = NULL;
#endif /* defined(VK_KHR_video_queue) */
#if defined(VK_NVX_binary_import)
PFN_vkCmdCuLaunchKernelNVX vkCmdCuLaunchKernelNVX = NULL;
PFN_vkCreateCuFunctionNVX vkCreateCuFunctionNVX = NULL;
PFN_vkCreateCuModuleNVX vkCreateCuModuleNVX = NULL;
PFN_vkDestroyCuFunctionNVX vkDestroyCuFunctionNVX = NULL;
PFN_vkDestroyCuModuleNVX vkDestroyCuModuleNVX = NULL;
#endif /* defined(VK_NVX_binary_import) */
#if defined(VK_NVX_image_view_handle)
PFN_vkGetImageViewHandleNVX vkGetImageViewHandleNVX = NULL;
#endif /* defined(VK_NVX_image_view_handle) */
#if defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 3
PFN_vkGetImageViewHandle64NVX vkGetImageViewHandle64NVX = NULL;
#endif /* defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 3 */
#if defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 2
PFN_vkGetImageViewAddressNVX vkGetImageViewAddressNVX = NULL;
#endif /* defined(VK_NVX_image_view_handle) && VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION >= 2 */
#if defined(VK_NV_clip_space_w_scaling)
PFN_vkCmdSetViewportWScalingNV vkCmdSetViewportWScalingNV = NULL;
#endif /* defined(VK_NV_clip_space_w_scaling) */
#if defined(VK_NV_cluster_acceleration_structure)
PFN_vkCmdBuildClusterAccelerationStructureIndirectNV vkCmdBuildClusterAccelerationStructureIndirectNV = NULL;
PFN_vkGetClusterAccelerationStructureBuildSizesNV vkGetClusterAccelerationStructureBuildSizesNV = NULL;
#endif /* defined(VK_NV_cluster_acceleration_structure) */
#if defined(VK_NV_cooperative_vector)
PFN_vkCmdConvertCooperativeVectorMatrixNV vkCmdConvertCooperativeVectorMatrixNV = NULL;
PFN_vkConvertCooperativeVectorMatrixNV vkConvertCooperativeVectorMatrixNV = NULL;
#endif /* defined(VK_NV_cooperative_vector) */
#if defined(VK_NV_copy_memory_indirect)
PFN_vkCmdCopyMemoryIndirectNV vkCmdCopyMemoryIndirectNV = NULL;
PFN_vkCmdCopyMemoryToImageIndirectNV vkCmdCopyMemoryToImageIndirectNV = NULL;
#endif /* defined(VK_NV_copy_memory_indirect) */
#if defined(VK_NV_cuda_kernel_launch)
PFN_vkCmdCudaLaunchKernelNV vkCmdCudaLaunchKernelNV = NULL;
PFN_vkCreateCudaFunctionNV vkCreateCudaFunctionNV = NULL;
PFN_vkCreateCudaModuleNV vkCreateCudaModuleNV = NULL;
PFN_vkDestroyCudaFunctionNV vkDestroyCudaFunctionNV = NULL;
PFN_vkDestroyCudaModuleNV vkDestroyCudaModuleNV = NULL;
PFN_vkGetCudaModuleCacheNV vkGetCudaModuleCacheNV = NULL;
#endif /* defined(VK_NV_cuda_kernel_launch) */
#if defined(VK_NV_device_diagnostic_checkpoints)
PFN_vkCmdSetCheckpointNV vkCmdSetCheckpointNV = NULL;
PFN_vkGetQueueCheckpointDataNV vkGetQueueCheckpointDataNV = NULL;
#endif /* defined(VK_NV_device_diagnostic_checkpoints) */
#if defined(VK_NV_device_diagnostic_checkpoints) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2))
PFN_vkGetQueueCheckpointData2NV vkGetQueueCheckpointData2NV = NULL;
#endif /* defined(VK_NV_device_diagnostic_checkpoints) && (defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)) */
#if defined(VK_NV_device_generated_commands)
PFN_vkCmdBindPipelineShaderGroupNV vkCmdBindPipelineShaderGroupNV = NULL;
PFN_vkCmdExecuteGeneratedCommandsNV vkCmdExecuteGeneratedCommandsNV = NULL;
PFN_vkCmdPreprocessGeneratedCommandsNV vkCmdPreprocessGeneratedCommandsNV = NULL;
PFN_vkCreateIndirectCommandsLayoutNV vkCreateIndirectCommandsLayoutNV = NULL;
PFN_vkDestroyIndirectCommandsLayoutNV vkDestroyIndirectCommandsLayoutNV = NULL;
PFN_vkGetGeneratedCommandsMemoryRequirementsNV vkGetGeneratedCommandsMemoryRequirementsNV = NULL;
#endif /* defined(VK_NV_device_generated_commands) */
#if defined(VK_NV_device_generated_commands_compute)
PFN_vkCmdUpdatePipelineIndirectBufferNV vkCmdUpdatePipelineIndirectBufferNV = NULL;
PFN_vkGetPipelineIndirectDeviceAddressNV vkGetPipelineIndirectDeviceAddressNV = NULL;
PFN_vkGetPipelineIndirectMemoryRequirementsNV vkGetPipelineIndirectMemoryRequirementsNV = NULL;
#endif /* defined(VK_NV_device_generated_commands_compute) */
#if defined(VK_NV_external_compute_queue)
PFN_vkCreateExternalComputeQueueNV vkCreateExternalComputeQueueNV = NULL;
PFN_vkDestroyExternalComputeQueueNV vkDestroyExternalComputeQueueNV = NULL;
PFN_vkGetExternalComputeQueueDataNV vkGetExternalComputeQueueDataNV = NULL;
#endif /* defined(VK_NV_external_compute_queue) */
#if defined(VK_NV_external_memory_rdma)
PFN_vkGetMemoryRemoteAddressNV vkGetMemoryRemoteAddressNV = NULL;
#endif /* defined(VK_NV_external_memory_rdma) */
#if defined(VK_NV_external_memory_win32)
PFN_vkGetMemoryWin32HandleNV vkGetMemoryWin32HandleNV = NULL;
#endif /* defined(VK_NV_external_memory_win32) */
#if defined(VK_NV_fragment_shading_rate_enums)
PFN_vkCmdSetFragmentShadingRateEnumNV vkCmdSetFragmentShadingRateEnumNV = NULL;
#endif /* defined(VK_NV_fragment_shading_rate_enums) */
#if defined(VK_NV_low_latency2)
PFN_vkGetLatencyTimingsNV vkGetLatencyTimingsNV = NULL;
PFN_vkLatencySleepNV vkLatencySleepNV = NULL;
PFN_vkQueueNotifyOutOfBandNV vkQueueNotifyOutOfBandNV = NULL;
PFN_vkSetLatencyMarkerNV vkSetLatencyMarkerNV = NULL;
PFN_vkSetLatencySleepModeNV vkSetLatencySleepModeNV = NULL;
#endif /* defined(VK_NV_low_latency2) */
#if defined(VK_NV_memory_decompression)
PFN_vkCmdDecompressMemoryIndirectCountNV vkCmdDecompressMemoryIndirectCountNV = NULL;
PFN_vkCmdDecompressMemoryNV vkCmdDecompressMemoryNV = NULL;
#endif /* defined(VK_NV_memory_decompression) */
#if defined(VK_NV_mesh_shader)
PFN_vkCmdDrawMeshTasksIndirectNV vkCmdDrawMeshTasksIndirectNV = NULL;
PFN_vkCmdDrawMeshTasksNV vkCmdDrawMeshTasksNV = NULL;
#endif /* defined(VK_NV_mesh_shader) */
#if defined(VK_NV_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count))
PFN_vkCmdDrawMeshTasksIndirectCountNV vkCmdDrawMeshTasksIndirectCountNV = NULL;
#endif /* defined(VK_NV_mesh_shader) && (defined(VK_VERSION_1_2) || defined(VK_KHR_draw_indirect_count) || defined(VK_AMD_draw_indirect_count)) */
#if defined(VK_NV_optical_flow)
PFN_vkBindOpticalFlowSessionImageNV vkBindOpticalFlowSessionImageNV = NULL;
PFN_vkCmdOpticalFlowExecuteNV vkCmdOpticalFlowExecuteNV = NULL;
PFN_vkCreateOpticalFlowSessionNV vkCreateOpticalFlowSessionNV = NULL;
PFN_vkDestroyOpticalFlowSessionNV vkDestroyOpticalFlowSessionNV = NULL;
#endif /* defined(VK_NV_optical_flow) */
#if defined(VK_NV_partitioned_acceleration_structure)
PFN_vkCmdBuildPartitionedAccelerationStructuresNV vkCmdBuildPartitionedAccelerationStructuresNV = NULL;
PFN_vkGetPartitionedAccelerationStructuresBuildSizesNV vkGetPartitionedAccelerationStructuresBuildSizesNV = NULL;
#endif /* defined(VK_NV_partitioned_acceleration_structure) */
#if defined(VK_NV_ray_tracing)
PFN_vkBindAccelerationStructureMemoryNV vkBindAccelerationStructureMemoryNV = NULL;
PFN_vkCmdBuildAccelerationStructureNV vkCmdBuildAccelerationStructureNV = NULL;
PFN_vkCmdCopyAccelerationStructureNV vkCmdCopyAccelerationStructureNV = NULL;
PFN_vkCmdTraceRaysNV vkCmdTraceRaysNV = NULL;
PFN_vkCmdWriteAccelerationStructuresPropertiesNV vkCmdWriteAccelerationStructuresPropertiesNV = NULL;
PFN_vkCompileDeferredNV vkCompileDeferredNV = NULL;
PFN_vkCreateAccelerationStructureNV vkCreateAccelerationStructureNV = NULL;
PFN_vkCreateRayTracingPipelinesNV vkCreateRayTracingPipelinesNV = NULL;
PFN_vkDestroyAccelerationStructureNV vkDestroyAccelerationStructureNV = NULL;
PFN_vkGetAccelerationStructureHandleNV vkGetAccelerationStructureHandleNV = NULL;
PFN_vkGetAccelerationStructureMemoryRequirementsNV vkGetAccelerationStructureMemoryRequirementsNV = NULL;
PFN_vkGetRayTracingShaderGroupHandlesNV vkGetRayTracingShaderGroupHandlesNV = NULL;
#endif /* defined(VK_NV_ray_tracing) */
#if defined(VK_NV_scissor_exclusive) && VK_NV_SCISSOR_EXCLUSIVE_SPEC_VERSION >= 2
PFN_vkCmdSetExclusiveScissorEnableNV vkCmdSetExclusiveScissorEnableNV = NULL;
#endif /* defined(VK_NV_scissor_exclusive) && VK_NV_SCISSOR_EXCLUSIVE_SPEC_VERSION >= 2 */
#if defined(VK_NV_scissor_exclusive)
PFN_vkCmdSetExclusiveScissorNV vkCmdSetExclusiveScissorNV = NULL;
#endif /* defined(VK_NV_scissor_exclusive) */
#if defined(VK_NV_shading_rate_image)
PFN_vkCmdBindShadingRateImageNV vkCmdBindShadingRateImageNV = NULL;
PFN_vkCmdSetCoarseSampleOrderNV vkCmdSetCoarseSampleOrderNV = NULL;
PFN_vkCmdSetViewportShadingRatePaletteNV vkCmdSetViewportShadingRatePaletteNV = NULL;
#endif /* defined(VK_NV_shading_rate_image) */
#if defined(VK_OHOS_external_memory)
PFN_vkGetMemoryNativeBufferOHOS vkGetMemoryNativeBufferOHOS = NULL;
PFN_vkGetNativeBufferPropertiesOHOS vkGetNativeBufferPropertiesOHOS = NULL;
#endif /* defined(VK_OHOS_external_memory) */
#if defined(VK_OHOS_native_buffer)
PFN_vkAcquireImageOHOS vkAcquireImageOHOS = NULL;
PFN_vkGetSwapchainGrallocUsageOHOS vkGetSwapchainGrallocUsageOHOS = NULL;
PFN_vkQueueSignalReleaseImageOHOS vkQueueSignalReleaseImageOHOS = NULL;
#endif /* defined(VK_OHOS_native_buffer) */
#if defined(VK_QCOM_tile_memory_heap)
PFN_vkCmdBindTileMemoryQCOM vkCmdBindTileMemoryQCOM = NULL;
#endif /* defined(VK_QCOM_tile_memory_heap) */
#if defined(VK_QCOM_tile_properties)
PFN_vkGetDynamicRenderingTilePropertiesQCOM vkGetDynamicRenderingTilePropertiesQCOM = NULL;
PFN_vkGetFramebufferTilePropertiesQCOM vkGetFramebufferTilePropertiesQCOM = NULL;
#endif /* defined(VK_QCOM_tile_properties) */
#if defined(VK_QCOM_tile_shading)
PFN_vkCmdBeginPerTileExecutionQCOM vkCmdBeginPerTileExecutionQCOM = NULL;
PFN_vkCmdDispatchTileQCOM vkCmdDispatchTileQCOM = NULL;
PFN_vkCmdEndPerTileExecutionQCOM vkCmdEndPerTileExecutionQCOM = NULL;
#endif /* defined(VK_QCOM_tile_shading) */
#if defined(VK_QNX_external_memory_screen_buffer)
PFN_vkGetScreenBufferPropertiesQNX vkGetScreenBufferPropertiesQNX = NULL;
#endif /* defined(VK_QNX_external_memory_screen_buffer) */
#if defined(VK_VALVE_descriptor_set_host_mapping)
PFN_vkGetDescriptorSetHostMappingVALVE vkGetDescriptorSetHostMappingVALVE = NULL;
PFN_vkGetDescriptorSetLayoutHostMappingInfoVALVE vkGetDescriptorSetLayoutHostMappingInfoVALVE = NULL;
#endif /* defined(VK_VALVE_descriptor_set_host_mapping) */
#if (defined(VK_EXT_depth_clamp_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clamp_control))
PFN_vkCmdSetDepthClampRangeEXT vkCmdSetDepthClampRangeEXT = NULL;
#endif /* (defined(VK_EXT_depth_clamp_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clamp_control)) */
#if (defined(VK_EXT_extended_dynamic_state)) || (defined(VK_EXT_shader_object))
PFN_vkCmdBindVertexBuffers2EXT vkCmdBindVertexBuffers2EXT = NULL;
PFN_vkCmdSetCullModeEXT vkCmdSetCullModeEXT = NULL;
PFN_vkCmdSetDepthBoundsTestEnableEXT vkCmdSetDepthBoundsTestEnableEXT = NULL;
PFN_vkCmdSetDepthCompareOpEXT vkCmdSetDepthCompareOpEXT = NULL;
PFN_vkCmdSetDepthTestEnableEXT vkCmdSetDepthTestEnableEXT = NULL;
PFN_vkCmdSetDepthWriteEnableEXT vkCmdSetDepthWriteEnableEXT = NULL;
PFN_vkCmdSetFrontFaceEXT vkCmdSetFrontFaceEXT = NULL;
PFN_vkCmdSetPrimitiveTopologyEXT vkCmdSetPrimitiveTopologyEXT = NULL;
PFN_vkCmdSetScissorWithCountEXT vkCmdSetScissorWithCountEXT = NULL;
PFN_vkCmdSetStencilOpEXT vkCmdSetStencilOpEXT = NULL;
PFN_vkCmdSetStencilTestEnableEXT vkCmdSetStencilTestEnableEXT = NULL;
PFN_vkCmdSetViewportWithCountEXT vkCmdSetViewportWithCountEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state2)) || (defined(VK_EXT_shader_object))
PFN_vkCmdSetDepthBiasEnableEXT vkCmdSetDepthBiasEnableEXT = NULL;
PFN_vkCmdSetLogicOpEXT vkCmdSetLogicOpEXT = NULL;
PFN_vkCmdSetPatchControlPointsEXT vkCmdSetPatchControlPointsEXT = NULL;
PFN_vkCmdSetPrimitiveRestartEnableEXT vkCmdSetPrimitiveRestartEnableEXT = NULL;
PFN_vkCmdSetRasterizerDiscardEnableEXT vkCmdSetRasterizerDiscardEnableEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state2)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3)) || (defined(VK_EXT_shader_object))
PFN_vkCmdSetAlphaToCoverageEnableEXT vkCmdSetAlphaToCoverageEnableEXT = NULL;
PFN_vkCmdSetAlphaToOneEnableEXT vkCmdSetAlphaToOneEnableEXT = NULL;
PFN_vkCmdSetColorBlendEnableEXT vkCmdSetColorBlendEnableEXT = NULL;
PFN_vkCmdSetColorBlendEquationEXT vkCmdSetColorBlendEquationEXT = NULL;
PFN_vkCmdSetColorWriteMaskEXT vkCmdSetColorWriteMaskEXT = NULL;
PFN_vkCmdSetDepthClampEnableEXT vkCmdSetDepthClampEnableEXT = NULL;
PFN_vkCmdSetLogicOpEnableEXT vkCmdSetLogicOpEnableEXT = NULL;
PFN_vkCmdSetPolygonModeEXT vkCmdSetPolygonModeEXT = NULL;
PFN_vkCmdSetRasterizationSamplesEXT vkCmdSetRasterizationSamplesEXT = NULL;
PFN_vkCmdSetSampleMaskEXT vkCmdSetSampleMaskEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3)) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3) && (defined(VK_KHR_maintenance2) || defined(VK_VERSION_1_1))) || (defined(VK_EXT_shader_object))
PFN_vkCmdSetTessellationDomainOriginEXT vkCmdSetTessellationDomainOriginEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && (defined(VK_KHR_maintenance2) || defined(VK_VERSION_1_1))) || (defined(VK_EXT_shader_object)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_transform_feedback)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_transform_feedback))
PFN_vkCmdSetRasterizationStreamEXT vkCmdSetRasterizationStreamEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_transform_feedback)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_transform_feedback)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_conservative_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_conservative_rasterization))
PFN_vkCmdSetConservativeRasterizationModeEXT vkCmdSetConservativeRasterizationModeEXT = NULL;
PFN_vkCmdSetExtraPrimitiveOverestimationSizeEXT vkCmdSetExtraPrimitiveOverestimationSizeEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_conservative_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_conservative_rasterization)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_enable)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_enable))
PFN_vkCmdSetDepthClipEnableEXT vkCmdSetDepthClipEnableEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_enable)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_enable)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_sample_locations)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_sample_locations))
PFN_vkCmdSetSampleLocationsEnableEXT vkCmdSetSampleLocationsEnableEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_sample_locations)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_sample_locations)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_blend_operation_advanced)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_blend_operation_advanced))
PFN_vkCmdSetColorBlendAdvancedEXT vkCmdSetColorBlendAdvancedEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_blend_operation_advanced)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_blend_operation_advanced)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_provoking_vertex)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_provoking_vertex))
PFN_vkCmdSetProvokingVertexModeEXT vkCmdSetProvokingVertexModeEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_provoking_vertex)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_provoking_vertex)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_line_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_line_rasterization))
PFN_vkCmdSetLineRasterizationModeEXT vkCmdSetLineRasterizationModeEXT = NULL;
PFN_vkCmdSetLineStippleEnableEXT vkCmdSetLineStippleEnableEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_line_rasterization)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_line_rasterization)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_control))
PFN_vkCmdSetDepthClipNegativeOneToOneEXT vkCmdSetDepthClipNegativeOneToOneEXT = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_EXT_depth_clip_control)) || (defined(VK_EXT_shader_object) && defined(VK_EXT_depth_clip_control)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_clip_space_w_scaling)) || (defined(VK_EXT_shader_object) && defined(VK_NV_clip_space_w_scaling))
PFN_vkCmdSetViewportWScalingEnableNV vkCmdSetViewportWScalingEnableNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_clip_space_w_scaling)) || (defined(VK_EXT_shader_object) && defined(VK_NV_clip_space_w_scaling)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_viewport_swizzle)) || (defined(VK_EXT_shader_object) && defined(VK_NV_viewport_swizzle))
PFN_vkCmdSetViewportSwizzleNV vkCmdSetViewportSwizzleNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_viewport_swizzle)) || (defined(VK_EXT_shader_object) && defined(VK_NV_viewport_swizzle)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_fragment_coverage_to_color)) || (defined(VK_EXT_shader_object) && defined(VK_NV_fragment_coverage_to_color))
PFN_vkCmdSetCoverageToColorEnableNV vkCmdSetCoverageToColorEnableNV = NULL;
PFN_vkCmdSetCoverageToColorLocationNV vkCmdSetCoverageToColorLocationNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_fragment_coverage_to_color)) || (defined(VK_EXT_shader_object) && defined(VK_NV_fragment_coverage_to_color)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_framebuffer_mixed_samples)) || (defined(VK_EXT_shader_object) && defined(VK_NV_framebuffer_mixed_samples))
PFN_vkCmdSetCoverageModulationModeNV vkCmdSetCoverageModulationModeNV = NULL;
PFN_vkCmdSetCoverageModulationTableEnableNV vkCmdSetCoverageModulationTableEnableNV = NULL;
PFN_vkCmdSetCoverageModulationTableNV vkCmdSetCoverageModulationTableNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_framebuffer_mixed_samples)) || (defined(VK_EXT_shader_object) && defined(VK_NV_framebuffer_mixed_samples)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_shading_rate_image)) || (defined(VK_EXT_shader_object) && defined(VK_NV_shading_rate_image))
PFN_vkCmdSetShadingRateImageEnableNV vkCmdSetShadingRateImageEnableNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_shading_rate_image)) || (defined(VK_EXT_shader_object) && defined(VK_NV_shading_rate_image)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_representative_fragment_test)) || (defined(VK_EXT_shader_object) && defined(VK_NV_representative_fragment_test))
PFN_vkCmdSetRepresentativeFragmentTestEnableNV vkCmdSetRepresentativeFragmentTestEnableNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_representative_fragment_test)) || (defined(VK_EXT_shader_object) && defined(VK_NV_representative_fragment_test)) */
#if (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_coverage_reduction_mode)) || (defined(VK_EXT_shader_object) && defined(VK_NV_coverage_reduction_mode))
PFN_vkCmdSetCoverageReductionModeNV vkCmdSetCoverageReductionModeNV = NULL;
#endif /* (defined(VK_EXT_extended_dynamic_state3) && defined(VK_NV_coverage_reduction_mode)) || (defined(VK_EXT_shader_object) && defined(VK_NV_coverage_reduction_mode)) */
#if (defined(VK_EXT_host_image_copy)) || (defined(VK_EXT_image_compression_control))
PFN_vkGetImageSubresourceLayout2EXT vkGetImageSubresourceLayout2EXT = NULL;
#endif /* (defined(VK_EXT_host_image_copy)) || (defined(VK_EXT_image_compression_control)) */
#if (defined(VK_EXT_shader_object)) || (defined(VK_EXT_vertex_input_dynamic_state))
PFN_vkCmdSetVertexInputEXT vkCmdSetVertexInputEXT = NULL;
#endif /* (defined(VK_EXT_shader_object)) || (defined(VK_EXT_vertex_input_dynamic_state)) */
#if (defined(VK_KHR_descriptor_update_template) && defined(VK_KHR_push_descriptor)) || (defined(VK_KHR_push_descriptor) && (defined(VK_VERSION_1_1) || defined(VK_KHR_descriptor_update_template)))
PFN_vkCmdPushDescriptorSetWithTemplateKHR vkCmdPushDescriptorSetWithTemplateKHR = NULL;
#endif /* (defined(VK_KHR_descriptor_update_template) && defined(VK_KHR_push_descriptor)) || (defined(VK_KHR_push_descriptor) && (defined(VK_VERSION_1_1) || defined(VK_KHR_descriptor_update_template))) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
PFN_vkGetDeviceGroupPresentCapabilitiesKHR vkGetDeviceGroupPresentCapabilitiesKHR = NULL;
PFN_vkGetDeviceGroupSurfacePresentModesKHR vkGetDeviceGroupSurfacePresentModesKHR = NULL;
#endif /* (defined(VK_KHR_device_group) && defined(VK_KHR_surface)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1)) */
#if (defined(VK_KHR_device_group) && defined(VK_KHR_swapchain)) || (defined(VK_KHR_swapchain) && defined(VK_VERSION_1_1))
PFN_vkAcquireNextImage2KHR vkAcquireNextImage2KHR = NULL;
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
    gpu_image_destroy(&state.depth_image);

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

static VkImageViewCreateInfo vk_make_image_view_create_info(VkImage image, VkFormat format, VkImageAspectFlags aspect_mask)
{
    return (VkImageViewCreateInfo){
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = image,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D,
        .format           = format,
        .components       = {
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange = vk_make_image_subresource_range_all(aspect_mask),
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

static VkRenderingAttachmentInfo vk_make_rendering_depth_attachment_info(
    VkImageView image_view,
    float* depth_clear_value,
    VkImageLayout image_layout)
{
    VkRenderingAttachmentInfo info = (VkRenderingAttachmentInfo){
        .sType          = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView      = image_view,
        .imageLayout    = image_layout,
        .loadOp         = depth_clear_value ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp        = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue    = {
            .depthStencil = {
                .depth = depth_clear_value ? *depth_clear_value : 0.0f,
            },
        },
    };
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
        .pStencilAttachment      = NULL,
    };
}

static VkPipelineLayoutCreateInfo vk_make_pipeline_layout_create_info(
    VkDescriptorSetLayout* set_layouts,
    uint32_t set_layout_count,
    VkPushConstantRange* push_constant_ranges,
    uint32_t push_constant_range_count)
{
    return (VkPipelineLayoutCreateInfo){
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = set_layout_count,
        .pSetLayouts            = set_layouts,
        .pushConstantRangeCount = push_constant_range_count,
        .pPushConstantRanges    = push_constant_ranges,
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
        vkGetPhysicalDeviceSurfaceFormatsKHR(state.physical_device, state.surface, &format_count, NULL));
    if (format_count == 0) {
        ERR("VULKAN: No surface formats found");
        return false;
    }
    uint32_t present_mode_count = 0;
    VK_CHECK_RET_FALSE(
        vkGetPhysicalDeviceSurfacePresentModesKHR(state.physical_device, state.surface, &present_mode_count, NULL));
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
    VK_CHECK_RET_FALSE(vkGetSwapchainImagesKHR(state.device, new_swapchain, &new_image_count, NULL));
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

    VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
    state.depth_image = gpu_image_create_2d(
        state.swapchain_extent.width, state.swapchain_extent.height,
        depth_format,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (!state.depth_image.handle) {
        vk_destroy_swapchain();
        return false;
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
            VK_CHECK(vkEnumerateInstanceLayerProperties(&layer_count, NULL));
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
        VK_CHECK(vkEnumeratePhysicalDevices(state.instance, &gpu_count, NULL));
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
        vkGetPhysicalDeviceQueueFamilyProperties(state.physical_device, &queue_family_count, NULL);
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
            .pEnabledFeatures        = NULL,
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

    {
        // For now, create a single descriptor pool for the whole application
        VkDescriptorPoolSize pool_sizes[] = {
            { VK_DESCRIPTOR_TYPE_SAMPLER, 1000 },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000 },
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000 },
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000 },
            { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000 },
            { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000 },
        };

        VkDescriptorPoolCreateInfo dp_ci = {
            .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets       = 1000 * COUNTOF(pool_sizes),
            .poolSizeCount = COUNTOF(pool_sizes),
            .pPoolSizes    = pool_sizes,
        };

        VK_CHECK_RET_FALSE(vkCreateDescriptorPool(state.device, &dp_ci, state.alloc_cb, &state.descriptor_pool));
    }

    {
        // Skinned mesh set
        VkDescriptorSetLayoutBinding skinned_mesh_layout_bindings[] = {
            {
                .binding            = 0,
                .descriptorType     = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount    = 1,
                .stageFlags         = VK_SHADER_STAGE_VERTEX_BIT,
                .pImmutableSamplers = NULL,
            },
        };

        VkDescriptorSetLayoutCreateInfo descriptor_set_layout_ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = COUNTOF(skinned_mesh_layout_bindings),
            .pBindings    = skinned_mesh_layout_bindings,
        };
        VK_CHECK_RET_FALSE(vkCreateDescriptorSetLayout(
            state.device,
            &descriptor_set_layout_ci,
            state.alloc_cb,
            &state.joints_descriptor_set_layout));
        VkDescriptorSetAllocateInfo ds_ai = {
            .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool     = state.descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts        = &state.joints_descriptor_set_layout,
        };
        vkAllocateDescriptorSets(
            state.device,
            &ds_ai,
            &state.joints_descriptor_set);
    }

    {
        // Scene data. We allocate it once here to avoid doing it multiple times later.
        VkDescriptorSetLayoutBinding scene_data_layout_bindings[] = {
            {
                .binding            = 0,
                .descriptorType     = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .descriptorCount    = 1,
                .stageFlags         = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                .pImmutableSamplers = NULL,
            },
        };

        VkDescriptorSetLayoutCreateInfo descriptor_set_layout_ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = COUNTOF(scene_data_layout_bindings),
            .pBindings    = scene_data_layout_bindings,
        };
        VK_CHECK_RET_FALSE(vkCreateDescriptorSetLayout(
            state.device,
            &descriptor_set_layout_ci,
            state.alloc_cb,
            &state.scene_descriptor_set_layout));

        VkDescriptorSetAllocateInfo ds_ai = {
            .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool     = state.descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts        = &state.scene_descriptor_set_layout,
        };

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            VK_CHECK_RET_FALSE(vkAllocateDescriptorSets(
                state.device,
                &ds_ai,
                &state.frames[i].scene_descriptor_set));
        }

        // Create a single buffer to hold all scene data
        state.scene_info_buffer = gpu_buffer_create(
            sizeof(Scene_Info) * MAX_FRAMES_IN_FLIGHT,
            GPU_BUFFER_USAGE_UNIFORM_BUFFER,
            GPU_BUFFER_MEMORY_USAGE_CPU_TO_GPU);

        // Update all the descriptor sets to point to the correct offset in the
        // scene info buffer.
        VkWriteDescriptorSet write_ds[MAX_FRAMES_IN_FLIGHT];

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            VkDescriptorBufferInfo buffer_info = {
                .buffer = state.scene_info_buffer.buffer,
                .offset = sizeof(Scene_Info) * i,
                .range  = sizeof(Scene_Info),
            };
            write_ds[i] = (VkWriteDescriptorSet){
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = state.frames[i].scene_descriptor_set,
                .dstBinding      = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo     = &buffer_info,
            };
        }

        vkUpdateDescriptorSets(state.device, MAX_FRAMES_IN_FLIGHT, write_ds, 0, NULL);
    }

    return true;
}

static void vk_shutdown(void)
{
    if (state.device) {
        vkDeviceWaitIdle(state.device);
    }

    gpu_buffer_destroy(&state.joint_matrix_buffer);
    gpu_buffer_destroy(&state.mesh_staging_buffer);
    gpu_buffer_destroy(&state.scene_info_buffer);

    if (state.scene_descriptor_set_layout)
        vkDestroyDescriptorSetLayout(state.device, state.scene_descriptor_set_layout, state.alloc_cb);

    if (state.joints_descriptor_set_layout)
        vkDestroyDescriptorSetLayout(state.device, state.joints_descriptor_set_layout, state.alloc_cb);

    if (state.descriptor_pool)
        vkDestroyDescriptorPool(state.device, state.descriptor_pool, state.alloc_cb);

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        if (state.frames[i].render_fence) {
            vkDestroyFence(state.device, state.frames[i].render_fence, state.alloc_cb);
            vkDestroySemaphore(state.device, state.frames[i].swapchain_image_acquired_semaphore, state.alloc_cb);
            state.frames[i].render_fence = VK_NULL_HANDLE;
        }
    }

    if (state.command_pool)
        vkDestroyCommandPool(state.device, state.command_pool, state.alloc_cb);

    vk_destroy_swapchain();

    if (state.device)
        vkDestroyDevice(state.device, state.alloc_cb);

    if (state.surface)
        vkDestroySurfaceKHR(state.instance, state.surface, state.alloc_cb);

    if (state.debug_messenger)
        vkDestroyDebugUtilsMessengerEXT(state.instance, state.debug_messenger, state.alloc_cb);

    if (state.instance)
        vkDestroyInstance(state.instance, state.alloc_cb);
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
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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

#define MAX_JOINTS_PER_FRAME 256

static int update_joints_buffer(void)
{
    // @TODO: This would be incorrect if the number of bones changes dynamically.
    // We need to keep track of the maximum number of bones over all the in-flight
    // frames.
    size_t total_bone_count = 0;
    for (size_t i = 0; i < state.skinned_mesh_count; ++i) {
        total_bone_count += state.skins[i].joint_count;
    }
    ASSERT(total_bone_count <= MAX_JOINTS_PER_FRAME);

    size_t buffer_size = sizeof(Mat4) * MAX_JOINTS_PER_FRAME * MAX_FRAMES_IN_FLIGHT;
    if (state.joint_matrix_buffer.size < buffer_size) {
        if (state.joint_matrix_buffer.buffer) {
            gpu_buffer_destroy(&state.joint_matrix_buffer);
        }
        state.joint_matrix_buffer = gpu_buffer_create(
            buffer_size,
            GPU_BUFFER_USAGE_STORAGE_BUFFER,
            GPU_BUFFER_MEMORY_USAGE_CPU_TO_GPU);

        // Update skinned mesh descriptor set
        VkDescriptorBufferInfo buffer_info = {
            .buffer = state.joint_matrix_buffer.buffer,
            .offset = 0,
            .range  = state.joint_matrix_buffer.size,
        };
        VkWriteDescriptorSet write_ds[] = {
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = state.joints_descriptor_set,
                .dstBinding      = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo     = &buffer_info,
            },
        };
        vkUpdateDescriptorSets(state.device, COUNTOF(write_ds), write_ds, 0, NULL);
    }

    int frame_index = (state.frame_count - 1) % MAX_FRAMES_IN_FLIGHT;

    Mat4 *joint_matrices = (Mat4 *)gpu_buffer_map(&state.joint_matrix_buffer) + frame_index * MAX_JOINTS_PER_FRAME;
    size_t joint_offset = 0;
    for (size_t i = 0; i < state.skinned_mesh_count; ++i) {
        Skin *skin = &state.skins[i];
        for (size_t j = 0; j < skin->joint_count; ++j) {
            Mat4 inverse_bind_matrix = skin->inverse_bind_matrices[j];
            Mat4 joint_matrix = skin->joint_matrices[j];
            (void)(inverse_bind_matrix);
            Mat4 final_matrix = mat4_mul_mat4(&joint_matrix, &inverse_bind_matrix);
            joint_matrices[joint_offset + j] = final_matrix;
            // fprintf(
            //     stderr,
            //     "> | % .3f % .3f % .3f % .3f |\n"
            //     "> | % .3f % .3f % .3f % .3f |\n"
            //     "> | % .3f % .3f % .3f % .3f |\n"
            //     "> | % .3f % .3f % .3f % .3f |\n\n",
            //     final_matrix.i.x, final_matrix.j.x, final_matrix.k.x, final_matrix.t.x,
            //     final_matrix.i.y, final_matrix.j.y, final_matrix.k.y, final_matrix.t.y,
            //     final_matrix.i.z, final_matrix.j.z, final_matrix.k.z, final_matrix.t.z,
            //     final_matrix.i.w, final_matrix.j.w, final_matrix.k.w, final_matrix.t.w);
        }
        joint_offset += skin->joint_count;
    }
    gpu_buffer_unmap(&state.joint_matrix_buffer);

    return 0;
}

static void vk_draw_geometry(void)
{
    uint64_t frame_index = (state.frame_count - 1) % MAX_FRAMES_IN_FLIGHT;
    Vk_Frame_Data *frame = &state.frames[frame_index];
    VkCommandBuffer cmd = frame->command_buffer;

    vk_transition_image(cmd, state.swapchain_images[frame->image_index], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    vk_transition_image(cmd, state.depth_image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

    VkRenderingAttachmentInfo color_attachment = vk_make_rendering_attachment_info(
        state.swapchain_image_views[frame->image_index],
        NULL,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    float depth_clear_value = 0.0f;
    VkRenderingAttachmentInfo depth_attachment = vk_make_rendering_depth_attachment_info(
        state.depth_image.view,
        &depth_clear_value,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    VkRenderingInfo rendering_info = vk_make_rendering_info(state.swapchain_extent, &color_attachment, 1, &depth_attachment);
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

    // Update scene info buffer for this frame
    Scene_Info *scene_info = (Scene_Info *)gpu_buffer_map(&state.scene_info_buffer) + frame_index;
    scene_info->view_matrix     = state.view_matrix;
    scene_info->proj_matrix     = state.proj_matrix;
    scene_info->vp_matrix       = mat4_mul_mat4(&state.proj_matrix, &state.view_matrix);
    gpu_buffer_unmap(&state.scene_info_buffer);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, state.triangle_pipeline.handle);
    vkCmdDraw(cmd, 3, 1, 0, 0);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, state.mesh_pipeline.handle);
    vkCmdBindDescriptorSets(
        cmd,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        state.mesh_pipeline.layout,
        0, 1, &frame->scene_descriptor_set,
        0, NULL);

    for (size_t mi = 0; mi < state.mesh_count; ++mi) {
        VkBuffer vertex_buffers[] = { state.meshes[mi].vertex_buffer.buffer };
        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(cmd, 0, 1, vertex_buffers, offsets);
        vkCmdBindIndexBuffer(cmd, state.meshes[mi].index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

        vkCmdPushConstants(
            cmd, state.mesh_pipeline.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), &state.meshes[mi].model_matrix);

        vkCmdDrawIndexed(cmd, state.meshes[mi].index_count, 1, 0, 0, 0);
    }

    uint32_t joint_offset = (uint32_t)update_joints_buffer();

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, state.skinned_mesh_pipeline.handle);
    VkDescriptorSet sets_to_bind[] = { frame->scene_descriptor_set, state.joints_descriptor_set };

    vkCmdBindDescriptorSets(
        cmd,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        state.skinned_mesh_pipeline.layout,
        0, COUNTOF(sets_to_bind), sets_to_bind,
        0, NULL);

    for (size_t mi = 0; mi < state.skinned_mesh_count; ++mi) {
        VkBuffer vertex_buffers[] = { state.skinned_meshes[mi].vertex_buffer.buffer };
        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(cmd, 0, 1, vertex_buffers, offsets);
        vkCmdBindIndexBuffer(cmd, state.skinned_meshes[mi].index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

        Skinned_Mesh_Push_Constant skinned_push_constant;

        skinned_push_constant.model_matrix = state.skinned_meshes[mi].model_matrix;
        skinned_push_constant.joint_offset = joint_offset;
        joint_offset += state.skins[mi].joint_count;

        vkCmdPushConstants(
            cmd, state.skinned_mesh_pipeline.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(skinned_push_constant), &skinned_push_constant);

        vkCmdDrawIndexed(cmd, state.skinned_meshes[mi].index_count, 1, 0, 0, 0);
    }

    vkCmdEndRendering(cmd);
}

static bool file_read_all(const char *filename, uint8_t **data, size_t *out_size)
{
    FILE *f = fopen(filename, "rb");
    if (!f) {
        return false;
    }

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);

    uint8_t *buffer = malloc(size);
    if (fread(buffer, 1, size, f) != (size_t)size) {
        free(buffer);
        fclose(f);
        return false;
    }

    fclose(f);
    *data     = buffer;
    *out_size = (size_t)size;
    return true;
}

static void file_free_data(uint8_t *data)
{
    free(data);
}

static void pipeline_builder_init(Pipeline_Builder *builder)
{
    memset(builder, 0, sizeof(Pipeline_Builder));
    builder->input_assembly.sType                  = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    builder->input_assembly.topology               = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    builder->input_assembly.primitiveRestartEnable = VK_FALSE;
    builder->vertex_binding_count                  = 0;
    builder->vertex_attribute_count                = 0;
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
    vertex_input.vertexBindingDescriptionCount   = builder->vertex_binding_count;
    vertex_input.pVertexBindingDescriptions      = builder->vertex_binding;
    vertex_input.vertexAttributeDescriptionCount = builder->vertex_attribute_count;
    vertex_input.pVertexAttributeDescriptions    = builder->vertex_attributes;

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

static void pipeline_builder_reset_vertex_input(Pipeline_Builder *builder)
{
    builder->vertex_binding_count   = 0;
    builder->vertex_attribute_count = 0;
}

static void pipeline_builder_add_vertex_input(
    Pipeline_Builder *builder,
    VkVertexInputBindingDescription binding_desc,
    VkVertexInputAttributeDescription* attribute_descs,
    uint32_t attribute_count)
{
    ASSERT(builder->vertex_binding_count < PIPELINE_MAX_VERTEX_BINDINGS);
    ASSERT(builder->vertex_attribute_count + attribute_count <= PIPELINE_MAX_VERTEX_ATTRIBUTES);
    builder->vertex_binding[builder->vertex_binding_count++] = binding_desc;
    for (uint32_t i = 0; i < attribute_count; ++i) {
        builder->vertex_attributes[builder->vertex_attribute_count++] = attribute_descs[i];
    }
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
    builder->multisample.pSampleMask            = NULL;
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

static void pipeline_builder_enable_depth_test(Pipeline_Builder *builder, VkCompareOp compare_op)
{
    builder->depth_stencil.depthTestEnable       = VK_TRUE;
    builder->depth_stencil.depthWriteEnable      = VK_TRUE;
    builder->depth_stencil.depthCompareOp        = compare_op;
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

    uint8_t *code_buffer = NULL;
    if (!file_read_all(filepath, &code_buffer, &code_size)) {
        ERR("VULKAN: Failed to read shader file: %s", filepath);
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo sm_ci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code_size,
        .pCode    = (const uint32_t*)code_buffer,
    };

    VkShaderModule shader_module;
    if (vkCreateShaderModule(device, &sm_ci, NULL, &shader_module) != VK_SUCCESS) {
        ERR("VULKAN: Failed to create shader module for file: %s", filepath);
    }

    file_free_data(code_buffer);
    return shader_module;
}

static void shader_module_destroy(VkDevice device, VkShaderModule shader_module)
{
    vkDestroyShaderModule(device, shader_module, NULL);
}

static uint32_t vk_find_memory_type(VkPhysicalDevice physical_device, uint32_t type_filter, VkMemoryPropertyFlags properties)
{
    VkPhysicalDeviceMemoryProperties mem_properties;
    vkGetPhysicalDeviceMemoryProperties(physical_device, &mem_properties);

    for (uint32_t i = 0; i < mem_properties.memoryTypeCount; ++i) {
        if ((type_filter & (1 << i)) &&
            (mem_properties.memoryTypes[i].propertyFlags & properties) == properties)
        {
            return i;
        }
    }
    return UINT32_MAX;
}

static GPU_Buffer gpu_buffer_create(size_t size, GPU_Buffer_Usage_Flags usage, GPU_Buffer_Memory_Usage memory_usage)
{
    VkBufferUsageFlags usage_flags = 0;
    VkMemoryPropertyFlags memory_property_flags = 0;

    // @TODO: On certain platforms with unified memory, we might not want to have
    // a staging buffer and a GPU-only buffer.
    // For now, assume PC and discrete GPUs.

    if (memory_usage == GPU_BUFFER_MEMORY_USAGE_GPU_ONLY) {
        usage_flags = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    else if ((usage & (GPU_BUFFER_USAGE_UNIFORM_BUFFER | GPU_BUFFER_USAGE_STORAGE_BUFFER)) == 0) {
        usage_flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    }

    if (usage & GPU_BUFFER_USAGE_VERTEX_BUFFER)  { usage_flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;  }
    if (usage & GPU_BUFFER_USAGE_INDEX_BUFFER)   { usage_flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;   }
    if (usage & GPU_BUFFER_USAGE_UNIFORM_BUFFER) { usage_flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT; }
    if (usage & GPU_BUFFER_USAGE_STORAGE_BUFFER) { usage_flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; }

    switch (memory_usage) {
        case GPU_BUFFER_MEMORY_USAGE_GPU_ONLY:
            memory_property_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            break;
        case GPU_BUFFER_MEMORY_USAGE_CPU_TO_GPU:
            memory_property_flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
        case GPU_BUFFER_MEMORY_USAGE_GPU_TO_CPU:
        case GPU_BUFFER_MEMORY_USAGE_CPU_READ_WRITE:
            memory_property_flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            break;
        default:
            ASSERT(false && "Invalid GPU_Buffer_Memory_Usage");
            break;
    }


    VkBufferCreateInfo buffer_ci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = size,
        .usage       = usage_flags,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    VkBuffer buffer;
    VkResult res = vkCreateBuffer(state.device, &buffer_ci, state.alloc_cb, &buffer);
    if (res != VK_SUCCESS) {
        ERR("VULKAN: Failed to create GPU buffer");
        return (GPU_Buffer){0};
    }

    VkMemoryRequirements mem_reqs;
    vkGetBufferMemoryRequirements(state.device, buffer, &mem_reqs);
    uint32_t mem_type_index = vk_find_memory_type(state.physical_device, mem_reqs.memoryTypeBits, memory_property_flags);
    if (mem_type_index == UINT32_MAX) {
        ERR("VULKAN: Failed to find suitable memory type for GPU buffer");
        vkDestroyBuffer(state.device, buffer, state.alloc_cb);
        return (GPU_Buffer){0};
    }

    VkMemoryAllocateInfo mem_ai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mem_reqs.size,
        .memoryTypeIndex = mem_type_index,
    };
    VkDeviceMemory buffer_memory;
    res = vkAllocateMemory(state.device, &mem_ai, state.alloc_cb, &buffer_memory);
    if (res != VK_SUCCESS) {
        ERR("VULKAN: Failed to allocate memory for GPU buffer");
        vkDestroyBuffer(state.device, buffer, state.alloc_cb);
        return (GPU_Buffer){0};
    }

    vkBindBufferMemory(state.device, buffer, buffer_memory, 0);
    return (GPU_Buffer){
        .buffer = buffer,
        .memory = buffer_memory,
        .size   = size,
    };
}

static void gpu_buffer_destroy(GPU_Buffer *buffer)
{
    buffer->size = 0;
    if (buffer->memory) {
        vkFreeMemory(state.device, buffer->memory, state.alloc_cb);
        buffer->memory = VK_NULL_HANDLE;
    }
    if (buffer->buffer) {
        vkDestroyBuffer(state.device, buffer->buffer, state.alloc_cb);
        buffer->buffer = VK_NULL_HANDLE;
    }
}

static void *gpu_buffer_map(GPU_Buffer *buffer)
{
    void *data = NULL;
    VK_CHECK_RET(vkMapMemory(state.device, buffer->memory, 0, buffer->size, 0, &data), NULL);
    return data;
}

static void gpu_buffer_unmap(GPU_Buffer *buffer)
{
    vkUnmapMemory(state.device, buffer->memory);
}

static GPU_Image gpu_image_create_2d(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage)
{
    VkImageCreateInfo image_ci = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = format,
        .extent        = { width, height, 1 },
        .mipLevels     = 1,
        .arrayLayers   = 1,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    VkImage image;
    VK_CHECK_RET(vkCreateImage(state.device, &image_ci, state.alloc_cb, &image), (GPU_Image){0});

    VkMemoryRequirements mem_reqs;
    vkGetImageMemoryRequirements(state.device, image, &mem_reqs);
    uint32_t mem_type_index = vk_find_memory_type(
        state.physical_device,
        mem_reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type_index == UINT32_MAX) {
        ERR("VULKAN: Failed to find suitable memory type for GPU image");
        vkDestroyImage(state.device, image, state.alloc_cb);
        return (GPU_Image){0};
    }

    VkMemoryAllocateInfo mem_ai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mem_reqs.size,
        .memoryTypeIndex = mem_type_index,
    };

    VkDeviceMemory image_memory;
    VK_CHECK_RET(vkAllocateMemory(state.device, &mem_ai, state.alloc_cb, &image_memory), (GPU_Image){0});
    vkBindImageMemory(state.device, image, image_memory, 0);

    VkImageAspectFlags aspect_mask = 0;
    switch (format) {
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D16_UNORM:
            aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
            break;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
            aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            break;

        default:
            aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            break;
    }

    VkImageViewCreateInfo image_view_ci = vk_make_image_view_create_info(image, format, aspect_mask);

    VkImageView image_view;
    if (vkCreateImageView(state.device, &image_view_ci, state.alloc_cb, &image_view) != VK_SUCCESS) {
        ERR("VULKAN: Failed to create image view for GPU image");
        vkFreeMemory(state.device, image_memory, state.alloc_cb);
        vkDestroyImage(state.device, image, state.alloc_cb);
        return (GPU_Image){0};
    }

    return (GPU_Image){
        .handle  = image,
        .memory = image_memory,
        .view   = image_view,
        .format = format,
        .width  = width,
        .height = height,
        .depth  = 1,
    };
}

static void gpu_image_destroy(GPU_Image *image)
{
    if (image->view) {
        vkDestroyImageView(state.device, image->view, state.alloc_cb);
        image->view = VK_NULL_HANDLE;
    }
    if (image->memory) {
        vkFreeMemory(state.device, image->memory, state.alloc_cb);
        image->memory = VK_NULL_HANDLE;
    }
    if (image->handle) {
        vkDestroyImage(state.device, image->handle, state.alloc_cb);
        image->handle = VK_NULL_HANDLE;
    }
}

static bool pipelines_init(void)
{
    Pipeline_Builder pipeline_builder;
    pipeline_builder_init(&pipeline_builder);

    {
        // Hard-coded triangle pipeline
        VkShaderModule vert_shader_module = shader_module_create(state.device, "triangle.vert");
        VkShaderModule frag_shader_module = shader_module_create(state.device, "triangle.frag");
        ASSERT(vert_shader_module);
        ASSERT(frag_shader_module);

        VkPipelineLayoutCreateInfo pipeline_layout_ci = vk_make_pipeline_layout_create_info(NULL, 0, NULL, 0);
        VkPipelineLayout triangle_pipeline_layout;
        VK_CHECK_RET_FALSE(
            vkCreatePipelineLayout(state.device, &pipeline_layout_ci, state.alloc_cb, &triangle_pipeline_layout));

        pipeline_builder_set_graphics_shader_stages(&pipeline_builder, vert_shader_module, frag_shader_module);
        pipeline_builder_set_layout(&pipeline_builder, triangle_pipeline_layout);
        pipeline_builder_set_input_topology(&pipeline_builder, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        pipeline_builder_set_polygon_mode(&pipeline_builder, VK_POLYGON_MODE_FILL);
        pipeline_builder_set_cull_mode(&pipeline_builder, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        pipeline_builder_set_multisampline_none(&pipeline_builder);
        pipeline_builder_disable_blending(&pipeline_builder);
        pipeline_builder_set_color_attachment_format(&pipeline_builder, state.swapchain_image_format);
        pipeline_builder_enable_depth_test(&pipeline_builder, VK_COMPARE_OP_GREATER);
        pipeline_builder_set_depth_format(&pipeline_builder, state.depth_image.format);

        VkPipeline triangle_pipeline = pipeline_builder_build(&pipeline_builder, state.device);
        if (triangle_pipeline == VK_NULL_HANDLE) {
            return false;
        }

        shader_module_destroy(state.device, frag_shader_module);
        shader_module_destroy(state.device, vert_shader_module);

        state.triangle_pipeline.handle = triangle_pipeline;
        state.triangle_pipeline.layout = triangle_pipeline_layout;
    }

    {
        // Mesh pipeline
        VkShaderModule vert_shader_module = shader_module_create(state.device, "mesh.vert");
        VkShaderModule frag_shader_module = shader_module_create(state.device, "mesh.frag");
        ASSERT(vert_shader_module);
        ASSERT(frag_shader_module);

        VkPushConstantRange push_constant_range = {
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
            .offset     = 0,
            .size       = sizeof(Mat4),
        };

        VkPipelineLayoutCreateInfo pipeline_layout_ci = vk_make_pipeline_layout_create_info(
            &state.scene_descriptor_set_layout, 1,
            &push_constant_range, 1);

        VkPipelineLayout mesh_pipeline_layout;
        VK_CHECK_RET_FALSE(
            vkCreatePipelineLayout(state.device, &pipeline_layout_ci, state.alloc_cb, &mesh_pipeline_layout));

        pipeline_builder_set_layout(&pipeline_builder, mesh_pipeline_layout);
        pipeline_builder_set_graphics_shader_stages(&pipeline_builder, vert_shader_module, frag_shader_module);
        pipeline_builder_set_cull_mode(&pipeline_builder, VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        pipeline_builder_add_vertex_input(
            &pipeline_builder,
            (VkVertexInputBindingDescription){
                .binding   = 0,
                .stride    = sizeof(Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            },
            (VkVertexInputAttributeDescription[]){
                {
                    .location = 0,
                    .binding  = 0,
                    .format   = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset   = offsetof(Vertex, position),
                },
                {
                    .location = 1,
                    .binding  = 0,
                    .format   = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset   = offsetof(Vertex, color),
                },
            },
            2);

        VkPipeline mesh_pipeline = pipeline_builder_build(&pipeline_builder, state.device);
        if (mesh_pipeline == VK_NULL_HANDLE) {
            return false;
        }

        shader_module_destroy(state.device, frag_shader_module);
        shader_module_destroy(state.device, vert_shader_module);

        state.mesh_pipeline.handle = mesh_pipeline;
        state.mesh_pipeline.layout = mesh_pipeline_layout;
    }

    {
        // Skinned mesh pipeline
        VkShaderModule vert_shader_module = shader_module_create(state.device, "skinned-mesh.vert");
        VkShaderModule frag_shader_module = shader_module_create(state.device, "mesh.frag");
        ASSERT(vert_shader_module);
        ASSERT(frag_shader_module);

        VkPushConstantRange push_constant_range = {
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
            .offset     = 0,
            .size       = sizeof(Skinned_Mesh_Push_Constant),
        };

        VkDescriptorSetLayout scene_descriptor_set_layouts[] = {
            state.scene_descriptor_set_layout,
            state.joints_descriptor_set_layout,
        };

        VkPipelineLayoutCreateInfo pipeline_layout_ci = vk_make_pipeline_layout_create_info(
            scene_descriptor_set_layouts, COUNTOF(scene_descriptor_set_layouts),
            &push_constant_range, 1);

        VkPipelineLayout mesh_pipeline_layout;
        VK_CHECK_RET_FALSE(
            vkCreatePipelineLayout(state.device, &pipeline_layout_ci, state.alloc_cb, &mesh_pipeline_layout));

        pipeline_builder_set_layout(&pipeline_builder, mesh_pipeline_layout);
        pipeline_builder_set_graphics_shader_stages(&pipeline_builder, vert_shader_module, frag_shader_module);
        pipeline_builder_set_cull_mode(&pipeline_builder, VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        pipeline_builder_reset_vertex_input(&pipeline_builder);
        pipeline_builder_add_vertex_input(
            &pipeline_builder,
            (VkVertexInputBindingDescription){
                .binding   = 0,
                .stride    = sizeof(Skinned_Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            },
            (VkVertexInputAttributeDescription[]){
                {
                    .location = 0,
                    .binding  = 0,
                    .format   = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset   = offsetof(Skinned_Vertex, base.position),
                },
                {
                    .location = 1,
                    .binding  = 0,
                    .format   = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset   = offsetof(Skinned_Vertex, base.color),
                },
                {
                    .location = 2,
                    .binding  = 0,
                    .format   = VK_FORMAT_R16G16B16A16_UINT,
                    .offset   = offsetof(Skinned_Vertex, joint_indices),
                },
                {
                    .location = 3,
                    .binding  = 0,
                    .format   = VK_FORMAT_R32G32B32A32_SFLOAT,
                    .offset   = offsetof(Skinned_Vertex, joint_weights),
                },
            },
            4);

        VkPipeline mesh_pipeline = pipeline_builder_build(&pipeline_builder, state.device);
        if (mesh_pipeline == VK_NULL_HANDLE) {
            return false;
        }

        shader_module_destroy(state.device, frag_shader_module);
        shader_module_destroy(state.device, vert_shader_module);

        state.skinned_mesh_pipeline.handle = mesh_pipeline;
        state.skinned_mesh_pipeline.layout = mesh_pipeline_layout;
    }
    return true;
}

static void pipelines_shutdown(void)
{
    vkQueueWaitIdle(state.graphics_queue);

    vkDestroyPipeline(state.device, state.triangle_pipeline.handle, state.alloc_cb);
    vkDestroyPipelineLayout(state.device, state.triangle_pipeline.layout, state.alloc_cb);
    vkDestroyPipeline(state.device, state.mesh_pipeline.handle, state.alloc_cb);
    vkDestroyPipelineLayout(state.device, state.mesh_pipeline.layout, state.alloc_cb);
    vkDestroyPipeline(state.device, state.skinned_mesh_pipeline.handle, state.alloc_cb);
    vkDestroyPipelineLayout(state.device, state.skinned_mesh_pipeline.layout, state.alloc_cb);
}

static bool create_gpu_mesh(size_t vertex_size,
                            const Vertex* vertices, size_t vertex_count,
                            const uint32_t* indices, size_t index_count,
                            Mesh* out_mesh)
{
    if (vertex_count == 0 || index_count == 0) {
        ERR("create_gpu_mesh: No vertex or index data provided");
        return false;
    }

    size_t staging_size = (vertex_size * vertex_count) + (sizeof(uint32_t) * index_count);
    if (staging_size > state.mesh_staging_buffer.size) {
        gpu_buffer_destroy(&state.mesh_staging_buffer);
        state.mesh_staging_buffer = gpu_buffer_create(staging_size, 0, GPU_BUFFER_MEMORY_USAGE_CPU_TO_GPU);
    }

    GPU_Buffer vertex_buffer = gpu_buffer_create(
        vertex_size * vertex_count,
        GPU_BUFFER_USAGE_VERTEX_BUFFER,
        GPU_BUFFER_MEMORY_USAGE_GPU_ONLY);
    GPU_Buffer index_buffer = gpu_buffer_create(
        sizeof(uint32_t) * index_count,
        GPU_BUFFER_USAGE_INDEX_BUFFER,
        GPU_BUFFER_MEMORY_USAGE_GPU_ONLY);
    if (vertex_buffer.buffer == VK_NULL_HANDLE || index_buffer.buffer == VK_NULL_HANDLE) {
        ERR("create_gpu_mesh: Failed to create GPU buffers");
        gpu_buffer_destroy(&vertex_buffer);
        gpu_buffer_destroy(&index_buffer);
        return false;
    }

    uint8_t *staging_data = (uint8_t *)gpu_buffer_map(&state.mesh_staging_buffer);
    memcpy(staging_data, vertices, vertex_size * vertex_count);
    memcpy(staging_data + (vertex_size * vertex_count), indices, sizeof(uint32_t) * index_count);
    gpu_buffer_unmap(&state.mesh_staging_buffer);

    // Copy from staging buffer to GPU buffers
    VkCommandBuffer command_buffer;
    {
        VkCommandBufferAllocateInfo cb_ai = vk_make_command_buffer_allocate_info(state.command_pool, 1);
        VK_CHECK_RET_FALSE(vkAllocateCommandBuffers(state.device, &cb_ai, &command_buffer));
        VkCommandBufferBeginInfo cb_bi = vk_make_command_buffer_begin_info(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        VK_CHECK_RET_FALSE(vkBeginCommandBuffer(command_buffer, &cb_bi));
        VkBufferCopy copy_vertex_region = {
            .srcOffset = 0,
            .dstOffset = 0,
            .size      = vertex_size * vertex_count,
        };
        VkBufferCopy copy_index_region = {
            .srcOffset = copy_vertex_region.size,
            .dstOffset = 0,
            .size      = sizeof(uint32_t) * index_count,
        };
        vkCmdCopyBuffer(command_buffer, state.mesh_staging_buffer.buffer, vertex_buffer.buffer, 1, &copy_vertex_region);
        vkCmdCopyBuffer(command_buffer, state.mesh_staging_buffer.buffer, index_buffer.buffer, 1, &copy_index_region);
        VK_CHECK_RET_FALSE(vkEndCommandBuffer(command_buffer));
        VkSubmitInfo submit_info = {
            .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers    = &command_buffer,
        };
        VK_CHECK_RET_FALSE(vkQueueSubmit(state.graphics_queue, 1, &submit_info, VK_NULL_HANDLE));
        VK_CHECK_RET_FALSE(vkQueueWaitIdle(state.graphics_queue));

        vkFreeCommandBuffers(state.device, state.command_pool, 1, &command_buffer);
    }

    out_mesh->vertex_buffer = vertex_buffer;
    out_mesh->index_buffer  = index_buffer;
    out_mesh->vertex_count  = vertex_count;
    out_mesh->index_count   = index_count;
    return true;
}

static bool init_quad_mesh(void)
{
    Vertex vertices[] = {
        { .position = vec3(-0.5f, 0.0f, -0.5f), .color = coloru_to_vec3(coloru(0xA8, 0x00, 0x00, 0xFF)), },// Bottom-left
        { .position = vec3( 0.5f, 0.0f, -0.5f), .color = coloru_to_vec3(coloru(0x00, 0xA8, 0x00, 0xFF)), },// Bottom-right
        { .position = vec3(-0.5f, 0.0f,  0.5f), .color = coloru_to_vec3(coloru(0x00, 0x00, 0xA8, 0xFF)), },// Top-left
        { .position = vec3( 0.5f, 0.0f,  0.5f), .color = coloru_to_vec3(coloru(0xA8, 0xA8, 0x00, 0xFF)), },// Top-right
    };
    uint32_t indices[] = {
        0, 1, 2, // First triangle
        2, 1, 3, // Second triangle
    };

    Mesh* mesh = &state.meshes[state.mesh_count];
    if (!create_gpu_mesh(sizeof(Vertex), vertices, COUNTOF(vertices), indices, COUNTOF(indices), mesh)) {
        return false;
    }
    mesh->model_matrix = mat4_identity();
    state.mesh_count++;
    return true;
}

static bool create_mesh_vertices(size_t vertex_count, Vertex** out_vertices, float* positions, float* colors)
{
    Vertex* vertices = malloc(sizeof(Vertex) * vertex_count);
    if (!vertices) {
        ERR("create_mesh_vertices: Failed to allocate vertex data");
        return false;
    }

    for (size_t v = 0; v < vertex_count; ++v) {
        vertices[v].position = vec3(
            positions[v * 3 + 0],
            positions[v * 3 + 1],
            positions[v * 3 + 2]);
        if (colors) {
            vertices[v].color = vec3(
                colors[v * 4 + 0],
                colors[v * 4 + 1],
                colors[v * 4 + 2]);
        } else {
            vertices[v].color = vec3(1.0f, 1.0f, 1.0f);
        }
    }
    *out_vertices = vertices;
    return true;
}

static bool create_mesh_skinned_vertices(size_t vertex_count,
                                         void** out_vertices,
                                         float* positions, float* colors, float* weights, uint16_t* joints)
{
    Skinned_Vertex* vertices = malloc(sizeof(Skinned_Vertex) * vertex_count);
    if (!vertices) {
        ERR("create_mesh_skinned_vertices: Failed to allocate vertex data");
        return false;
    }

    for (size_t v = 0; v < vertex_count; ++v) {
        vertices[v].base.position = vec3(
            positions[v * 3 + 0],
            positions[v * 3 + 1],
            positions[v * 3 + 2]);
        if (colors) {
            // vertices[v].base.color = vec3(
            //     colors[v * 4 + 0],
            //     colors[v * 4 + 1],
            //     colors[v * 4 + 2]);
            vertices[v].base.color = vec3(1.0f, 1.0f, 1.0f);
        } else {
            vertices[v].base.color = vec3(1.0f, 1.0f, 1.0f);
        }
        // For skinned vertices, we could store weights in color for visualization
        if (weights) {
            vertices[v].joint_weights[0] = weights[v * 4 + 0];
            vertices[v].joint_weights[1] = weights[v * 4 + 1];
            vertices[v].joint_weights[2] = weights[v * 4 + 2];
            vertices[v].joint_weights[3] = weights[v * 4 + 3];
        }
        if (joints) {
            vertices[v].joint_indices[0] = joints[v * 4 + 0];
            vertices[v].joint_indices[1] = joints[v * 4 + 1];
            vertices[v].joint_indices[2] = joints[v * 4 + 2];
            vertices[v].joint_indices[3] = joints[v * 4 + 3];
        }
    }
    *out_vertices = vertices;
    return true;
}

static bool create_mesh_from_gltf(const GLTF_Asset* asset, size_t mesh_index, const Mat4* transform, bool skinned)
{
    GLTF_Mesh* gltf_mesh = &asset->meshes[mesh_index];

    float* temp_floats       = NULL;
    float* temp_positions    = NULL;
    float* temp_colors       = NULL;
    float* temp_weights      = NULL;
    size_t temp_vertex_count = 0;
    uint8_t* temp_index_data = NULL;
    size_t temp_index_size   = 0;
    uint32_t* temp_indices   = NULL;
    uint16_t* temp_joints    = NULL;
    size_t temp_joints_size  = 0;

    for (size_t prim_index = 0; prim_index < gltf_mesh->primitive_count; ++prim_index) {
        GLTF_Primitive* prim = &gltf_mesh->primitives[prim_index];
        GLTF_Accessor* position_accessor = gltf_find_accessor(asset, prim, GLTF_ATTRIBUTE_SEMANTIC_POSITION, 0);
        if (!position_accessor) {
            ERR("glTF mesh primitive is missing POSITION attribute");
            continue;
        }
        size_t vertex_count = position_accessor->count;
        if (vertex_count > temp_vertex_count) {
            size_t float_count = (3 + 4 + 4) * vertex_count; // pos(3) + color(4) + weights(4)
            temp_floats = realloc(temp_floats, float_count * sizeof(float));
            temp_vertex_count = vertex_count;
            temp_positions    = temp_floats;
            temp_colors       = temp_positions + (vertex_count * 3);
            temp_weights      = temp_colors + (vertex_count * 4);
        }

        if (!gltf_read_accessor_floats(asset, position_accessor, temp_positions, vertex_count * 3)) {
            ERR("Failed to read POSITION accessor data");
            continue;
        }

        GLTF_Accessor* color_accessor = gltf_find_accessor(asset, prim, GLTF_ATTRIBUTE_SEMANTIC_COLOR, 0);
        size_t color_component_count = 0;
        if (color_accessor) {
            color_component_count = gltf_get_accessor_type_count(color_accessor->type);
            if (color_accessor->component_type != GLTF_COMPONENT_TYPE_FLOAT) {
                WARN("We currently only support float colors in glTF files");
            }
            else if (color_accessor->count != vertex_count) {
                WARN("Color accessor count does not match position accessor count");
            }
            else {
                if (!gltf_read_accessor_floats(asset, color_accessor, temp_colors, vertex_count * color_component_count))
                {
                    ERR("Failed to read COLOR accessor data");
                    continue;
                }
            }
        }

        GLTF_Accessor* weights_accessor = gltf_find_accessor(asset, prim, GLTF_ATTRIBUTE_SEMANTIC_WEIGHTS, 0);
        if (skinned && !weights_accessor) {
            ERR("Skinned mesh primitive is missing WEIGHTS attribute");
            continue;
        }
        if (weights_accessor) {
            if (weights_accessor->component_type != GLTF_COMPONENT_TYPE_FLOAT) {
                WARN("We currently only support float weights in glTF files");
            }
            else if (weights_accessor->count != vertex_count) {
                WARN("Weights accessor count does not match position accessor count");
            }
            else {
                if (!gltf_read_accessor_floats(asset, weights_accessor, temp_weights, vertex_count * 4))
                {
                    ERR("Failed to read WEIGHTS accessor data");
                    continue;
                }
            }
        }

        GLTF_Accessor* joints_accessor = gltf_find_accessor(asset, prim, GLTF_ATTRIBUTE_SEMANTIC_JOINTS, 0);
        if (skinned && !joints_accessor) {
            ERR("Skinned mesh primitive is missing JOINTS attribute");
            continue;
        }
        if (joints_accessor) {
            if (joints_accessor->count > temp_joints_size) {
                temp_joints = realloc(temp_joints, joints_accessor->count * sizeof(uint16_t) * 4);
                temp_joints_size = joints_accessor->count;
            }

            if (!gltf_read_accessor_raw(asset, joints_accessor, temp_joints, joints_accessor->count * sizeof(uint16_t) * 4)) {
                ERR("Failed to read JOINTS accessor data");
                continue;
            }
        }

        if (skinned && !weights_accessor) {
            ERR("Skinned mesh primitive is missing WEIGHTS attribute");
            continue;
        }

        size_t vertex_size = skinned ? sizeof(Skinned_Vertex) : sizeof(Vertex);
        void* vertex_data = NULL;
        if (skinned) {
            if (!create_mesh_skinned_vertices(
                    vertex_count, &vertex_data, temp_positions, temp_colors, temp_weights, temp_joints))
            {
                ERR("Failed to create skinned vertex data");
                continue;
            }
        } else {
            if (!create_mesh_vertices(vertex_count, (Vertex**)&vertex_data, temp_positions, temp_colors)) {
                ERR("Failed to create vertex data");
                continue;
            }
        }

        // Read indices
        GLTF_Accessor* index_accessor = gltf_get_index_accessor(asset, prim);
        if (!index_accessor) {
            ERR("glTF mesh primitive is missing indices");
            continue;
        }

        size_t index_data_size = gltf_get_accessor_element_size(index_accessor) * index_accessor->count;
        size_t index_size = index_accessor->count * sizeof(uint32_t);
        if (index_data_size > temp_index_size) {
            temp_index_data = realloc(temp_index_data, index_size);
            temp_indices = realloc(temp_indices, index_accessor->count * sizeof(uint32_t));
            temp_index_size = index_data_size;
        }

        if (!gltf_read_accessor_raw(asset, index_accessor, temp_index_data, index_size)) {
            ERR("Failed to read indices accessor data");
            continue;
        }

        switch (index_accessor->component_type) {
            case GLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
                uint8_t* src_indices = (uint8_t*)temp_index_data;
                for (size_t idx = 0; idx < index_accessor->count; ++idx) {
                    temp_indices[idx] = (uint32_t)src_indices[idx];
                }
            } break;
            case GLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
                uint16_t* src_indices = (uint16_t*)temp_index_data;
                for (size_t idx = 0; idx < index_accessor->count; ++idx) {
                    temp_indices[idx] = (uint32_t)src_indices[idx];
                }
            } break;
            case GLTF_COMPONENT_TYPE_UNSIGNED_INT: {
                uint32_t* src_indices = (uint32_t*)temp_index_data;
                for (size_t idx = 0; idx < index_accessor->count; ++idx) {
                    temp_indices[idx] = src_indices[idx];
                }
            } break;
            default:
                ERR("Unsupported index component type in glTF file");
                continue;
        }

        Mesh* mesh = skinned ? &state.skinned_meshes[state.skinned_mesh_count] : &state.meshes[state.mesh_count];
        if (!create_gpu_mesh(vertex_size, vertex_data, vertex_count, temp_indices, index_accessor->count, mesh)) {
            free(vertex_data);
            ERR("Failed to create GPU mesh from glTF data");
            continue;
        }
        free(vertex_data);
        mesh->model_matrix = *transform;
        if (skinned) {
            state.skinned_mesh_count++;
        } else {
            state.mesh_count++;
        }
    }

    free(temp_floats);
    free(temp_indices);

    return true;
}

static bool init_meshes_from_gltf(const char *gltf_filename)
{
    GLTF_Asset asset = { 0 };
    if (!gltf_load(&asset, gltf_filename)) {
        ERR("Failed to load glTF asset: %s", gltf_filename);
        return false;
    }

    Quat quat_yup_to_zup = quat_from_axis_angle(vec3(1.0f, 0.0f, 0.0f), deg_to_rad(-90.0f));
    Mat4 mat_yup_to_zup = mat4_from_quat(quat_yup_to_zup);

    for (size_t node_index = 0; node_index < asset.node_count; ++node_index) {
        GLTF_Node* node = &asset.nodes[node_index];
        if ((node->flags & GLTF_NODE_FLAG_HAS_MESH) == 0) { continue; }
        Mat4 node_transform;
        gltf_node_transform_global(&asset, node_index, &node_transform);

        // Convert from glTF Y-up to Z-up
        node_transform = mat4_mul(&mat_yup_to_zup, &node_transform);

        bool skinned = (node->flags & GLTF_NODE_FLAG_HAS_SKIN) != 0;
        GLTF_Skin* skin = NULL;
        if (skinned) {
            if (node->skin < 0 || (size_t)node->skin >= asset.skin_count) {
                WARN("glTF node has invalid skin index");
                gltf_free(&asset);
                return false;
            }
            skin = &asset.skins[node->skin];
        }

        if (!create_mesh_from_gltf(&asset, node->mesh, &node_transform, skinned)) {
            WARN("Failed to create mesh from glTF node");
            gltf_free(&asset);
            return false;
        }

        if (skin) {
            Mat4* matrices = malloc(sizeof(Mat4) * skin->joint_count * 2);
            size_t skin_index = state.skinned_mesh_count - 1;
            state.skins[skin_index].joint_count           = skin->joint_count;
            state.skins[skin_index].inverse_bind_matrices = &matrices[0];
            state.skins[skin_index].joint_matrices        = &matrices[skin->joint_count];
            if ((skin->flags & GLTF_SKIN_FLAG_HAS_INVERSE_BIND_MATRICES) == 0) {
                for (size_t j = 0; j < skin->joint_count; ++j) {
                    state.skins[skin_index].inverse_bind_matrices[j] = mat4_identity();
                }
            }
            else {
                GLTF_Accessor* ibm_accessor = &asset.accessors[skin->inverse_bind_matrices];
                Mat4* ibm_matrices = (Mat4*)malloc(sizeof(Mat4) * ibm_accessor->count);
                if (!gltf_read_accessor_floats(&asset, ibm_accessor, ibm_matrices->c, ibm_accessor->count * 16)) {
                    ERR("Failed to read inverse bind matrices from glTF skin");
                    free(ibm_matrices);
                    gltf_free(&asset);
                    return false;
                }
                ASSERT(ibm_accessor->count == skin->joint_count);
                for (size_t j = 0; j < skin->joint_count; ++j) {
                    // state.skins[skin_index].inverse_bind_matrices[j] = ibm_matrices[j];
                    state.skins[skin_index].inverse_bind_matrices[j] = mat4_mul(&mat_yup_to_zup, &ibm_matrices[j]);
                }
            }

            for (size_t j = 0; j < skin->joint_count; ++j) {
                size_t joint_node_index = skin->joints[j];
                Mat4 joint_transform;
                gltf_node_transform_global(&asset, joint_node_index, &joint_transform);
                // state.skins[skin_index].joint_matrices[j] = joint_transform;
                state.skins[skin_index].joint_matrices[j] = mat4_mul(&mat_yup_to_zup, &joint_transform);
            }
        }
    }

    gltf_free(&asset);
    return true;
}

static void meshes_shutdown(void)
{
    for (size_t i = 0; i < state.skinned_mesh_count; ++i) {
        gpu_buffer_destroy(&state.skinned_meshes[i].vertex_buffer);
        gpu_buffer_destroy(&state.skinned_meshes[i].index_buffer);
        memset(&state.skinned_meshes[i], 0, sizeof(state.skinned_meshes[i]));
        free(state.skins[i].inverse_bind_matrices);
    }
    state.skinned_mesh_count = 0;

    for (size_t i = 0; i < state.mesh_count; ++i) {
        gpu_buffer_destroy(&state.meshes[i].vertex_buffer);
        gpu_buffer_destroy(&state.meshes[i].index_buffer);
        memset(&state.meshes[i], 0, sizeof(state.meshes[i]));
    }
    state.mesh_count = 0;
}

static bool check_extension(const char *filepath, const char *extension)
{
    size_t filepath_len = strlen(filepath);
    size_t extension_len = strlen(extension);
    if (filepath_len < extension_len + 1) {
        return false;
    }
    const char *file_extension = filepath + filepath_len - extension_len;
    return (strcmp(file_extension, extension) == 0);
}

// =====================================
// JSON
// =====================================

typedef struct JSON_Parser {
    const char  *data;
    size_t      size;
    int         next_tok;
    size_t      offset;
} JSON_Parser;

typedef enum JSON_Error {
    JSON_MISSING_ROOT_OBJECT      = -1,
    JSON_UNMATCHED_BRACE          = -2,
    JSON_UNMATCHED_SQUARE_BRACKET = -3,
    JSON_MISSING_KEY              = -4,
    JSON_UNEXPECTED_TOKEN         = -5,
    JSON_UNTERMINATED_STRING      = -6,
    JSON_UNEXPECTED_END_OF_INPUT  = -7,
} JSON_Error;

static JSON_Parser json_parser_init(const char *data, size_t size)
{
    return (JSON_Parser){
        .data     = data,
        .size     = size,
    };
}

static int json_parse_string(JSON_Parser* p, JSON_Token* out_tok);
static int json_parse_literal(JSON_Parser* p, JSON_Token* out_tok);
static int json_parse_number(JSON_Parser* p, JSON_Token* out_tok);
static JSON_Token* json_alloc_token(
    JSON_Parser* p, JSON_Token* toks, int tok_count, JSON_Token_Kind kind, JSON_Token* parent);

static int json_parse(JSON_Parser* p, JSON_Token* toks, int tok_count)
{
    p->offset = 0;
    p->next_tok = 0;

    JSON_Token* curr = NULL;
    bool found_comma = false;
    bool prev_was_comma = false;
    bool found_colon = false;
    bool prev_was_colon = false;
    int open_objects = 0;
    int open_arrays = 0;

    for (; p->offset < p->size; p->offset++) {
        char c = p->data[p->offset];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            continue;
        }

        prev_was_comma = found_comma; found_comma = false;
        prev_was_colon = found_colon; found_colon = false;

        switch (c) {
            case '{': {
                if (prev_was_comma && curr && (curr->kind != JSON_TOK_ARRAY)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                if (prev_was_colon && curr && (curr->kind != JSON_TOK_OBJECT)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                open_objects += 1;
                JSON_Token* tok = json_alloc_token(p, toks, tok_count, JSON_TOK_OBJECT, curr);
                curr = tok;
            } break;

            case '}': {
                if (prev_was_comma || prev_was_colon)
                    return JSON_UNEXPECTED_TOKEN;
                if (p->next_tok == 0)
                    return JSON_UNMATCHED_BRACE;
                open_objects -= 1;
                if (curr) {
                    if (curr && curr->kind != JSON_TOK_OBJECT)
                        return JSON_UNMATCHED_BRACE;
                    curr->end = &p->data[p->offset + 1];
                    curr = curr->parent;
                }
                if (curr) { curr->size++; }
            } break;

            case '[': {
                if (prev_was_comma && curr && (curr->kind != JSON_TOK_ARRAY)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                if (prev_was_colon && curr && (curr->kind != JSON_TOK_OBJECT)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                open_arrays += 1;
                JSON_Token* tok = json_alloc_token(p, toks, tok_count, JSON_TOK_ARRAY, curr);
                curr = tok;
            } break;

            case ']': {
                if (prev_was_comma || prev_was_colon)
                    return JSON_UNEXPECTED_TOKEN;
                if (p->next_tok == 0)
                    return JSON_MISSING_ROOT_OBJECT;
                open_arrays -= 1;
                if (curr) {
                    if (curr->kind != JSON_TOK_ARRAY)
                        return JSON_UNMATCHED_SQUARE_BRACKET;
                    curr->end = &p->data[p->offset + 1];
                    curr = curr->parent;
                }
                if (curr) { curr->size++; }
            } break;

            case '"': {
                JSON_Token* tok = json_alloc_token(p, toks, tok_count, JSON_TOK_STRING, curr);
                int res = json_parse_string(p, tok);
                if (res < 0) return res;
                if (tok) { tok->parent = curr; }
                if (curr) { curr->size++; }
            } break;

            case 't': case 'f': case 'n': {
                if (prev_was_comma && curr && (curr->kind != JSON_TOK_ARRAY)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                if (prev_was_colon && curr && (curr->kind != JSON_TOK_OBJECT)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                if (curr && (curr->kind == JSON_TOK_OBJECT)) {
                    if (curr->size % 2 == 0) {
                        return JSON_MISSING_KEY;
                    }
                }
                JSON_Token* tok = json_alloc_token(p, toks, tok_count, JSON_TOK_INVALID, curr);
                int res = json_parse_literal(p, tok);
                if (res < 0) return res;
                if (curr) { curr->size++; }
            } break;

            case '-':
            case '0': case '1': case '2': case '3': case '4':
            case '5': case '6': case '7': case '8': case '9': {
                if (prev_was_comma && curr && (curr->kind != JSON_TOK_ARRAY)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                if (prev_was_colon && curr && (curr->kind != JSON_TOK_OBJECT)) {
                    return JSON_UNEXPECTED_TOKEN;
                }
                if (curr && (curr->kind == JSON_TOK_OBJECT)) {
                    if (curr->size % 2 == 0) {
                        return JSON_MISSING_KEY;
                    }
                }
                JSON_Token* tok = json_alloc_token(p, toks, tok_count, JSON_TOK_INVALID, curr);
                int res = json_parse_number(p, tok);
                if (res < 0) return res;
                if (curr) { curr->size++; }
            } break;

            case ':': {
                if (prev_was_comma || prev_was_colon)
                    return JSON_UNEXPECTED_TOKEN;
                if (curr != NULL && curr->kind != JSON_TOK_OBJECT)
                    return JSON_UNEXPECTED_TOKEN;
                if (curr) {
                    if (curr->kind != JSON_TOK_OBJECT)
                        return JSON_UNEXPECTED_TOKEN;
                    if (curr->size % 2 == 0)
                        return JSON_MISSING_KEY;
                    int prev_tok = p->next_tok - 1;
                    if (prev_tok < tok_count && toks[prev_tok].kind != JSON_TOK_STRING) {
                        return JSON_MISSING_KEY;
                    }
                }
                found_colon = true;
            } break;

            case ',': {
                if (prev_was_comma || prev_was_colon)
                    return JSON_UNEXPECTED_TOKEN;
                found_comma = true;
            } break;
        }

        prev_was_comma = prev_was_colon = false;
    }

    if (open_objects != 0)  return JSON_UNMATCHED_BRACE;
    if (open_arrays != 0)   return JSON_UNMATCHED_SQUARE_BRACKET;
    if (found_comma)        return JSON_UNEXPECTED_END_OF_INPUT;
    if (found_colon)        return JSON_UNEXPECTED_END_OF_INPUT;
    return p->next_tok;
}

static int json_parse_string(JSON_Parser* p, JSON_Token* out_tok)
{
    if (p->data[p->offset] != '"') {
        return JSON_UNEXPECTED_TOKEN;
    }
    // Skip opening quote
    p->offset++;
    size_t start_offset = p->offset;
    while (p->offset < p->size) {
        char c = p->data[p->offset];
        if (c == '"') {
            break;
        }
        if (c == '\\') {
            p->offset++;
            if (p->offset >= p->size) { return JSON_UNTERMINATED_STRING; }
            char next_c = p->data[p->offset];
            switch (next_c) {
                case '"': case '\\': case '/':
                case 'b': case 'f': case 'n':
                case 'r': case 't':
                    p->offset++;
                    break;
                case 'u':
                    if (p->offset + 4 >= p->size) { return JSON_UNTERMINATED_STRING; }
                    p->offset += 5;
                    break;
                default:
                    return JSON_UNEXPECTED_TOKEN;
            }
        }
        else {
            p->offset++;
        }
    }

    if (p->offset >= p->size) {
        return JSON_UNTERMINATED_STRING;
    }

    if (out_tok) {
        out_tok->kind  = JSON_TOK_STRING;
        out_tok->size  = 0;
        out_tok->start = &p->data[start_offset];
        out_tok->end   = &p->data[p->offset];
    }

    return 0;
}

static int json_parse_literal(JSON_Parser* p, JSON_Token* out_tok)
{
    const char* at = &p->data[p->offset];
    size_t remaining = p->size - p->offset;
    if (remaining >= 4 && strncmp(at, "true", 4) == 0) {
        if (out_tok) {
            out_tok->kind  = JSON_TOK_TRUE;
            out_tok->size  = 0;
            out_tok->start = &p->data[p->offset];
            out_tok->end   = &p->data[p->offset + 4];
        }
        p->offset += 3;
        return 0;
    }
    if (remaining >= 5 && strncmp(at, "false", 5) == 0) {
        if (out_tok) {
            out_tok->kind  = JSON_TOK_FALSE;
            out_tok->size  = 0;
            out_tok->start = &p->data[p->offset];
            out_tok->end   = &p->data[p->offset + 5];
        }
        p->offset += 4;
        return 0;
    }
    if (remaining >= 4 && strncmp(at, "null", 4) == 0) {
        if (out_tok) {
            out_tok->kind  = JSON_TOK_NULL;
            out_tok->size  = 0;
            out_tok->start = &p->data[p->offset];
            out_tok->end   = &p->data[p->offset + 4];
        }
        p->offset += 3;
        return 0;
    }
    return JSON_UNEXPECTED_TOKEN;
}

static int json_parse_number(JSON_Parser* p, JSON_Token* out_tok)
{
    size_t start_offset = p->offset;
    if (p->data[p->offset] == '-') { p->offset++; }
    if (p->offset >= p->size) { return JSON_UNEXPECTED_END_OF_INPUT; }

    if (p->data[p->offset] == '0') {
        p->offset++;
    }
    else if (p->data[p->offset] >= '1' && p->data[p->offset] <= '9') {
        while (p->offset < p->size && p->data[p->offset] >= '0' && p->data[p->offset] <= '9') {
            p->offset++;
        }
    }
    else {
        return JSON_UNEXPECTED_TOKEN;
    }

    if (p->offset > p->size) { return JSON_UNEXPECTED_END_OF_INPUT; }
    char c = p->data[p->offset];
    if (c != '.' && c != 'e' && c != 'E') {
        if (out_tok) {
            out_tok->kind  = JSON_TOK_INTEGER;
            out_tok->size  = 0;
            out_tok->start = &p->data[start_offset];
            out_tok->end   = &p->data[p->offset];
        }
        p->offset--;
        return 0;
    }

    // Parse fractional part
    if (c == '.') {
        p->offset++;
        if (p->offset >= p->size) { return JSON_UNEXPECTED_END_OF_INPUT; }
        if (p->data[p->offset] < '0' || p->data[p->offset] > '9') {
            return JSON_UNEXPECTED_TOKEN;
        }
        while (p->offset < p->size && p->data[p->offset] >= '0' && p->data[p->offset] <= '9') {
            p->offset++;
        }
    }
    if (p->offset >= p->size) { return JSON_UNEXPECTED_END_OF_INPUT; }
    c = p->data[p->offset];
    if (c == 'e' || c == 'E') {
        p->offset++;
        if (p->offset >= p->size) { return JSON_UNEXPECTED_END_OF_INPUT; }
        c = p->data[p->offset];
        if (c == '+' || c == '-') {
            p->offset++;
            if (p->offset >= p->size) { return JSON_UNEXPECTED_END_OF_INPUT; }
        }
        if (p->data[p->offset] < '0' || p->data[p->offset] > '9') {
            return JSON_UNEXPECTED_TOKEN;
        }
        while (p->offset < p->size && p->data[p->offset] >= '0' && p->data[p->offset] <= '9') {
            p->offset++;
        }
    }

    if (out_tok) {
        out_tok->kind  = JSON_TOK_FLOAT;
        out_tok->size  = 0;
        out_tok->start = &p->data[start_offset];
        out_tok->end   = &p->data[p->offset];
    }
    p->offset--;

    return 0;
}

static JSON_Token* json_alloc_token(JSON_Parser* p, JSON_Token* toks, int tok_count, JSON_Token_Kind kind, JSON_Token* parent)
{
    int index = p->next_tok++;
    if (index >= tok_count) {
        return NULL;
    }
    JSON_Token* tok = &toks[index];
    tok->kind   = kind;
    tok->size   = 0;
    tok->start  = &p->data[p->offset];
    tok->end    = &p->data[p->offset];
    tok->parent = parent;
    return tok;
}

static JSON_Token* json_get_next(JSON_Token* tok, JSON_Token* toks, int tok_count)
{
    if (!tok) {
        return NULL;
    }
    JSON_Token* end = &toks[tok_count];
    if (tok->parent == NULL || tok + 1 >= end) {
        return NULL;
    }
    JSON_Token* next = tok + 1;
    while (next->parent != tok->parent && next != end) next++;
    return (next == end) ? NULL : next;
}

static JSON_Token* json_get_first_child(JSON_Token* tok, JSON_Token* toks, int tok_count)
{
    JSON_Token* end = &toks[tok_count];
    if (tok + 1 >= end || tok->size == 0) {
        return NULL;
    }
    JSON_Token* child = tok + 1;
    if (child->parent != tok) {
        return NULL;
    }
    return child;
}

static bool json_to_int(JSON_Token* tok, int32_t* out_val)
{
    if (tok->kind != JSON_TOK_INTEGER) {
        return false;
    }
    size_t len = tok->end - tok->start;
    size_t i = 0;
    *out_val = 0;
    bool negative = false;
    if (tok->start[i] == '-') {
        negative = true;
        i++;
    }

    for (; i < len; i++) {
        char c = tok->start[i];
        if (c < '0' || c > '9') { return false; }
        *out_val = (*out_val * 10) + (c - '0');
    }

    if (negative) {
        *out_val = -(*out_val);
    }

    return true;
}

// =====================================
// glTF
// =====================================

typedef struct GLTF_GLB_Header {
    uint32_t magic;
    uint32_t version;
    uint32_t length;
} GLTF_GLB_Header;

typedef struct GLTF_GLB_Chunk {
    uint32_t chunk_length;
    uint32_t chunk_type;
    uint8_t  chunk_data[];
} GLTF_GLB_Chunk;

static bool gltf_parse_json(GLTF_Asset* file, const char *json_data, size_t json_size);

static bool gltf_load(GLTF_Asset* asset, const char *filename)
{
    ASSERT(asset != NULL);
    ASSERT(filename != NULL);

    if (!check_extension(filename, ".glb")) {
        ERR("GLTF: Only .glb files are supported in this example (at least for now)");
        return false;
    }

    uint8_t *file_data = NULL;
    size_t file_size = 0;
    if (!file_read_all(filename, &file_data, &file_size)) {
        ERR("GLTF: Failed to read file: %s", filename);
        return false;
    }

    ASSERT(file_size >= sizeof(GLTF_GLB_Header));
    if (file_size < sizeof(GLTF_GLB_Header)) {
        ERR("GLTF: File too small to be a valid GLB file: %s", filename);
        goto error_cleanup;
    }

    GLTF_GLB_Header *header = (GLTF_GLB_Header *)file_data;
    if (header->magic != 0x46546C67) {
        ERR("GLTF: Invalid GLB magic number in file: %s", filename);
        goto error_cleanup;
    }

    if (header->version != 2) {
        ERR("GLTF: Unsupported GLB version %u in file: %s", header->version, filename);
        goto error_cleanup;
    }

    size_t offset = sizeof(GLTF_GLB_Header);
    GLTF_GLB_Chunk *json_chunk = NULL;
    GLTF_GLB_Chunk *bin_chunk  = NULL;

    json_chunk = (GLTF_GLB_Chunk *)(file_data + offset);
    offset += sizeof(GLTF_GLB_Chunk) + json_chunk->chunk_length;
    if (json_chunk->chunk_type != 0x4E4F534A) { // JSON
        ERR("GLTF: First chunk is not JSON in file: %s", filename);
        goto error_cleanup;
    }

    if (!gltf_parse_json(asset, (const char*)json_chunk->chunk_data, json_chunk->chunk_length)) {
        WARN("GLTF: Failed to parse JSON chunk in file: %s", filename);
        goto error_cleanup;
    }

    bin_chunk = (GLTF_GLB_Chunk *)(file_data + offset);
    offset += sizeof(GLTF_GLB_Chunk) + bin_chunk->chunk_length;
    if (bin_chunk->chunk_type == 0x004E4942) {
        asset->bin_size = bin_chunk->chunk_length;
        asset->bin_data = bin_chunk->chunk_data;
    }
    else {
        // Binary chunk is optional, but it must be the second chunk if present
        bin_chunk = NULL;
    }

    return true;

error_cleanup:
    file_free_data(file_data);
    return false;
}

static void gltf_free(GLTF_Asset* asset)
{
    if (!asset) {
        return;
    }

    // Free dynamically allocated arrays in the asset
    free(asset->accessors);
    free(asset->buffer_views);
    free(asset->buffers);
    free(asset->meshes);
    free(asset->nodes);
    free(asset->scenes);

    memset(asset, 0, sizeof(GLTF_Asset));
}

static GLTF_Accessor* gltf_get_index_accessor(const GLTF_Asset* asset, GLTF_Primitive* primitive)
{
    if (primitive->indices < 0 || (size_t)primitive->indices >= asset->accessor_count) {
        WARN("GLTF: Invalid index accessor found on primitive");
        return NULL;
    }

    return &asset->accessors[primitive->indices];
}

static GLTF_Accessor* gltf_find_accessor(
    const GLTF_Asset* asset,
    GLTF_Primitive* primitive,
    GLTF_Attribute_Semantic semantic,
    int32_t index)
{
    int32_t accessor_index = -1;
    for (size_t i = 0; i < primitive->attribute_count; ++i) {
        if (primitive->attributes[i].semantic == semantic &&
            primitive->attributes[i].index == index)
        {
            accessor_index = primitive->attributes[i].accessor;
            break;
        }
    }

    if (accessor_index < 0 || (size_t)accessor_index >= asset->accessor_count) {
        return NULL;
    }

    return &asset->accessors[accessor_index];
}

static size_t gltf_get_component_type_size(GLTF_Component_Type component_type)
{
    switch (component_type) {
        case GLTF_COMPONENT_TYPE_BYTE:
        case GLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
            return 1;
        case GLTF_COMPONENT_TYPE_SHORT:
        case GLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
            return 2;
        case GLTF_COMPONENT_TYPE_UNSIGNED_INT:
        case GLTF_COMPONENT_TYPE_FLOAT:
            return 4;
        default:
            ERR("GLTF: Unknown accessor component type: %d", component_type);
            return 0;
    }
}

static size_t gltf_get_accessor_type_count(GLTF_Accessor_Type type)
{
    switch (type) {
        case GLTF_ACCESSOR_TYPE_SCALAR:   return 1;
        case GLTF_ACCESSOR_TYPE_VEC2:     return 2;
        case GLTF_ACCESSOR_TYPE_VEC3:     return 3;
        case GLTF_ACCESSOR_TYPE_VEC4:     return 4;
        case GLTF_ACCESSOR_TYPE_MAT2:     return 4;
        case GLTF_ACCESSOR_TYPE_MAT3:     return 9;
        case GLTF_ACCESSOR_TYPE_MAT4:     return 16;
        default:
            ERR("GLTF: Unknown accessor type: %d", type);
            return 0;
    }
}

static size_t gltf_get_accessor_element_size(const GLTF_Accessor* accessor)
{
    ASSERT(accessor);
    if (!accessor) { return 0; }

    return gltf_get_component_type_size(accessor->component_type) *
           gltf_get_accessor_type_count(accessor->type);
}

static bool gltf_read_accessor_floats(
    const GLTF_Asset* asset,
    const GLTF_Accessor* accessor,
    float* out_floats,
    size_t max_float_count)
{
    ASSERT(asset);
    ASSERT(accessor);
    ASSERT(out_floats);

    if (!asset || !accessor || !out_floats) {
        return false;
    }

    size_t element_size = gltf_get_accessor_element_size(accessor);
    if (element_size == 0) {
        return false;
    }

    if (accessor->component_type != GLTF_COMPONENT_TYPE_FLOAT) {
        WARN("GLTF: The accessor component type is not float");
        return false;
    }

    GLTF_Buffer_View* buffer_view = NULL;
    if (accessor->buffer_view < 0 || (size_t)accessor->buffer_view >= asset->buffer_view_count) {
        WARN("GLTF: Invalid buffer view index in accessor");
        return false;
    }
    buffer_view = &asset->buffer_views[accessor->buffer_view];

    GLTF_Buffer* buffer = NULL;
    if (buffer_view->buffer < 0 || (size_t)buffer_view->buffer >= asset->buffer_count) {
        WARN("GLTF: Invalid buffer index in buffer view");
        return false;
    }

    // @TODO: Support sparse buffers

    buffer = &asset->buffers[buffer_view->buffer];
    size_t accessor_byte_offset = accessor->byte_offset + buffer_view->byte_offset;
    size_t total_float_count = (accessor->count * element_size) / sizeof(float);
    if (total_float_count > max_float_count) {
        WARN("GLTF: Not enough space in output float array");
        return false;
    }

    void* src_ptr = buffer->uri.len == 0 ? (asset->bin_data + accessor_byte_offset) : NULL;
    ASSERT(src_ptr, "TODO: Support external buffer files"); // @TODO:

    if (!src_ptr) {
        WARN("GLTF: External buffer files are not supported yet");
        return false;
    }

    memcpy(out_floats, src_ptr, total_float_count * sizeof(float));
    return true;
}

static bool gltf_read_accessor_raw(const GLTF_Asset* asset, const GLTF_Accessor* accessor, void* out_data, size_t data_size)
{
    ASSERT(asset);
    ASSERT(accessor);
    ASSERT(out_data);

    if (!asset || !accessor || !out_data) {
        return false;
    }

    size_t element_size = gltf_get_accessor_element_size(accessor);
    if (element_size == 0) {
        return false;
    }
    if (element_size * accessor->count > data_size) {
        WARN("GLTF: Not enough space in output data buffer");
        return false;
    }

    GLTF_Buffer_View* buffer_view = NULL;
    if (accessor->buffer_view < 0 || (size_t)accessor->buffer_view >= asset->buffer_view_count) {
        WARN("GLTF: Invalid buffer view index in accessor");
        return false;
    }

    buffer_view = &asset->buffer_views[accessor->buffer_view];
    GLTF_Buffer* buffer = NULL;
    if (buffer_view->buffer < 0 || (size_t)buffer_view->buffer >= asset->buffer_count) {
        WARN("GLTF: Invalid buffer index in buffer view");
        return false;
    }
    buffer = &asset->buffers[buffer_view->buffer];
    size_t accessor_byte_offset = accessor->byte_offset + buffer_view->byte_offset;
    void* src_ptr = buffer->uri.len == 0 ? (asset->bin_data + accessor_byte_offset) : NULL;
    ASSERT(src_ptr, "TODO: Support external buffer files"); // @TODO:
    if (!src_ptr) {
        WARN("GLTF: External buffer files are not supported yet");
        return false;
    }

    memcpy(out_data, src_ptr, element_size * accessor->count);
    return true;
}

static bool gltf_node_transform_local(const GLTF_Asset* asset, int32_t node_index, Mat4* out_matrix)
{
    ASSERT(asset);

    *out_matrix = mat4_identity();

    if (node_index < 0 || (size_t)node_index >= asset->node_count) {
        return false;
    }

    GLTF_Node* node = &asset->nodes[node_index];
    if (node->flags & GLTF_NODE_FLAG_HAS_MATRIX) {
        *out_matrix = node->matrix;
    }
    else {
        Vec3 translation = node->flags & GLTF_NODE_FLAG_HAS_TRANSLATION ? node->translation : vec3(0.0f, 0.0f, 0.0f);
        Quat rotation    = node->flags & GLTF_NODE_FLAG_HAS_ROTATION    ? node->rotation    : quat_identity();
        Vec3 scale       = node->flags & GLTF_NODE_FLAG_HAS_SCALE       ? node->scale       : vec3(1.0f, 1.0f, 1.0f);
        *out_matrix = mat4_from_trs(translation, rotation, scale);
    }

    return true;
}

static bool gltf_node_transform_global(const GLTF_Asset* asset, int32_t node_index, Mat4* out_matrix)
{
    ASSERT(asset);

    *out_matrix = mat4_identity();

    if (node_index < 0 || (size_t)node_index >= asset->node_count) {
        return false;
    }

    Mat4 local_matrix;
    if (!gltf_node_transform_local(asset, node_index, &local_matrix)) {
        return false;
    }

    GLTF_Node* node = &asset->nodes[node_index];
    while (node->parent >= 0) {
        Mat4 parent_matrix;
        if (!gltf_node_transform_local(asset, node->parent, &parent_matrix)) {
            return false;
        }
        local_matrix = mat4_mul_mat4(&parent_matrix, &local_matrix);
        node = &asset->nodes[node->parent];
    }

    *out_matrix = local_matrix;

    return true;
}

static String gltf_json_to_string(JSON_Token* tok)
{
    if (tok->kind != JSON_TOK_STRING) {
        return (String){0};
    }
    size_t len = tok->end - tok->start;
    return string_from_buff(tok->start, len);
}

static bool gltf_json_parse_int(JSON_Token* tok, int32_t* out_val)
{
    if (tok->kind != JSON_TOK_INTEGER) {
        return false;
    }
    return json_to_int(tok, out_val);
}

static bool gltf_json_parse_float(JSON_Token* tok, float* out_val)
{
    if (tok->kind != JSON_TOK_FLOAT && tok->kind != JSON_TOK_INTEGER) {
        return false;
    }
    char buffer[64];
    size_t len = tok->end - tok->start;
    if (len >= sizeof(buffer)) {
        return false;
    }
    memcpy(buffer, tok->start, len);
    buffer[len] = '\0';
    char* end = NULL;
    float res = strtof(buffer, &end);
    if (end != buffer + len) {
    }
    *out_val = res;
    return true;
}

static bool gltf_json_parse_float_array_buff(
    JSON_Token* tok,
    float* out_arr, size_t max_count,
    size_t* out_count,
    GLTF_JSON_Data* json_data)
{
    if (tok->kind != JSON_TOK_ARRAY) {
        return false;
    }
    size_t count = 0;
    for (JSON_Token* child = json_get_first_child(tok, json_data->toks, json_data->tok_count);
         child && count < max_count;
         child = json_get_next(child, json_data->toks, json_data->tok_count))
    {
        if (count >= max_count) {
            return false;
        }
        if (!gltf_json_parse_float(child, &out_arr[count++])) {
            return false;
        }
    }
    *out_count = count;
    return true;
}

static bool gltf_json_parse_bool(JSON_Token* tok, bool* out_val)
{
    if (tok->kind == JSON_TOK_TRUE) {
        *out_val = true;
        return true;
    }
    else if (tok->kind == JSON_TOK_FALSE) {
        *out_val = false;
        return true;
    }
    return false;
}

static bool gltf_json_parse_int_array(JSON_Token* tok, int32_t** out_arr, size_t* out_count, GLTF_JSON_Data* json_data)
{
    if (tok->kind != JSON_TOK_ARRAY) {
        return false;
    }
    int32_t* values = NULL;
    if (tok->size > 0) {
        values = (int32_t*)malloc(sizeof(int32_t) * tok->size);
        int count = 0;
        for (JSON_Token* child = json_get_first_child(tok, json_data->toks, json_data->tok_count);
             child && count < tok->size;
             child = json_get_next(child, json_data->toks, json_data->tok_count))
        {
            if (!gltf_json_parse_int(child, &values[count++])) {
                free(values);
                return false;
            }
        }
    }
    *out_arr = values;
    *out_count = tok->size;
    return true;
}

static bool gltf_json_parse_mat4(JSON_Token* tok, Mat4* out_matrix, GLTF_JSON_Data* json_data)
{
    ASSERT(tok);
    ASSERT(out_matrix);
    if (tok->kind != JSON_TOK_ARRAY || tok->size != 16) {
        return false;
    }
    int count = 0;
    for (JSON_Token* child_tok = json_get_first_child(tok, json_data->toks, json_data->tok_count);
         child_tok && count < 16;
         child_tok = json_get_next(child_tok, json_data->toks, json_data->tok_count))
    {
        if (!gltf_json_parse_float(child_tok, &out_matrix->c[count++])) {
            return false;
        }
    }
    return count == 16;
}

static bool gltf_json_parse_vec3(JSON_Token* tok, Vec3* out_vec, GLTF_JSON_Data* json_data)
{
    ASSERT(tok);
    ASSERT(out_vec);
    if (tok->kind != JSON_TOK_ARRAY || tok->size != 3) {
        return false;
    }
    int count = 0;
    for (JSON_Token* child_tok = json_get_first_child(tok, json_data->toks, json_data->tok_count);
         child_tok && count < 3;
         child_tok = json_get_next(child_tok, json_data->toks, json_data->tok_count))
    {
        if (!gltf_json_parse_float(child_tok, &out_vec->c[count++])) {
            return false;
        }
    }
    return count == 3;
}

static bool gltf_json_parse_quat(JSON_Token* tok, Quat* out_quat, GLTF_JSON_Data* json_data)
{
    ASSERT(tok);
    ASSERT(out_quat);
    if (tok->kind != JSON_TOK_ARRAY || tok->size != 4) {
        return false;
    }
    int count = 0;
    for (JSON_Token* child_tok = json_get_first_child(tok, json_data->toks, json_data->tok_count);
         child_tok && count < 4;
         child_tok = json_get_next(child_tok, json_data->toks, json_data->tok_count))
    {
        if (!gltf_json_parse_float(child_tok, &out_quat->c[count++])) {
            return false;
        }
    }
    return count == 4;
}

static bool gltf_json_parse_scenes          (GLTF_Asset* asset, JSON_Token* scenes_tok);
static bool gltf_json_parse_scene           (GLTF_Asset* asset, GLTF_Scene* scene, JSON_Token* scenes_tok);
static bool gltf_json_parse_nodes           (GLTF_Asset* asset, JSON_Token* nodes_tok);
static bool gltf_json_parse_node            (GLTF_Asset* asset, GLTF_Node* node, JSON_Token* node_tok);
static bool gltf_json_parse_meshes          (GLTF_Asset* asset, JSON_Token* meshes_tok);
static bool gltf_json_parse_mesh            (GLTF_Asset* asset, GLTF_Mesh* mesh, JSON_Token* mesh_tok);
static bool gltf_json_parse_primitive       (GLTF_Asset* asset, GLTF_Primitive* primitive, JSON_Token* primitives_tok);
static bool gltf_json_parse_accessors       (GLTF_Asset* asset, JSON_Token* accessors_tok);
static bool gltf_json_parse_accessor        (GLTF_Asset* asset, GLTF_Accessor* accessor, JSON_Token* accessor_tok);
static bool gltf_json_parse_component_type  (JSON_Token* tok, GLTF_Component_Type* out_type);
static bool gltf_json_parse_accessor_type   (JSON_Token* tok, GLTF_Accessor_Type* out_type);
static bool gltf_json_parse_buffers         (GLTF_Asset* asset, JSON_Token* buffers_tok);
static bool gltf_json_parse_buffer          (GLTF_Asset* asset, GLTF_Buffer* buffer, JSON_Token* buffer_tok);
static bool gltf_json_parse_buffer_views    (GLTF_Asset* asset, JSON_Token* buffer_views_tok);
static bool gltf_json_parse_buffer_view     (GLTF_Asset* asset, GLTF_Buffer_View* buffer_view, JSON_Token* buffer_view_tok);
static bool gltf_json_parse_skins           (GLTF_Asset* asset, JSON_Token* skins_tok);
static bool gltf_json_parse_skin            (GLTF_Asset* asset, GLTF_Skin* skin, JSON_Token* skin_tok);

static bool gltf_create_node_hierarchy(GLTF_Asset* asset)
{
    ASSERT(asset);
    if (!asset) {
        return false;
    }

    for (size_t i = 0; i < asset->node_count; ++i) {
        asset->nodes[i].parent = -1;
    }

    for (size_t i = 0; i < asset->node_count; ++i) {
        GLTF_Node* node = &asset->nodes[i];
        for (size_t j = 0; j < node->child_count; ++j) {
            int32_t child_index = node->children[j];
            if (child_index < 0 || (size_t)child_index >= asset->node_count) {
                WARN("GLTF: Invalid child node index %d in node %zu", child_index, i);
                return false;
            }
            GLTF_Node* child_node = &asset->nodes[child_index];
            child_node->parent = (int32_t)i;
        }
    }

    return true;
}

static bool gltf_parse_json(GLTF_Asset* asset, const char *json_data, size_t json_size)
{
    // @TODO: Add support for KHR_lights_punctual
    ASSERT(asset);
    memset(asset, 0, sizeof(GLTF_Asset));

    JSON_Parser parser = json_parser_init(json_data, json_size);
    int json_tok_count = json_parse(&parser, NULL, 0);
    if (json_tok_count < 0) {
        WARN("GLTF: Failed to parse JSON: %d", json_tok_count);
        goto error_cleanup;
    }

    asset->json.tok_count = json_tok_count;
    asset->json.toks = (JSON_Token*)malloc(sizeof(JSON_Token) * json_tok_count);
    int res = json_parse(&parser, asset->json.toks, asset->json.tok_count);
    if (res <= 0) {
        WARN("GLTF: Failed to parse JSON: %d", res);
        goto error_cleanup;
    }

    if (asset->json.toks[0].kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Root element is not an object");
        goto error_cleanup;
    }

    // Parse top level elements (the parser should ensure we have key-value pairs)
    JSON_Token* key_tok = json_get_first_child(&asset->json.toks[0], asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    for (;;) {
        if (key_tok == NULL || val_tok == NULL) {
            break;
        }

        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("asset"))) {
            // Asset metadata
            if (val_tok->kind != JSON_TOK_OBJECT) {
                WARN("GLTF: 'asset' value is not an object");
                goto error_cleanup;
            }
            JSON_Token* child_key = json_get_first_child(val_tok, asset->json.toks, asset->json.tok_count);
            JSON_Token* child_val = child_key ? json_get_next(child_key, asset->json.toks, asset->json.tok_count) : NULL;
            for (;;) {
                if (!child_key || !child_val) { break; }
                String asset_key = gltf_json_to_string(child_key);
                if (string_eql(asset_key, string_from_lit("version"))) {
                    asset->version = gltf_json_to_string(child_val);
                }
                else if (string_eql(asset_key, string_from_lit("minVersion"))) {
                    asset->min_version = gltf_json_to_string(child_val);
                }

                child_key = json_get_next(child_val, asset->json.toks, asset->json.tok_count);
                child_val = child_key ? json_get_next(child_key, asset->json.toks, asset->json.tok_count) : NULL;
            }
        }
        else if (string_eql(key, string_from_lit("scenes"))) {
            gltf_json_parse_scenes(asset, val_tok);
        }
        else if (string_eql(key, string_from_lit("scene"))) {
            if (!gltf_json_parse_int(val_tok, &asset->scene)) {
                WARN("GLTF: Failed to parse 'scene' index");
                goto error_cleanup;
            }
        }
        else if (string_eql(key, string_from_lit("nodes"))) {
            if (!gltf_json_parse_nodes(asset, val_tok)) {
                WARN("GLTF: Failed to parse 'nodes'");
                goto error_cleanup;
            }
            if (!gltf_create_node_hierarchy(asset)) {
                WARN("GLTF: Failed to create node hierarchy");
                goto error_cleanup;
            }
        }
        else if (string_eql(key, string_from_lit("meshes"))) {
            if (!gltf_json_parse_meshes(asset, val_tok)) {
                WARN("GLTF: Failed to parse 'meshes'");
                goto error_cleanup;
            }
        }
        else if (string_eql(key, string_from_lit("accessors"))) {
            if (!gltf_json_parse_accessors(asset, val_tok)) {
                WARN("GLTF: Failed to parse 'accessors'");
                goto error_cleanup;
            }
        }
        else if (string_eql(key, string_from_lit("buffers"))) {
            if (!gltf_json_parse_buffers(asset, val_tok)) {
                WARN("GLTF: Failed to parse 'buffers'");
                goto error_cleanup;
            }
        }
        else if (string_eql(key, string_from_lit("bufferViews"))) {
            if (!gltf_json_parse_buffer_views(asset, val_tok)) {
                WARN("GLTF: Failed to parse 'bufferViews'");
                goto error_cleanup;
            }
        }
        else if (string_eql(key, string_from_lit("skins"))) {
            if (!gltf_json_parse_skins(asset, val_tok)) {
                WARN("GLTF: Failed to parse 'skins'");
                goto error_cleanup;
            }
        }
        else {
            WARN("GLTF: Unhandled top-level key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;

error_cleanup:
    free(asset->json.toks);
    asset->json.toks      = NULL;
    asset->json.tok_count = 0;
    return false;
}

#define GLTF_JSON_PARSE_OBJECT_ARRAY(Type, asset, array_tok, array_field, array_count_field, parse_func)    \
    ASSERT(asset && array_tok);                                                                             \
    ASSERT(asset->array_field == NULL);                                                                     \
    if (array_tok->kind != JSON_TOK_ARRAY) {                                                                \
        WARN("GLTF: '" #array_field "' is not an array");                                                   \
        return false;                                                                                       \
    }                                                                                                       \
    asset->array_count_field = array_tok->size;                                                             \
    asset->array_field      = (Type*)malloc(sizeof(*(asset->array_field)) * asset->array_count_field);      \
    memset(asset->array_field, 0, sizeof(*(asset->array_field)) * asset->array_count_field);                \
    JSON_Token* val_tok = json_get_first_child(array_tok, asset->json.toks, asset->json.tok_count);         \
    int index = 0;                                                                                          \
    for (; val_tok; val_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count)) {            \
        Type* asset_item = &asset->array_field[index];                                                      \
        if (!parse_func(asset, asset_item, val_tok)) {                                                      \
            WARN("GLTF: Failed to parse " #array_field " %d", index);                                       \
            free(asset->array_field);                                                                       \
            asset->array_field      = NULL;                                                                 \
            asset->array_count_field = 0;                                                                   \
            return false;                                                                                   \
        }                                                                                                   \
        index++;                                                                                            \
    }                                                                                                       \
    return true

static bool gltf_json_parse_scenes(GLTF_Asset* asset, JSON_Token* scenes_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Scene, asset, scenes_tok, scenes, scene_count, gltf_json_parse_scene);
}

static bool gltf_json_parse_scene(GLTF_Asset* asset, GLTF_Scene* scene, JSON_Token* scene_tok)
{
    ASSERT(asset);
    ASSERT(scene);
    ASSERT(scene_tok);

    if (scene_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Scene is not an object");
        return false;
    }

    memset(scene, 0, sizeof(GLTF_Scene));
    bool success = true;

    JSON_Token* key_tok = json_get_first_child(scene_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("nodes"))) {
            if (!gltf_json_parse_int_array(val_tok, &scene->nodes, &scene->node_count, &asset->json)) {
                WARN("GLTF: The specs required scene.nodes to be a non-empty, integer array of root nodes");
                success = false;
                break;
            }
        }
        else if (string_eql(key, string_from_lit("name"))) {
            scene->name = gltf_json_to_string(val_tok);
        }
        else {
            WARN("GLTF: Unhandled scene key: %.*s\n", (int)key.len, key.ptr);
            success = false;
            break;
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    if (!success) {
        free(scene->nodes);
        scene->nodes      = NULL;
        scene->node_count = 0;
    }

    return success;
}

static bool gltf_json_parse_nodes(GLTF_Asset* asset, JSON_Token* nodes_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Node, asset, nodes_tok, nodes, node_count, gltf_json_parse_node);
}

static bool gltf_json_parse_node(GLTF_Asset* asset, GLTF_Node* node, JSON_Token* node_tok)
{
    ASSERT(asset);
    ASSERT(node);
    ASSERT(node_tok);

    if (node_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Node is not an object");
        return false;
    }

    memset(node, 0, sizeof(GLTF_Node));

    JSON_Token* key_tok = json_get_first_child(node_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("name"))) {
            node->name = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("children"))) {
            if (!gltf_json_parse_int_array(val_tok, &node->children, &node->child_count, &asset->json)) {
                WARN("GLTF: node.children must be an integer array");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("camera"))) {
            if (!gltf_json_parse_int(val_tok, &node->camera)) {
                WARN("GLTF: Failed to parse node.camera");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_CAMERA;
        }
        else if (string_eql(key, string_from_lit("skin"))) {
            if (!gltf_json_parse_int(val_tok, &node->skin)) {
                WARN("GLTF: Failed to parse node.skin");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_SKIN;
        }
        else if (string_eql(key, string_from_lit("mesh"))) {
            if (!gltf_json_parse_int(val_tok, &node->mesh)) {
                WARN("GLTF: Failed to parse node.mesh");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_MESH;
        }
        else if (string_eql(key, string_from_lit("matrix"))) {
            if (!gltf_json_parse_mat4(val_tok, &node->matrix, &asset->json)) {
                WARN("GLTF: Failed to parse node.matrix");
                return false;
            }
            if (node->flags & (GLTF_NODE_FLAG_HAS_TRANSLATION|GLTF_NODE_FLAG_HAS_ROTATION|GLTF_NODE_FLAG_HAS_SCALE)) {
                WARN("GLTF: node.matrix is mutually exclusive with node.translation, node.rotation, and node.scale");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_MATRIX;
        }
        else if (string_eql(key, string_from_lit("translation"))) {
            if (!gltf_json_parse_vec3(val_tok, &node->translation, &asset->json)) {
                WARN("GLTF: Failed to parse node.translation");
                return false;
            }
            if (node->flags & GLTF_NODE_FLAG_HAS_MATRIX) {
                WARN("GLTF: node.translation is mutually exclusive with node.matrix");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_TRANSLATION;
        }
        else if (string_eql(key, string_from_lit("rotation"))) {
            if (!gltf_json_parse_quat(val_tok, &node->rotation, &asset->json)) {
                WARN("GLTF: Failed to parse node.rotation");
                return false;
            }
            if (node->flags & GLTF_NODE_FLAG_HAS_MATRIX) {
                WARN("GLTF: node.rotation is mutually exclusive with node.matrix");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_ROTATION;
        }
        else if (string_eql(key, string_from_lit("scale"))) {
            if (!gltf_json_parse_vec3(val_tok, &node->scale, &asset->json)) {
                WARN("GLTF: Failed to parse node.scale");
                return false;
            }
            if (node->flags & GLTF_NODE_FLAG_HAS_MATRIX) {
                WARN("GLTF: node.scale is mutually exclusive with node.matrix");
                return false;
            }
            node->flags |= GLTF_NODE_FLAG_HAS_SCALE;
        }
        else {
            WARN("GLTF: Unhandled node key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

static bool gltf_json_parse_meshes(GLTF_Asset* asset, JSON_Token* meshes_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Mesh, asset, meshes_tok, meshes, mesh_count, gltf_json_parse_mesh);
}

static bool gltf_json_parse_mesh(GLTF_Asset* asset, GLTF_Mesh* mesh, JSON_Token* mesh_tok)
{
    ASSERT(asset);
    ASSERT(mesh);
    ASSERT(mesh_tok);

    if (mesh_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Mesh is not an object");
        return false;
    }

    memset(mesh, 0, sizeof(GLTF_Mesh));

    JSON_Token* key_tok = json_get_first_child(mesh_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("name"))) {
            mesh->name = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("primitives"))) {
            if (val_tok->kind != JSON_TOK_ARRAY) {
                WARN("GLTF: mesh.primitives must be an array");
                return false;
            }

            mesh->primitive_count = val_tok->size;
            mesh->primitives      = (GLTF_Primitive*)malloc(sizeof(GLTF_Primitive) * mesh->primitive_count);
            memset(mesh->primitives, 0, sizeof(GLTF_Primitive) * mesh->primitive_count);

            int primitive_index = 0;
            for (JSON_Token* prim_tok = json_get_first_child(val_tok, asset->json.toks, asset->json.tok_count);
                 prim_tok;
                 prim_tok = json_get_next(prim_tok, asset->json.toks, asset->json.tok_count))
            {
                GLTF_Primitive* prim = &mesh->primitives[primitive_index++];
                memset(prim, 0, sizeof(GLTF_Primitive));
                prim->mode = 4;
                if (!gltf_json_parse_primitive(asset, prim, prim_tok)) {
                    WARN("GLTF: Failed to parse mesh primitive");
                    free(mesh->primitives);
                    mesh->primitive_count = 0;
                    mesh->primitives      = NULL;
                    return false;
                }
            }
        }
        else {
            WARN("GLTF: Unhandled mesh key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

static bool gltf_json_parse_attribute_semantic(String name, GLTF_Attribute_Semantic* out_semantic, int32_t* out_index)
{
    ASSERT(out_semantic && out_index);

    int32_t index_value = 0;
    const char* index = NULL;
    for (int32_t i = (int32_t)name.len - 1; i >= 0; i--) {
        if (name.ptr[i] == '_') {
            index = &name.ptr[i];
            break;
        }
    }

    if (name.len > 0 && name.ptr[0] == '_') {
        WARN("GLTF: Custom attribute semantic is not supported: %.*s", (int)name.len, name.ptr);
        return false;
    }

    if (index) {
        char buffer[16];
        String index_str = string_from_range(index + 1, name.ptr + name.len);
        if (index_str.len == 0) {
            WARN("GLTF: Attribute index is missing: %.*s", (int)name.len, name.ptr);
            return false;
        }
        else if (index_str.len > sizeof(buffer) - 1) {
            WARN("GLTF: Attribute index is too long: %.*s", (int)name.len, name.ptr);
            return false;
        }

        memcpy(buffer, index_str.ptr, index_str.len);
        buffer[index_str.len] = '\0';
        char* end = NULL;
        index_value = (int32_t)strtol(buffer, &end, 10);
        if (end != buffer + index_str.len) {
            WARN("GLTF: Failed to parse attribute index: %.*s", (int)index_str.len, index_str.ptr);
            return false;
        }
    }

    String base_name = index ? string_from_range(name.ptr, index) : name;
    if (string_eql(base_name, string_from_lit("POSITION"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_POSITION;
    }
    else if (string_eql(base_name, string_from_lit("NORMAL"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_NORMAL;
    }
    else if (string_eql(base_name, string_from_lit("TANGENT"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_TANGENT;
    }
    else if (string_eql(base_name, string_from_lit("TEXCOORD"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_TEXCOORD;
    }
    else if (string_eql(base_name, string_from_lit("COLOR"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_COLOR;
    }
    else if (string_eql(base_name, string_from_lit("JOINTS"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_JOINTS;
    }
    else if (string_eql(base_name, string_from_lit("WEIGHTS"))) {
        *out_semantic = GLTF_ATTRIBUTE_SEMANTIC_WEIGHTS;
    }
    else {
        WARN("GLTF: Unknown attribute semantic: %.*s", (int)name.len, name.ptr);
        return false;
    }

    *out_index = index_value;
    return true;
}

static bool gltf_json_parse_primitive(GLTF_Asset* asset, GLTF_Primitive* primitive, JSON_Token* primitives_tok)
{
    ASSERT(asset && primitive && primitives_tok);

    if (primitives_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Primitive is not an object");
        return false;
    }

    JSON_Token* key_tok = json_get_first_child(primitives_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("attributes"))) {
            if (val_tok->kind != JSON_TOK_OBJECT) {
                WARN("GLTF: primitive.attributes must be an object");
                return false;
            }

            primitive->attribute_count = val_tok->size / 2;
            primitive->attributes = (GLTF_Attribute*)malloc(sizeof(GLTF_Attribute) * primitive->attribute_count);
            memset(primitive->attributes, 0, sizeof(GLTF_Attribute) * primitive->attribute_count);

            int attr_index = 0;
            bool success = true;
            JSON_Token* attr_key_tok = json_get_first_child(val_tok, asset->json.toks, asset->json.tok_count);
            JSON_Token* attr_val_tok = attr_key_tok ? json_get_next(attr_key_tok, asset->json.toks, asset->json.tok_count) : NULL;
            while (attr_key_tok && attr_val_tok) {
                String attr_key = gltf_json_to_string(attr_key_tok);
                GLTF_Attribute* attr = &primitive->attributes[attr_index++];
                if (!gltf_json_parse_attribute_semantic(attr_key, &attr->semantic, &attr->index)) {
                    WARN("GLTF: Failed to parse primitive attribute semantic");
                    success = false;
                    break;
                }
                if (!gltf_json_parse_int(attr_val_tok, &attr->accessor)) {
                    WARN("GLTF: Failed to parse primitive attribute accessor");
                    success = false;
                    break;
                }

                attr_key_tok = json_get_next(attr_val_tok, asset->json.toks, asset->json.tok_count);
                attr_val_tok = attr_key_tok ? json_get_next(attr_key_tok, asset->json.toks, asset->json.tok_count) : NULL;
            }

            if (!success) {
                free(primitive->attributes);
                primitive->attributes      = NULL;
                primitive->attribute_count = 0;
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("indices"))) {
            if (!gltf_json_parse_int(val_tok, &primitive->indices)) {
                WARN("GLTF: Failed to parse primitive.indices");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("material"))) {
            if (!gltf_json_parse_int(val_tok, &primitive->material)) {
                WARN("GLTF: Failed to parse primitive.material");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("mode"))) {
            if (!gltf_json_parse_int(val_tok, &primitive->mode)) {
                WARN("GLTF: Failed to parse primitive.mode");
                return false;
            }
        }
        else {
            WARN("GLTF: Unhandled primitive key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

static bool gltf_json_parse_accessors(GLTF_Asset* asset, JSON_Token* accessors_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Accessor, asset, accessors_tok, accessors, accessor_count, gltf_json_parse_accessor);
}

static bool gltf_json_parse_accessor(GLTF_Asset* asset, GLTF_Accessor* accessor, JSON_Token* accessor_tok)
{
    if (accessor_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Accessor is not an object");
        return false;
    }
    JSON_Token* key_tok = json_get_first_child(accessor_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("name"))) {
            accessor->name = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("bufferView"))) {
            if (!gltf_json_parse_int(val_tok, &accessor->buffer_view)) {
                WARN("GLTF: Failed to parse accessor.bufferView");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("byteOffset"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&accessor->byte_offset)) {
                WARN("GLTF: Failed to parse accessor.byteOffset");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("componentType"))) {
            if (!gltf_json_parse_component_type(val_tok, &accessor->component_type)) {
                WARN("GLTF: Failed to parse accessor.componentType");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("normalized"))) {
            if (!gltf_json_parse_bool(val_tok, &accessor->normalized)) {
                WARN("GLTF: Failed to parse accessor.normalized");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("count"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&accessor->count)) {
                WARN("GLTF: Failed to parse accessor.count");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("type"))) {
            if (!gltf_json_parse_accessor_type(val_tok, &accessor->type)) {
                WARN("GLTF: Failed to parse accessor.type");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("min"))) {
            if (!gltf_json_parse_float_array_buff(val_tok, accessor->min, 16, &accessor->min_count, &asset->json)) {
                WARN("GLTF: Failed to parse accessor.min");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("max"))) {
            if (!gltf_json_parse_float_array_buff(val_tok, accessor->max, 16, &accessor->max_count, &asset->json)) {
                WARN("GLTF: Failed to parse accessor.max");
                return false;
            }
        }
        else {
            WARN("GLTF: Unhandled accessor key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

static bool gltf_json_parse_component_type(JSON_Token* tok, GLTF_Component_Type* out_type)
{
    int32_t value = 0;
    if (!gltf_json_parse_int(tok, &value)) {
        return false;
    }
    switch (value) {
        case 5120: *out_type = GLTF_COMPONENT_TYPE_BYTE;            return true;
        case 5121: *out_type = GLTF_COMPONENT_TYPE_UNSIGNED_BYTE;   return true;
        case 5122: *out_type = GLTF_COMPONENT_TYPE_SHORT;           return true;
        case 5123: *out_type = GLTF_COMPONENT_TYPE_UNSIGNED_SHORT;  return true;
        case 5125: *out_type = GLTF_COMPONENT_TYPE_UNSIGNED_INT;    return true;
        case 5126: *out_type = GLTF_COMPONENT_TYPE_FLOAT;           return true;
        default: return false;
    }
}

static bool gltf_json_parse_accessor_type(JSON_Token* tok, GLTF_Accessor_Type* out_type)
{
    if (tok->kind != JSON_TOK_STRING) {
        return false;
    }
    String type_str = gltf_json_to_string(tok);
    if (string_eql(type_str, string_from_lit("SCALAR")))    { *out_type = GLTF_ACCESSOR_TYPE_SCALAR; return true;   }
    if (string_eql(type_str, string_from_lit("VEC2")))      { *out_type = GLTF_ACCESSOR_TYPE_VEC2;   return true;   }
    if (string_eql(type_str, string_from_lit("VEC3")))      { *out_type = GLTF_ACCESSOR_TYPE_VEC3;   return true;   }
    if (string_eql(type_str, string_from_lit("VEC4")))      { *out_type = GLTF_ACCESSOR_TYPE_VEC4;   return true;   }
    if (string_eql(type_str, string_from_lit("MAT2")))      { *out_type = GLTF_ACCESSOR_TYPE_MAT2;   return true;   }
    if (string_eql(type_str, string_from_lit("MAT3")))      { *out_type = GLTF_ACCESSOR_TYPE_MAT3;   return true;   }
    if (string_eql(type_str, string_from_lit("MAT4")))      { *out_type = GLTF_ACCESSOR_TYPE_MAT4;   return true;   }
    return false;
}

static bool gltf_json_parse_buffers(GLTF_Asset* asset, JSON_Token* buffers_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Buffer, asset, buffers_tok, buffers, buffer_count, gltf_json_parse_buffer);
}

static bool gltf_json_parse_buffer(GLTF_Asset* asset, GLTF_Buffer* buffer, JSON_Token* buffer_tok)
{
    ASSERT(asset);
    ASSERT(buffer);
    ASSERT(buffer_tok);

    if (buffer_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Buffer is not an object");
        return false;
    }

    memset(buffer, 0, sizeof(GLTF_Buffer));

    JSON_Token* key_tok = json_get_first_child(buffer_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("name"))) {
            buffer->name = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("uri"))) {
            buffer->uri = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("byteLength"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&buffer->byte_length)) {
                WARN("GLTF: Failed to parse buffer.byteLength");
                return false;
            }
        }
        else {
            WARN("GLTF: Unhandled buffer key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

static bool gltf_json_parse_buffer_views(GLTF_Asset* asset, JSON_Token* buffer_views_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Buffer_View, asset, buffer_views_tok, buffer_views, buffer_view_count, gltf_json_parse_buffer_view);
}

static bool gltf_json_parse_buffer_view(GLTF_Asset* asset, GLTF_Buffer_View* buffer_view, JSON_Token* buffer_view_tok)
{
    ASSERT(asset);
    ASSERT(buffer_view);
    ASSERT(buffer_view_tok);

    if (buffer_view_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: BufferView is not an object");
        return false;
    }

    memset(buffer_view, 0, sizeof(GLTF_Buffer_View));

    JSON_Token* key_tok = json_get_first_child(buffer_view_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("name"))) {
            buffer_view->name = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("buffer"))) {
            if (!gltf_json_parse_int(val_tok, &buffer_view->buffer)) {
                WARN("GLTF: Failed to parse bufferView.buffer");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("byteOffset"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&buffer_view->byte_offset)) {
                WARN("GLTF: Failed to parse bufferView.byteOffset");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("byteLength"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&buffer_view->byte_length)) {
                WARN("GLTF: Failed to parse bufferView.byteLength");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("byteStride"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&buffer_view->byte_stride)) {
                WARN("GLTF: Failed to parse bufferView.byteStride");
                return false;
            }
        }
        else if (string_eql(key, string_from_lit("target"))) {
            if (!gltf_json_parse_int(val_tok, (int32_t*)&buffer_view->target)) {
                WARN("GLTF: Failed to parse bufferView.target");
                return false;
            }
        }
        else {
            WARN("GLTF: Unhandled bufferView key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

static bool gltf_json_parse_skins(GLTF_Asset* asset, JSON_Token* skins_tok)
{
    GLTF_JSON_PARSE_OBJECT_ARRAY(GLTF_Skin, asset, skins_tok, skins, skin_count, gltf_json_parse_skin);
}

static bool gltf_json_parse_skin(GLTF_Asset* asset, GLTF_Skin* skin, JSON_Token* skin_tok)
{
    ASSERT(asset);
    ASSERT(skin);
    ASSERT(skin_tok);

    if (skin_tok->kind != JSON_TOK_OBJECT) {
        WARN("GLTF: Skin is not an object");
        return false;
    }

    memset(skin, 0, sizeof(GLTF_Skin));

    JSON_Token* key_tok = json_get_first_child(skin_tok, asset->json.toks, asset->json.tok_count);
    JSON_Token* val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    while (key_tok && val_tok) {
        String key = gltf_json_to_string(key_tok);
        if (string_eql(key, string_from_lit("name"))) {
            skin->name = gltf_json_to_string(val_tok);
        }
        else if (string_eql(key, string_from_lit("inverseBindMatrices"))) {
            if (!gltf_json_parse_int(val_tok, &skin->inverse_bind_matrices)) {
                WARN("GLTF: Failed to parse skin.inverseBindMatrices");
                return false;
            }
            skin->flags |= GLTF_SKIN_FLAG_HAS_INVERSE_BIND_MATRICES;
        }
        else if (string_eql(key, string_from_lit("skeleton"))) {
            if (!gltf_json_parse_int(val_tok, &skin->skeleton)) {
                WARN("GLTF: Failed to parse skin.skeleton");
                return false;
            }
            skin->flags |= GLTF_SKIN_FLAG_HAS_SKELETON;
        }
        else if (string_eql(key, string_from_lit("joints"))) {
            if (!gltf_json_parse_int_array(val_tok, &skin->joints, &skin->joint_count, &asset->json)) {
                WARN("GLTF: Failed to parse skin.joints");
                return false;
            }
        }
        else {
            WARN("GLTF: Unhandled skin key: %.*s\n", (int)key.len, key.ptr);
        }

        key_tok = json_get_next(val_tok, asset->json.toks, asset->json.tok_count);
        val_tok = key_tok ? json_get_next(key_tok, asset->json.toks, asset->json.tok_count) : NULL;
    }

    return true;
}

#undef GLTF_JSON_PARSE_OBJECT_ARRAY
