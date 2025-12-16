cmake_minimum_required(VERSION 4.0)
project(vk-anim LANGUAGES C)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")

set(SDL3_GIT_REPOSITORY "https://github.com/libsdl-org/SDL.git" CACHE STRING "SDL3 git repository to fetch if system SDL3 not used")
set(SDL3_GIT_TAG "main" CACHE STRING "SDL3 git tag/branch to fetch if system SDL3 not used")

find_package(Vulkan REQUIRED)

find_package(SDL3 CONFIG QUIET)

if(NOT SDL3_FOUND)
    message(STATUS "SDL3 not found as system package or disabled. Fetching SDL3 from ${SDL3_GIT_REPOSITORY} (${SDL3_GIT_TAG})")
    include(FetchContent)
    FetchContent_Declare(
        SDL3-src
        GIT_REPOSITORY ${SDL3_GIT_REPOSITORY}
        GIT_TAG ${SDL3_GIT_TAG}
    )
    FetchContent_MakeAvailable(SDL3-src)
endif()

add_library(compilation-options INTERFACE)
target_compile_options(compilation-options INTERFACE
    $<$<OR:$<C_COMPILER_ID:GNU>,$<C_COMPILER_ID:Clang>,$<C_COMPILER_ID:AppleClang>>:
      -Wall -Wextra -Wpedantic -Werror -Wno-unused-function>
    $<$<C_COMPILER_ID:MSVC>:
      /W4 /WX>)

add_library(common-dependencies INTERFACE)
target_link_libraries(common-dependencies INTERFACE Vulkan::Vulkan SDL3::SDL3)
if (NOT WIN32)
    target_link_libraries(common-dependencies INTERFACE m)
endif ()

add_executable(${PROJECT_NAME} src/main.c)
target_link_libraries(${PROJECT_NAME} PUBLIC compilation-options common-dependencies)

message(STATUS "C standard: C${CMAKE_C_STANDARD}")
message(STATUS "Using SDL3 from: ${SDL3_GIT_REPOSITORY} (${SDL3_GIT_TAG}) (or system if found)")

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${CMAKE_BINARY_DIR}/compile_commands.json"
          "${CMAKE_SOURCE_DIR}/compile_commands.json" || (exit 0)
    COMMENT "Copying compile_commands.json to project root"
    VERBATIM)

# Shader compilation
find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslangvalidator glslangvalidator.exe)
find_program(GLSLC glslc glslc.exe)
if (GLSLANG_VALIDATOR)
    set(SHADER_COMPILER "${GLSLANG_VALIDATOR}")
    set(SHADER_COMPILER_ARGS "-V" "-o")
elseif (GLSLC)
    set(SHADER_COMPILER "${GLSLC}")
    set(SHADER_COMPILER_ARGS "-o")
else()
    message(FATAL_ERROR "No GLSL to SPIR-V compiler found! Please install glslangValidator or glslc and ensure it is in your PATH.")
endif()

set(SHADER_BINARY_DIR "${CMAKE_SOURCE_DIR}/data/shader")
set(SHADER_SOURCES
    "${CMAKE_SOURCE_DIR}/src/shader/triangle.vert.glsl"
    "${CMAKE_SOURCE_DIR}/src/shader/triangle.frag.glsl"
    "${CMAKE_SOURCE_DIR}/src/shader/mesh.vert.glsl"
    "${CMAKE_SOURCE_DIR}/src/shader/mesh.frag.glsl"
    "${CMAKE_SOURCE_DIR}/src/shader/skinned-mesh.vert.glsl"
)

set(GENERATED_SPV_FILES "")
foreach(SHADER_SOURCE IN LISTS SHADER_SOURCES)
    get_filename_component(SHADER_FILENAME ${SHADER_SOURCE} NAME_WLE)
    set(SPIRV_OUTPUT "${SHADER_BINARY_DIR}/${SHADER_FILENAME}.spv")
    list(APPEND GENERATED_SPV_FILES ${SPIRV_OUTPUT})
    if (SHADER_COMPILER)
        add_custom_command(
            OUTPUT ${SPIRV_OUTPUT}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_BINARY_DIR}
            COMMAND ${SHADER_COMPILER} ${SHADER_COMPILER_ARGS} ${SPIRV_OUTPUT} ${SHADER_SOURCE}
            DEPENDS ${SHADER_SOURCE}
            COMMENT "Compiling shader: ${SHADER_SOURCE} -> ${SPIRV_OUTPUT}"
            VERBATIM
        )
    endif()
endforeach()

add_custom_target(shaders ALL
    DEPENDS ${GENERATED_SPV_FILES}
    COMMENT "Building all shaders (GLSL -> SPIR-V)")

add_dependencies(${PROJECT_NAME} shaders)

add_executable(json_test test/json_test.c)
target_link_libraries(json_test PRIVATE compilation-options common-dependencies)
