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

add_executable(${PROJECT_NAME} src/main.c)
target_link_libraries(${PROJECT_NAME} PRIVATE Vulkan::Vulkan SDL3::SDL3 compilation-options)
if (NOT WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE m)
endif ()

message(STATUS "C standard: C${CMAKE_C_STANDARD}")
message(STATUS "Using SDL3 from: ${SDL3_GIT_REPOSITORY} (${SDL3_GIT_TAG}) (or system if found)")

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${CMAKE_BINARY_DIR}/compile_commands.json"
          "${CMAKE_SOURCE_DIR}/compile_commands.json" || (exit 0)
    COMMENT "Copying compile_commands.json to project root"
    VERBATIM)

