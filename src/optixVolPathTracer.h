/*

 * SPDX-FileCopyrightText: Copyright (c) 2019 - 2024  NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <optix.h>

// CUDA driver API types (needed for PathTracerState)
#include <cuda.h>

#if defined(__CUDACC__) || defined(__INTELLISENSE__)
// Include OptiX device functions for CUDA compilation
#include <optix_device.h>
// Include CUDA math functions for type conversions
#include <cuda_runtime.h>
#endif

// IntelliSense workaround for CUDA intrinsics
#ifdef __INTELLISENSE__
inline unsigned int __float_as_uint(float x) { return *reinterpret_cast<unsigned int *>(&x); }
inline float __uint_as_float(unsigned int x) { return *reinterpret_cast<float *>(&x); }
#endif

// Include OptiX payload utilities
#include "optixPayloadUtils.h"

//------------------------------------------------------------------------------
// Application-specific payload definitions
//------------------------------------------------------------------------------

constexpr unsigned int RAY_TYPE_COUNT = 1;

constexpr OptixPayloadTypeID PAYLOAD_TYPE_RADIANCE = OPTIX_PAYLOAD_TYPE_ID_0;

//------------------------------------------------------------------------------
// RadiancePRD Payload Definition with Embedded Semantics
// Define fields once with semantics, everything else is generated automatically
//------------------------------------------------------------------------------

// clang-format off
#define RADIANCE_PRD_FIELDS_WITH_SEMANTICS(X, ...)                                                                \
    /* Input fields: caller writes & reads, CH reads & writes */                                                  \
    X(float3,   attenuation,            TRACE_CALLER_READ_WRITE,    CH_READ_WRITE,  MS_NONE,    ##__VA_ARGS__)    \
    X(unsigned, seed,                   TRACE_CALLER_READ_WRITE,    CH_READ_WRITE,  MS_NONE,    ##__VA_ARGS__)    \
    X(int,      depth,                  TRACE_CALLER_READ_WRITE,    CH_READ_WRITE,  MS_NONE,    ##__VA_ARGS__)    \
    X(unsigned, image_index,            TRACE_CALLER_READ_WRITE,    CH_READ_WRITE,  MS_NONE,    ##__VA_ARGS__)    \
    X(unsigned, num_params_hit,         TRACE_CALLER_READ_WRITE,    CH_READ_WRITE,  MS_NONE,    ##__VA_ARGS__)    \
    X(float3,   sensor_importance,      TRACE_CALLER_READ_WRITE,    CH_READ_WRITE,  MS_NONE,    ##__VA_ARGS__)    \
    X(bool,     sample_X_n,             TRACE_CALLER_READ_WRITE,    CH_READ,        MS_NONE,    ##__VA_ARGS__)    \
    /* Output fields: CH/MS write, caller reads */                                                                \
    X(float3,   emitted,                TRACE_CALLER_READ,          CH_WRITE,       MS_WRITE,   ##__VA_ARGS__)    \
    X(float3,   radiance,               TRACE_CALLER_READ,          CH_WRITE,       MS_WRITE,   ##__VA_ARGS__)    \
    X(float3,   origin,                 TRACE_CALLER_READ,          CH_WRITE,       MS_NONE,    ##__VA_ARGS__)    \
    X(float3,   direction,              TRACE_CALLER_READ,          CH_WRITE,       MS_NONE,    ##__VA_ARGS__)    \
    X(int,      done,                   TRACE_CALLER_READ,          CH_WRITE,       MS_WRITE,   ##__VA_ARGS__)
// clang-format on

DEFINE_PAYLOAD_STRUCT(RadiancePRD, RADIANCE_PRD_FIELDS_WITH_SEMANTICS)
GENERATE_PAYLOAD_SEMANTICS_ARRAY(RadiancePRD, RADIANCE_PRD_FIELDS_WITH_SEMANTICS)
#define radiancePayloadSemantics RadiancePRD_payload_semantics

#define RadiancePRD_EXPAND_ARRAY(arr, idx) \
    SKIP_FIRST_ARG(RADIANCE_PRD_FIELDS_WITH_SEMANTICS(EMIT_AUTO_EXPANSION, arr, idx))

#if defined(__CUDACC__) || defined(__INTELLISENSE__)
GENERATE_PAYLOAD_LOAD_FUNCTIONS(RadiancePRD, RADIANCE_PRD_FIELDS_WITH_SEMANTICS)
GENERATE_PAYLOAD_STORE_FUNCTIONS(RadiancePRD, RADIANCE_PRD_FIELDS_WITH_SEMANTICS)
#endif

struct ParallelogramLight
{
    float3 corner;
    float3 v1, v2;
    float3 normal;
    float3 emission;
};

struct DirectionalLight
{
    float3 direction;
    float3 emission;
};

struct EdgeInfo
{
    int v0_idx;     // First vertex index of the edge
    int v1_idx;     // Second vertex index of the edge
    int tri1_idx;   // First adj. triangle index (always present)
    int tri2_idx;   // Second adj. triangle index (-1 if boundary edge)
    float3 normal1; // Normal of first triangle
    float3 normal2; // Normal of second triangle (zero if boundary)
};

struct Params
{
    unsigned int launch_seed;
    float4 *accum_buffer;
    uchar4 *frame_buffer;
    uchar4 *gradient_buffer;
    float4 *frame_buffer_radiance;
    float4 *gradient_buffer_radiance;
    unsigned int width;
    unsigned int height;
    unsigned int samples_per_launch;

    float3 eye;
    float3 U;
    float3 V;
    float3 W;

    ParallelogramLight light; // TODO: make light list
    DirectionalLight directional_light;
    OptixTraversableHandle handle;

    float3 parameter;
    float epsilon; // Finite difference epsilon for gradient computation

    EdgeInfo *edges;
    unsigned int num_edges;
    float4 *vertices;
    float4 *vertices_deformed;
    unsigned int num_vertices;

    // per-ray shader buffer (when payload gets too large to fit; limited to 32)
    float3 *x_N;
    float3 *x_N_normal;
    float3 *x_N_f;
    bool *x_N_mask;
    float *pdf_throughput;
    float *pdf_radiance;
    float3 *gradient_throughput;
    float3 *gradient_radiance;
};

//------------------------------------------------------------------------------
// OptiX Path Tracer State - Moved from .cpp to header for shared access
//------------------------------------------------------------------------------
struct PathTracerState
{
    // OptiX context and handles
    OptixDeviceContext context = 0;
    OptixTraversableHandle gas_handle = 0;
    CUdeviceptr d_gas_output_buffer = 0;

    // PTX module and pipeline configuration
    OptixModule ptx_module = 0;
    OptixPipelineCompileOptions pipeline_compile_options = {};
    OptixPipeline pipeline = 0;

    // Program groups
    OptixProgramGroup raygen_prog_group = 0;
    OptixProgramGroup radiance_miss_group = 0;
    OptixProgramGroup radiance_hit_group = 0;

    // Shader binding table
    OptixShaderBindingTable sbt = {};

    // Launch parameters
    Params params = {};
    CUdeviceptr d_params = 0;

    // Mesh data on device
    CUdeviceptr d_vertices = 0;
    size_t d_vertices_size = 0;
    CUdeviceptr d_edges = 0;
    size_t d_edges_size = 0;
    CUdeviceptr d_vertices_deformed = 0;
    size_t d_vertices_deformed_size = 0;

    // CUDA stream
    CUstream stream = 0;
};

struct RayGenData
{
};

struct MissData
{
    float4 bg_color;
};

struct HitGroupData
{
    float3 emission_color;
    float3 diffuse_color;
    bool is_parameter;
};

//------------------------------------------------------------------------------
// Function declarations - implementations in util.cpp and pipeline.cpp
//------------------------------------------------------------------------------

// Forward declaration for sutil type (host-only)
#if !defined(__CUDACC__) || defined(__INTELLISENSE__)
namespace sutil
{
    template <typename T>
    class CUDAOutputBuffer;
}

// Utility functions (util.cpp)
void printUsageAndExit(const char *argv0);
void handleCameraUpdate(Params &params);
void handleResize(sutil::CUDAOutputBuffer<uchar4> &output_buffer, Params &params);
void updateState(sutil::CUDAOutputBuffer<uchar4> &output_buffer, Params &params);
void createContext(PathTracerState &state);

void createPipelineStates(PathTracerState &state);
void cleanupPipelineStates(PathTracerState &state);
#endif
