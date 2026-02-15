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

#include <glad/glad.h> // Needs to be included before gl_interop

#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <sampleConfig.h>

#include <sutil/CUDAOutputBuffer.h>
#include <sutil/Camera.h>
#include <sutil/Exception.h>
#include <sutil/GLDisplay.h>
#include <sutil/Matrix.h>
#include <sutil/Trackball.h>
#include <sutil/sutil.h>
#include <sutil/vec_math.h>
#include <optix_stack_size.h>

#include <GLFW/glfw3.h>

#include "optixVolPathTracer.h"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

bool resize_dirty = false;
bool minimized = false;

// Camera state
bool camera_changed = true;
sutil::Camera camera;
sutil::Trackball trackball;

// Mouse state
int32_t mouse_button = -1;

//------------------------------------------------------------------------------
//
// Local types
// TODO: some of these should move to sutil or optix util header
//
//------------------------------------------------------------------------------

struct RenderResult
{
    std::vector<uchar4> color_data;
    int width;
    int height;

    // Helper function to create ImageBuffer object for saving
    sutil::ImageBuffer getColorBuffer() const
    {
        sutil::ImageBuffer buffer;
        buffer.data = const_cast<void *>(static_cast<const void *>(color_data.data()));
        buffer.width = width;
        buffer.height = height;
        buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;
        return buffer;
    }
};

template <typename T>
struct Record
{
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

typedef Record<RayGenData> RayGenRecord;
typedef Record<MissData> MissRecord;
typedef Record<HitGroupData> HitGroupRecord;

struct Vertex
{
    float x, y, z, pad;
};

struct IndexedTriangle
{
    uint32_t v1, v2, v3, pad;
};

struct Instance
{
    float transform[12];
};

// PathTracerState moved to optixPathTracer.h

//------------------------------------------------------------------------------
//
// Scene data
//
//------------------------------------------------------------------------------

const int32_t TRIANGLE_COUNT = 32;
const int32_t MAT_COUNT = 4;

const static std::array<Vertex, TRIANGLE_COUNT * 3> g_vertices =
    {{// Floor  -- white lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 559.2f, 0.0f},
      {556.0f, 0.0f, 559.2f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {556.0f, 0.0f, 559.2f, 0.0f},
      {556.0f, 0.0f, 0.0f, 0.0f},

      // Ceiling -- white lambert
      {0.0f, 548.8f, 0.0f, 0.0f},
      {556.0f, 548.8f, 0.0f, 0.0f},
      {556.0f, 548.8f, 559.2f, 0.0f},

      {0.0f, 548.8f, 0.0f, 0.0f},
      {556.0f, 548.8f, 559.2f, 0.0f},
      {0.0f, 548.8f, 559.2f, 0.0f},

      // Back wall -- white lambert
      {0.0f, 0.0f, 559.2f, 0.0f},
      {0.0f, 548.8f, 559.2f, 0.0f},
      {556.0f, 548.8f, 559.2f, 0.0f},

      {0.0f, 0.0f, 559.2f, 0.0f},
      {556.0f, 548.8f, 559.2f, 0.0f},
      {556.0f, 0.0f, 559.2f, 0.0f},

      // Right wall -- green lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 548.8f, 0.0f, 0.0f},
      {0.0f, 548.8f, 559.2f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 548.8f, 559.2f, 0.0f},
      {0.0f, 0.0f, 559.2f, 0.0f},

      // Left wall -- red lambert
      {556.0f, 0.0f, 0.0f, 0.0f},
      {556.0f, 0.0f, 559.2f, 0.0f},
      {556.0f, 548.8f, 559.2f, 0.0f},

      {556.0f, 0.0f, 0.0f, 0.0f},
      {556.0f, 548.8f, 559.2f, 0.0f},
      {556.0f, 548.8f, 0.0f, 0.0f},

      // Short block -- white lambert
      {130.0f, 165.0f, 65.0f, 0.0f},
      {82.0f, 165.0f, 225.0f, 0.0f},
      {242.0f, 165.0f, 274.0f, 0.0f},

      {130.0f, 165.0f, 65.0f, 0.0f},
      {242.0f, 165.0f, 274.0f, 0.0f},
      {290.0f, 165.0f, 114.0f, 0.0f},

      {290.0f, 0.0f, 114.0f, 0.0f},
      {290.0f, 165.0f, 114.0f, 0.0f},
      {240.0f, 165.0f, 272.0f, 0.0f},

      {290.0f, 0.0f, 114.0f, 0.0f},
      {240.0f, 165.0f, 272.0f, 0.0f},
      {240.0f, 0.0f, 272.0f, 0.0f},

      {130.0f, 0.0f, 65.0f, 0.0f},
      {130.0f, 165.0f, 65.0f, 0.0f},
      {290.0f, 165.0f, 114.0f, 0.0f},

      {130.0f, 0.0f, 65.0f, 0.0f},
      {290.0f, 165.0f, 114.0f, 0.0f},
      {290.0f, 0.0f, 114.0f, 0.0f},

      {82.0f, 0.0f, 225.0f, 0.0f},
      {82.0f, 165.0f, 225.0f, 0.0f},
      {130.0f, 165.0f, 65.0f, 0.0f},

      {82.0f, 0.0f, 225.0f, 0.0f},
      {130.0f, 165.0f, 65.0f, 0.0f},
      {130.0f, 0.0f, 65.0f, 0.0f},

      {240.0f, 0.0f, 272.0f, 0.0f},
      {240.0f, 165.0f, 272.0f, 0.0f},
      {82.0f, 165.0f, 225.0f, 0.0f},

      {240.0f, 0.0f, 272.0f, 0.0f},
      {82.0f, 165.0f, 225.0f, 0.0f},
      {82.0f, 0.0f, 225.0f, 0.0f},

      // Tall block -- white lambert
      {423.0f, 330.0f, 247.0f, 0.0f},
      {265.0f, 330.0f, 296.0f, 0.0f},
      {314.0f, 330.0f, 455.0f, 0.0f},

      {423.0f, 330.0f, 247.0f, 0.0f},
      {314.0f, 330.0f, 455.0f, 0.0f},
      {472.0f, 330.0f, 406.0f, 0.0f},

      {423.0f, 0.0f, 247.0f, 0.0f},
      {423.0f, 330.0f, 247.0f, 0.0f},
      {472.0f, 330.0f, 406.0f, 0.0f},

      {423.0f, 0.0f, 247.0f, 0.0f},
      {472.0f, 330.0f, 406.0f, 0.0f},
      {472.0f, 0.0f, 406.0f, 0.0f},

      {472.0f, 0.0f, 406.0f, 0.0f},
      {472.0f, 330.0f, 406.0f, 0.0f},
      {314.0f, 330.0f, 456.0f, 0.0f},

      {472.0f, 0.0f, 406.0f, 0.0f},
      {314.0f, 330.0f, 456.0f, 0.0f},
      {314.0f, 0.0f, 456.0f, 0.0f},

      {314.0f, 0.0f, 456.0f, 0.0f},
      {314.0f, 330.0f, 456.0f, 0.0f},
      {265.0f, 330.0f, 296.0f, 0.0f},

      {314.0f, 0.0f, 456.0f, 0.0f},
      {265.0f, 330.0f, 296.0f, 0.0f},
      {265.0f, 0.0f, 296.0f, 0.0f},

      {265.0f, 0.0f, 296.0f, 0.0f},
      {265.0f, 330.0f, 296.0f, 0.0f},
      {423.0f, 330.0f, 247.0f, 0.0f},

      {265.0f, 0.0f, 296.0f, 0.0f},
      {423.0f, 330.0f, 247.0f, 0.0f},
      {423.0f, 0.0f, 247.0f, 0.0f},

      // Ceiling light -- emmissive
      {343.0f, 548.6f, 227.0f, 0.0f},
      {213.0f, 548.6f, 227.0f, 0.0f},
      {213.0f, 548.6f, 332.0f, 0.0f},

      {343.0f, 548.6f, 227.0f, 0.0f},
      {213.0f, 548.6f, 332.0f, 0.0f},
      {343.0f, 548.6f, 332.0f, 0.0f}}};

static std::array<uint32_t, TRIANGLE_COUNT> g_mat_indices = {{
    0, 0,                         // Floor         -- white lambert
    0, 0,                         // Ceiling       -- white lambert
    0, 0,                         // Back wall     -- white lambert
    1, 1,                         // Right wall    -- green lambert
    2, 2,                         // Left wall     -- red lambert
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // Short block   -- white lambert
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // Tall block    -- white lambert
    3, 3                          // Ceiling light -- emmissive
}};

const std::array<float3, MAT_COUNT> g_emission_colors =
    {{
        {0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {165.0f, 165.0f, 55.0f}, // {1.0f, 1.0f, 0.33333f}, //
    }};

const std::array<float3, MAT_COUNT> g_diffuse_colors =
    {{{0.80f, 0.80f, 0.80f},
      {0.05f, 0.80f, 0.05f},
      {0.80f, 0.05f, 0.05f},
      {0.50f, 0.00f, 0.00f}}};

//------------------------------------------------------------------------------
//
// Helper functions
// TODO: some of these should move to sutil or optix util header
//------------------------------------------------------------------------------
//
// Launch parameters and kernel invocation
//
//------------------------------------------------------------------------------

void initLaunchParams(PathTracerState &state, int32_t samples_per_launch)
{
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.accum_buffer),
        state.params.width * state.params.height * sizeof(float4)));
    state.params.frame_buffer = nullptr; // Will be set when output buffer is mapped

    state.params.samples_per_launch = samples_per_launch;
    state.params.launch_seed = 0u;

    state.params.light.emission = make_float3(165.0f, 165.0f, 55.0f);
    state.params.light.corner = make_float3(343.0f, 548.5f, 227.0f);
    state.params.light.v1 = make_float3(0.0f, 0.0f, 105.0f);
    state.params.light.v2 = make_float3(-130.0f, 0.0f, 0.0f);
    state.params.light.normal = normalize(cross(state.params.light.v1, state.params.light.v2));

    // Initialize directional light
    state.params.directional_light.direction = normalize(make_float3(0.0f, -1.0f, 0.0f));
    state.params.directional_light.emission = make_float3(1.0f, 1.0f, 1.0f);

    // Initialize volumetric path tracing parameters
    // sigma_a: absorption coefficient (controls how quickly light is absorbed)
    // For Cornell box (~550 units), use small values. Mean free path ≈ 1/sigma_t
    state.params.sigma_a = make_float3(0.00002f, 0.00002f, 0.00002f);
    // rho: single-scattering albedo in [0, 1), probability of scattering vs absorption
    // rho = sigma_s / sigma_t. Higher = more scattering, less absorption.
    // sigma_s = rho / (1 - rho) * sigma_a
    // With rho=0.9, sigma_a=0.002: sigma_s=0.018, sigma_t=0.02, mean free path=50 units
    state.params.rho = make_float3(0.93f, 0.93f, 0.93f);
    // Russian roulette survival probability
    state.params.rr_q = 0.95f;

    CUDA_CHECK(cudaStreamCreate(&state.stream));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&state.d_params), sizeof(Params)));
}

void launchSubframe(
    sutil::CUDAOutputBuffer<uchar4> &output_buffer,
    PathTracerState &state)
{
    // Launch
    uchar4 *result_buffer_data = output_buffer.map();
    state.params.frame_buffer = result_buffer_data;

    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<void *>(state.d_params),
        &state.params, sizeof(Params),
        cudaMemcpyHostToDevice, state.stream));

    OPTIX_CHECK(optixLaunch(
        state.pipeline,
        state.stream,
        reinterpret_cast<CUdeviceptr>(state.d_params),
        sizeof(Params),
        &state.sbt,
        state.params.width,  // launch width
        state.params.height, // launch height
        1                    // launch depth
        ));
    output_buffer.unmap();
    CUDA_SYNC_CHECK();
}

void initCameraState()
{
    camera.setEye(make_float3(278.0f, 273.0f, -900.0f));
    camera.setLookat(make_float3(278.0f, 273.0f, 330.0f));
    camera.setUp(make_float3(0.0f, 1.0f, 0.0f));
    camera.setFovY(35.0f);
    camera_changed = true;

    trackball.setCamera(&camera);
    trackball.setMoveSpeed(10.0f);
    trackball.setReferenceFrame(
        make_float3(1.0f, 0.0f, 0.0f),
        make_float3(0.0f, 0.0f, 1.0f),
        make_float3(0.0f, 1.0f, 0.0f));
    trackball.setGimbalLock(true);
}

// Helper: Allocate or reuse device memory if size matches
static void allocateOrReuseDeviceMemory(CUdeviceptr &device_ptr, size_t &allocated_size, size_t required_size)
{
    if (allocated_size != required_size)
    {
        if (device_ptr != 0)
        {
            CUDA_CHECK(cudaFree(reinterpret_cast<void *>(device_ptr)));
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_ptr), required_size));
        allocated_size = required_size;
    }
}

// Helper: Upload vertex data to device
static void uploadVertexData(PathTracerState &state, const std::array<Vertex, TRIANGLE_COUNT * 3> &vertices)
{
    const size_t vertices_size_in_bytes = vertices.size() * sizeof(Vertex);
    allocateOrReuseDeviceMemory(state.d_vertices, state.d_vertices_size, vertices_size_in_bytes);

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(state.d_vertices),
        vertices.data(), vertices_size_in_bytes,
        cudaMemcpyHostToDevice));

    state.params.vertices = reinterpret_cast<float4 *>(state.d_vertices);
}

// Helper: Build the acceleration structure
static void buildAccelerationStructure(PathTracerState &state, size_t num_vertices)
{
    CUdeviceptr d_mat_indices = 0;
    const size_t mat_indices_size_in_bytes = g_mat_indices.size() * sizeof(uint32_t);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_mat_indices), mat_indices_size_in_bytes));
    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_mat_indices),
        g_mat_indices.data(),
        mat_indices_size_in_bytes,
        cudaMemcpyHostToDevice));

    //
    // Build triangle GAS
    //
    uint32_t triangle_input_flags[MAT_COUNT] = // One per SBT record for this build input
        {
            OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
            OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
            OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
            OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT};

    OptixBuildInput triangle_input = {};
    triangle_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triangle_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triangle_input.triangleArray.vertexStrideInBytes = sizeof(Vertex);
    triangle_input.triangleArray.numVertices = static_cast<uint32_t>(num_vertices);
    triangle_input.triangleArray.vertexBuffers = &state.d_vertices;
    triangle_input.triangleArray.flags = triangle_input_flags;
    triangle_input.triangleArray.numSbtRecords = MAT_COUNT;
    triangle_input.triangleArray.sbtIndexOffsetBuffer = d_mat_indices;
    triangle_input.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint32_t);
    triangle_input.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint32_t);

    OptixAccelBuildOptions accel_options = {};
    accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes gas_buffer_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        state.context,
        &accel_options,
        &triangle_input,
        1, // num_build_inputs
        &gas_buffer_sizes));

    CUdeviceptr d_temp_buffer;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_temp_buffer), gas_buffer_sizes.tempSizeInBytes));

    // Free old GAS if it exists
    if (state.d_gas_output_buffer != 0)
    {
        CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_gas_output_buffer)));
        state.d_gas_output_buffer = 0;
    }

    // non-compacted output
    CUdeviceptr d_buffer_temp_output_gas_and_compacted_size;
    size_t compactedSizeOffset = roundUp<size_t>(gas_buffer_sizes.outputSizeInBytes, 8ull);
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&d_buffer_temp_output_gas_and_compacted_size),
        compactedSizeOffset + 8));

    OptixAccelEmitDesc emitProperty = {};
    emitProperty.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emitProperty.result = (CUdeviceptr)((char *)d_buffer_temp_output_gas_and_compacted_size + compactedSizeOffset);

    OPTIX_CHECK(optixAccelBuild(
        state.context,
        0, // CUDA stream
        &accel_options,
        &triangle_input,
        1, // num build inputs
        d_temp_buffer,
        gas_buffer_sizes.tempSizeInBytes,
        d_buffer_temp_output_gas_and_compacted_size,
        gas_buffer_sizes.outputSizeInBytes,
        &state.gas_handle,
        &emitProperty, // emitted property list
        1              // num emitted properties
        ));

    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_temp_buffer)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(d_mat_indices)));

    size_t compacted_gas_size;
    CUDA_CHECK(cudaMemcpy(&compacted_gas_size, (void *)emitProperty.result, sizeof(size_t), cudaMemcpyDeviceToHost));

    if (compacted_gas_size < gas_buffer_sizes.outputSizeInBytes)
    {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&state.d_gas_output_buffer), compacted_gas_size));

        // use handle as input and output
        OPTIX_CHECK(optixAccelCompact(state.context, 0, state.gas_handle, state.d_gas_output_buffer, compacted_gas_size, &state.gas_handle));

        CUDA_CHECK(cudaFree((void *)d_buffer_temp_output_gas_and_compacted_size));
    }
    else
    {
        state.d_gas_output_buffer = d_buffer_temp_output_gas_and_compacted_size;
    }

    // Update params to point to the new GAS handle
    state.params.handle = state.gas_handle;
}

// Update mesh acceleration structure with new vertex data
// Efficiently reuses GPU memory when buffer sizes remain constant
// Automatically rebuilds OptiX acceleration structure and updates params.handle
void updateMeshAccel(PathTracerState &state, const std::array<Vertex, TRIANGLE_COUNT * 3> &vertices)
{
    // Upload vertex data (reuses memory if size matches)
    uploadVertexData(state, vertices);

    // Build or rebuild the acceleration structure
    buildAccelerationStructure(state, vertices.size());
}

void createSBT(
    PathTracerState &state,
    const std::array<float3, MAT_COUNT> &d_emission_colors,
    const std::array<float3, MAT_COUNT> &d_diffuse_colors)
{
    CUdeviceptr d_raygen_record;
    const size_t raygen_record_size = sizeof(RayGenRecord);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_raygen_record), raygen_record_size));

    RayGenRecord rg_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(state.raygen_prog_group, &rg_sbt));

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_raygen_record),
        &rg_sbt,
        raygen_record_size,
        cudaMemcpyHostToDevice));

    CUdeviceptr d_miss_records;
    const size_t miss_record_size = sizeof(MissRecord);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_miss_records), miss_record_size * RAY_TYPE_COUNT));

    MissRecord ms_sbt[1];
    OPTIX_CHECK(optixSbtRecordPackHeader(state.radiance_miss_group, &ms_sbt[0]));
    // ms_sbt[0].data.bg_color = make_float4(0.53f, 0.81f, 0.92f, 1.0f); // Sky blue
    ms_sbt[0].data.bg_color = make_float4(0.0f, 0.0f, 0.0f, 1.0f);

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_miss_records),
        ms_sbt,
        miss_record_size * RAY_TYPE_COUNT,
        cudaMemcpyHostToDevice));

    CUdeviceptr d_hitgroup_records;
    const size_t hitgroup_record_size = sizeof(HitGroupRecord);
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&d_hitgroup_records),
        hitgroup_record_size * RAY_TYPE_COUNT * MAT_COUNT));

    HitGroupRecord hitgroup_records[RAY_TYPE_COUNT * MAT_COUNT];
    for (int i = 0; i < MAT_COUNT; ++i)
    {
        {
            const int sbt_idx = i * RAY_TYPE_COUNT + 0; // SBT for radiance ray-type for ith material

            OPTIX_CHECK(optixSbtRecordPackHeader(state.radiance_hit_group, &hitgroup_records[sbt_idx]));
            hitgroup_records[sbt_idx].data.emission_color = d_emission_colors[i];
            hitgroup_records[sbt_idx].data.diffuse_color = d_diffuse_colors[i];
        }

        // Note that we do not need to use any program groups for occlusion
        // rays as they are traced as 'probe rays' with no shading.
    }

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(d_hitgroup_records),
        hitgroup_records,
        hitgroup_record_size * RAY_TYPE_COUNT * MAT_COUNT,
        cudaMemcpyHostToDevice));

    state.sbt.raygenRecord = d_raygen_record;
    state.sbt.missRecordBase = d_miss_records;
    state.sbt.missRecordStrideInBytes = static_cast<uint32_t>(miss_record_size);
    state.sbt.missRecordCount = RAY_TYPE_COUNT;
    state.sbt.hitgroupRecordBase = d_hitgroup_records;
    state.sbt.hitgroupRecordStrideInBytes = static_cast<uint32_t>(hitgroup_record_size);
    state.sbt.hitgroupRecordCount = RAY_TYPE_COUNT * MAT_COUNT;
}

RenderResult render(PathTracerState &state, sutil::CUDAOutputBufferType output_buffer_type, int seed = 0)
{
    sutil::CUDAOutputBuffer<uchar4> output_buffer(output_buffer_type, state.params.width, state.params.height);

    state.params.launch_seed = seed;

    handleCameraUpdate(state.params);
    handleResize(output_buffer, state.params);
    launchSubframe(output_buffer, state);

    // Copy data to avoid dangling pointers
    RenderResult result;
    result.width = output_buffer.width();
    result.height = output_buffer.height();

    const size_t pixel_count = result.width * result.height;

    // Copy uchar4 color data
    result.color_data.resize(pixel_count);
    std::memcpy(result.color_data.data(), output_buffer.getHostPointer(), pixel_count * sizeof(uchar4));

    return result;
}

void cleanupState(PathTracerState &state)
{
    cleanupPipelineStates(state);
    OPTIX_CHECK(optixDeviceContextDestroy(state.context));

    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.sbt.raygenRecord)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.sbt.missRecordBase)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.sbt.hitgroupRecordBase)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.params.accum_buffer)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_params)));
}

void cleanupMeshAccel(PathTracerState &state)
{
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_vertices)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_gas_output_buffer)));
}

//------------------------------------------------------------------------------
//
// Main
//
//------------------------------------------------------------------------------

int main(int argc, char *argv[])
{
    PathTracerState state;
    state.params.width = 1920;
    state.params.height = 1080;
    sutil::CUDAOutputBufferType output_buffer_type = sutil::CUDAOutputBufferType::CUDA_DEVICE;

    int32_t SAMPLES_PER_LAUNCH = 512 * 512;

    //
    // Parse command line options
    //
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--launch-samples" || arg == "-s")
        {
            if (i >= argc - 1)
                printUsageAndExit(argv[0]);
            SAMPLES_PER_LAUNCH = atoi(argv[++i]);
        }
        else
        {
            std::cerr << "Unknown option '" << argv[i] << "'\n";
            printUsageAndExit(argv[0]);
        }
    }

    try
    {
        initCameraState();

        //
        // Set up OptiX state
        //
        createContext(state);
        createPipelineStates(state);
        createSBT(state, g_emission_colors, g_diffuse_colors);

        // Set up scene geometry
        updateMeshAccel(state, g_vertices);
        initLaunchParams(state, SAMPLES_PER_LAUNCH);

        // Render 60 frames rotating 360 degrees around Y-axis
        const int num_frames = 60;
        const float3 scene_center = make_float3(278.0f, 273.0f, 330.0f);
        const float radius = 2100.0f; // Distance from center

        std::cout << "Rendering " << num_frames << " frames..." << std::endl;

        for (int frame = 56; frame < num_frames; ++frame)
        {
            // Calculate rotation angle
            const float angle = (2.0f * M_PIf) * frame / num_frames - 3.0f * M_PIf / 4;

            // Calculate new camera position rotating around scene center
            const float3 eye = make_float3(
                scene_center.x + radius * cosf(angle),
                scene_center.y, // Keep Y constant
                scene_center.z + radius * sinf(angle));

            // Update camera
            camera.setEye(eye);
            camera.setLookat(scene_center);
            camera.setUp(make_float3(0.0f, 1.0f, 0.0f));
            camera_changed = true;

            // Render frame
            auto result = render(state, output_buffer_type, frame);

            // Save frame with zero-padded filename
            char filename[256];
            snprintf(filename, sizeof(filename), "misc/output/frame_%03d.png", frame);
            sutil::saveImage(filename, result.getColorBuffer(), false);

            std::cout << "Frame " << (frame + 1) << "/" << num_frames << " saved to " << filename << std::endl;
        }

        std::cout << "Animation complete! " << num_frames << " frames rendered." << std::endl;

        cleanupState(state);
        cleanupMeshAccel(state);
    }
    catch (std::exception &e)
    {
        std::cerr << "Caught exception: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
