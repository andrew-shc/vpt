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
    std::vector<uchar4> gradient_data;
    std::vector<float4> color_radiance_data;
    std::vector<float4> gradient_radiance_data;
    mutable std::vector<uchar4> gradient_red_blue_cache; // Cache for red/blue visualization
    int width;
    int height;

    // Helper functions to create ImageBuffer objects for saving
    sutil::ImageBuffer getColorBuffer() const
    {
        sutil::ImageBuffer buffer;
        buffer.data = const_cast<void *>(static_cast<const void *>(color_data.data()));
        buffer.width = width;
        buffer.height = height;
        buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;
        return buffer;
    }

    sutil::ImageBuffer getGradientBuffer() const
    {
        sutil::ImageBuffer buffer;
        buffer.data = const_cast<void *>(static_cast<const void *>(gradient_data.data()));
        buffer.width = width;
        buffer.height = height;
        buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;
        return buffer;
    }

    // Get gradient buffer with red/blue color scheme (averaged across RGB)
    sutil::ImageBuffer getGradientBufferRedBlue(float scale = 150.0f) const
    {
        // Reuse cache to avoid memory issues
        gradient_red_blue_cache.resize(width * height);

        for (int idx = 0; idx < width * height; ++idx)
        {
            float4 grad = gradient_radiance_data[idx];

            // Average gradients across RGB channels
            float grad_avg = (grad.x + grad.y + grad.z) / 3.0f;

            // Apply scale for visualization
            float grad_scaled = grad_avg * scale;

            unsigned char red = 0;
            unsigned char blue = 0;

            if (grad_scaled > 0.0f)
            {
                // Positive gradient -> red channel
                red = static_cast<unsigned char>(std::min(grad_scaled * 255.0f, 255.0f));
            }
            else
            {
                // Negative gradient -> blue channel
                blue = static_cast<unsigned char>(std::min(-grad_scaled * 255.0f, 255.0f));
            }

            gradient_red_blue_cache[idx].x = red;
            gradient_red_blue_cache[idx].y = 0; // Green = 0
            gradient_red_blue_cache[idx].z = blue;
            gradient_red_blue_cache[idx].w = 255;
        }

        sutil::ImageBuffer buffer;
        buffer.data = const_cast<void *>(static_cast<const void *>(gradient_red_blue_cache.data()));
        buffer.width = width;
        buffer.height = height;
        buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;
        return buffer;
    }

    sutil::ImageBuffer getColorRadianceBuffer() const
    {
        sutil::ImageBuffer buffer;
        buffer.data = const_cast<void *>(static_cast<const void *>(color_radiance_data.data()));
        buffer.width = width;
        buffer.height = height;
        buffer.pixel_format = sutil::BufferImageFormat::FLOAT4;
        return buffer;
    }

    sutil::ImageBuffer getGradientRadianceBuffer() const
    {
        sutil::ImageBuffer buffer;
        buffer.data = const_cast<void *>(static_cast<const void *>(gradient_radiance_data.data()));
        buffer.width = width;
        buffer.height = height;
        buffer.pixel_format = sutil::BufferImageFormat::FLOAT4;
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
const int32_t MAT_COUNT = 5;

const float y_pos_param_gt = -300.0f;

const static std::array<Vertex, TRIANGLE_COUNT * 3> g_vertices_gt =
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
      {423.0f, 330.0f + y_pos_param_gt, 247.0f, 0.0f},
      {265.0f, 330.0f + y_pos_param_gt, 296.0f, 0.0f},
      {314.0f, 330.0f + y_pos_param_gt, 455.0f, 0.0f},

      {423.0f, 330.0f + y_pos_param_gt, 247.0f, 0.0f},
      {314.0f, 330.0f + y_pos_param_gt, 455.0f, 0.0f},
      {472.0f, 330.0f + y_pos_param_gt, 406.0f, 0.0f},

      {423.0f, 0.0f + y_pos_param_gt, 247.0f, 0.0f},
      {423.0f, 330.0f + y_pos_param_gt, 247.0f, 0.0f},
      {472.0f, 330.0f + y_pos_param_gt, 406.0f, 0.0f},

      {423.0f, 0.0f + y_pos_param_gt, 247.0f, 0.0f},
      {472.0f, 330.0f + y_pos_param_gt, 406.0f, 0.0f},
      {472.0f, 0.0f + y_pos_param_gt, 406.0f, 0.0f},

      {472.0f, 0.0f + y_pos_param_gt, 406.0f, 0.0f},
      {472.0f, 330.0f + y_pos_param_gt, 406.0f, 0.0f},
      {314.0f, 330.0f + y_pos_param_gt, 456.0f, 0.0f},

      {472.0f, 0.0f + y_pos_param_gt, 406.0f, 0.0f},
      {314.0f, 330.0f + y_pos_param_gt, 456.0f, 0.0f},
      {314.0f, 0.0f + y_pos_param_gt, 456.0f, 0.0f},

      {314.0f, 0.0f + y_pos_param_gt, 456.0f, 0.0f},
      {314.0f, 330.0f + y_pos_param_gt, 456.0f, 0.0f},
      {265.0f, 330.0f + y_pos_param_gt, 296.0f, 0.0f},

      {314.0f, 0.0f + y_pos_param_gt, 456.0f, 0.0f},
      {265.0f, 330.0f + y_pos_param_gt, 296.0f, 0.0f},
      {265.0f, 0.0f + y_pos_param_gt, 296.0f, 0.0f},

      {265.0f, 0.0f + y_pos_param_gt, 296.0f, 0.0f},
      {265.0f, 330.0f + y_pos_param_gt, 296.0f, 0.0f},
      {423.0f, 330.0f + y_pos_param_gt, 247.0f, 0.0f},

      {265.0f, 0.0f + y_pos_param_gt, 296.0f, 0.0f},
      {423.0f, 330.0f + y_pos_param_gt, 247.0f, 0.0f},
      {423.0f, 0.0f + y_pos_param_gt, 247.0f, 0.0f},

      // Ceiling light -- emmissive
      {343.0f, 548.6f, 227.0f, 0.0f},
      {213.0f, 548.6f, 227.0f, 0.0f},
      {213.0f, 548.6f, 332.0f, 0.0f},

      {343.0f, 548.6f, 227.0f, 0.0f},
      {213.0f, 548.6f, 332.0f, 0.0f},
      {343.0f, 548.6f, 332.0f, 0.0f}}};

// will also be treated as our reference configuration (material space)
const static std::array<Vertex, TRIANGLE_COUNT * 3> g_vertices_init =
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

const static std::array<Vertex, TRIANGLE_COUNT * 3> g_vertices_deformation_map =
    {{// Floor  -- white lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      // Ceiling -- white lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      // Back wall -- white lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      // Right wall -- green lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      // Left wall -- red lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      // Short block -- white lambert
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      // Tall block -- white lambert

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},

      // Ceiling light -- emmissive
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},

      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f}}};

static std::array<uint32_t, TRIANGLE_COUNT> g_mat_indices = {{
    0, 0,                         // Floor         -- white lambert
    0, 0,                         // Ceiling       -- white lambert
    0, 0,                         // Back wall     -- white lambert
    1, 1,                         // Right wall    -- green lambert
    2, 2,                         // Left wall     -- red lambert
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // Short block   -- white lambert
    4, 4, 0, 0, 0, 0, 0, 0, 0, 0, // Tall block    -- white lambert
    //^        ----- top side
    3, 3 // Ceiling light -- emmissive
}};

const std::array<float3, MAT_COUNT> g_emission_colors =
    {{
        {0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f},
        {15.0f, 15.0f, 5.0f}, // {1.0f, 1.0f, 0.33333f}, //
        {0.0f, 0.0f, 0.0f},
    }};

const std::array<float3, MAT_COUNT> g_diffuse_colors_gt =
    {{{0.80f, 0.80f, 0.80f},
      {0.05f, 0.80f, 0.05f},
      {0.80f, 0.05f, 0.05f},
      {0.50f, 0.00f, 0.00f},
      {0.10f, 0.30f, 0.95f}}};

// {0.50f, 0.50f, 0.50f},
std::array<float3, MAT_COUNT> g_diffuse_colors_init =
    {{{0.80f, 0.80f, 0.80f},
      {0.05f, 0.80f, 0.05f},
      {0.80f, 0.05f, 0.05f},
      {0.50f, 0.00f, 0.00f},
      {0.10f, 0.30f, 0.95f}}};

const std::array<bool, MAT_COUNT> g_material_parameter_mask =
    {{false,
      false,
      false,
      false,
      false}};

//------------------------------------------------------------------------------
//
// Helper functions
// TODO: some of these should move to sutil or optix util header
//
//------------------------------------------------------------------------------

std::array<Vertex, TRIANGLE_COUNT * 3> applyDeformation(
    const std::array<Vertex, TRIANGLE_COUNT * 3> &vertices,
    const std::array<Vertex, TRIANGLE_COUNT * 3> &deformation_map,
    float scalar)
{
    if (vertices.size() != deformation_map.size())
    {
        std::cerr << "Error: vertices and deformation_map have different sizes!\n";
        std::cerr << "  vertices.size() = " << vertices.size() << "\n";
        std::cerr << "  deformation_map.size() = " << deformation_map.size() << "\n";
        throw std::runtime_error("Size mismatch between vertices and deformation_map");
    }

    std::array<Vertex, TRIANGLE_COUNT * 3> result;
    for (size_t i = 0; i < vertices.size(); ++i)
    {
        result[i].x = vertices[i].x + scalar * deformation_map[i].x;
        result[i].y = vertices[i].y + scalar * deformation_map[i].y;
        result[i].z = vertices[i].z + scalar * deformation_map[i].z;
        result[i].pad = vertices[i].pad;
    }
    return result;
}

struct EdgeKey
{
    int v0, v1;
    bool operator<(const EdgeKey &other) const
    {
        if (v0 != other.v0)
            return v0 < other.v0;
        return v1 < other.v1;
    }
};

std::vector<EdgeInfo> computeEdgeAdjacency(
    const std::array<Vertex, TRIANGLE_COUNT * 3> &vertices,
    const std::array<Vertex, TRIANGLE_COUNT * 3> &deformation_map)
{
    std::vector<EdgeInfo> edges;
    std::vector<std::pair<EdgeKey, int>> edge_map;

    const int num_triangles = TRIANGLE_COUNT;

    for (int tri_idx = 0; tri_idx < num_triangles; ++tri_idx)
    {
        int v0_idx = tri_idx * 3 + 0;
        int v1_idx = tri_idx * 3 + 1;
        int v2_idx = tri_idx * 3 + 2;

        float3 v0 = make_float3(vertices[v0_idx].x, vertices[v0_idx].y, vertices[v0_idx].z);
        float3 v1 = make_float3(vertices[v1_idx].x, vertices[v1_idx].y, vertices[v1_idx].z);
        float3 v2 = make_float3(vertices[v2_idx].x, vertices[v2_idx].y, vertices[v2_idx].z);

        float3 normal = normalize(cross(v1 - v0, v2 - v0));

        // Process three edges of this triangle
        int edge_vertex_pairs[3][2] = {{v0_idx, v1_idx}, {v1_idx, v2_idx}, {v2_idx, v0_idx}};

        for (int e = 0; e < 3; ++e)
        {
            int a = edge_vertex_pairs[e][0];
            int b = edge_vertex_pairs[e][1];

            // Canonicalize edge (always store smaller index first)
            EdgeKey key;
            key.v0 = std::min(a, b);
            key.v1 = std::max(a, b);

            // Search for existing edge
            int found_idx = -1;
            for (size_t i = 0; i < edge_map.size(); ++i)
            {
                if (edge_map[i].first.v0 == key.v0 && edge_map[i].first.v1 == key.v1)
                {
                    found_idx = edge_map[i].second;
                    break;
                }
            }

            if (found_idx == -1)
            {
                // Check if edge has nonzero deformation
                const Vertex &def0 = deformation_map[key.v0];
                const Vertex &def1 = deformation_map[key.v1];
                const float eps = 1e-3f;
                bool has_deformation = (std::abs(def0.x) > eps || std::abs(def0.y) > eps || std::abs(def0.z) > eps ||
                                        std::abs(def1.x) > eps || std::abs(def1.y) > eps || std::abs(def1.z) > eps);

                if (has_deformation)
                {
                    // First time seeing this edge - add it if it has deformation
                    edge_map.push_back(std::make_pair(key, (int)edges.size()));
                    EdgeInfo info;
                    info.v0_idx = key.v0;
                    info.v1_idx = key.v1;
                    info.tri1_idx = tri_idx;
                    info.tri2_idx = -1;
                    info.normal1 = normal;
                    info.normal2 = make_float3(0.0f, 0.0f, 0.0f);
                    edges.push_back(info);
                }
            }
            else
            {
                // Second time seeing this edge - update with adjacent triangle
                edges[found_idx].tri2_idx = tri_idx;
                edges[found_idx].normal2 = normal;
            }
        }
    }

    // int z = 3 * 9;
    // edges = {edges[z], edges[z + 1], edges[z + 2]}; // TEMPORARY: only use one edge for validation

    // Reverse the order of the edges vector
    // std::reverse(edges.begin(), edges.end());

    return edges;
}

void initLaunchParams(PathTracerState &state, int32_t samples_per_launch)
{
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.accum_buffer),
        state.params.width * state.params.height * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.x_N),
        state.params.width * state.params.height * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.x_N_normal),
        state.params.width * state.params.height * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.x_N_f),
        state.params.width * state.params.height * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.x_N_mask),
        state.params.width * state.params.height * sizeof(bool)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.pdf_throughput),
        state.params.width * state.params.height * sizeof(float)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.pdf_radiance),
        state.params.width * state.params.height * sizeof(float)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.gradient_throughput),
        state.params.width * state.params.height * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&state.params.gradient_radiance),
        state.params.width * state.params.height * sizeof(float3)));
    state.params.frame_buffer = nullptr;             // Will be set when output buffer is mapped
    state.params.gradient_buffer = nullptr;          // Will be set when output buffer is mapped
    state.params.frame_buffer_radiance = nullptr;    // Will be set when output buffer is mapped
    state.params.gradient_buffer_radiance = nullptr; // Will be set when output buffer is mapped

    state.params.samples_per_launch = samples_per_launch;
    state.params.launch_seed = 0u;

    state.params.light.emission = make_float3(15.0f, 15.0f, 5.0f);
    // state.params.light.emission = make_float3(1.0f, 1.0f, 0.33333f);
    state.params.light.corner = make_float3(343.0f, 548.5f, 227.0f);
    state.params.light.v1 = make_float3(0.0f, 0.0f, 105.0f);
    state.params.light.v2 = make_float3(-130.0f, 0.0f, 0.0f);
    state.params.light.normal = normalize(cross(state.params.light.v1, state.params.light.v2));

    // Initialize directional light
    state.params.directional_light.direction = normalize(make_float3(0.0f, -1.0f, 0.0f));
    state.params.directional_light.emission = make_float3(1.0f, 1.0f, 1.0f);
    // state.params.handle = state.gas_handle;

    for (size_t i = 0; i < g_material_parameter_mask.size(); ++i)
    {
        if (g_material_parameter_mask[i])
        {
            state.params.parameter = g_diffuse_colors_init[i];
            break;
        }
    }

    // Set epsilon for finite difference gradient computation
    state.params.epsilon = 0.01f; // 0.0000001f; // Will be set when computing perturbed vertices

    CUDA_CHECK(cudaStreamCreate(&state.stream));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&state.d_params), sizeof(Params)));
}

void launchSubframe(
    sutil::CUDAOutputBuffer<uchar4> &output_buffer,
    sutil::CUDAOutputBuffer<uchar4> &gradient_buffer,
    sutil::CUDAOutputBuffer<float4> &color_buffer_radiance,
    sutil::CUDAOutputBuffer<float4> &gradient_buffer_radiance,
    PathTracerState &state)
{
    // Launch
    uchar4 *result_buffer_data = output_buffer.map();
    uchar4 *gradient_buffer_data = gradient_buffer.map();
    float4 *radiance_buffer_data = color_buffer_radiance.map();
    float4 *gradient_radiance_buffer_data = gradient_buffer_radiance.map();
    state.params.frame_buffer = result_buffer_data;
    state.params.gradient_buffer = gradient_buffer_data;
    state.params.frame_buffer_radiance = radiance_buffer_data;
    state.params.gradient_buffer_radiance = gradient_radiance_buffer_data;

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
    gradient_buffer.unmap();
    color_buffer_radiance.unmap();
    gradient_buffer_radiance.unmap();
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
    state.params.num_vertices = static_cast<unsigned int>(vertices.size());
}

// Helper: Upload edge adjacency data to device
static void uploadEdgeData(PathTracerState &state, const std::vector<EdgeInfo> &edges)
{
    if (edges.empty())
    {
        if (state.d_edges != 0)
        {
            CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_edges)));
            state.d_edges = 0;
            state.d_edges_size = 0;
        }
        state.params.edges = nullptr;
        state.params.num_edges = 0;
        return;
    }

    const size_t edges_size_in_bytes = edges.size() * sizeof(EdgeInfo);
    allocateOrReuseDeviceMemory(state.d_edges, state.d_edges_size, edges_size_in_bytes);

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(state.d_edges),
        edges.data(), edges_size_in_bytes,
        cudaMemcpyHostToDevice));

    state.params.edges = reinterpret_cast<EdgeInfo *>(state.d_edges);
    state.params.num_edges = static_cast<unsigned int>(edges.size());
}

// Helper: Upload deformed vertex data to device
static void uploadDeformedVertexData(PathTracerState &state, const std::array<Vertex, TRIANGLE_COUNT * 3> &vertices_deformed)
{
    const size_t vertices_deformed_size_in_bytes = vertices_deformed.size() * sizeof(Vertex);
    allocateOrReuseDeviceMemory(state.d_vertices_deformed, state.d_vertices_deformed_size, vertices_deformed_size_in_bytes);

    CUDA_CHECK(cudaMemcpy(
        reinterpret_cast<void *>(state.d_vertices_deformed),
        vertices_deformed.data(),
        vertices_deformed_size_in_bytes,
        cudaMemcpyHostToDevice));

    state.params.vertices_deformed = reinterpret_cast<float4 *>(state.d_vertices_deformed);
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

    // Compute and upload edge adjacency data (reuses memory if size matches)
    // Only include edges with nonzero deformation
    std::vector<EdgeInfo> edges = computeEdgeAdjacency(vertices, g_vertices_deformation_map);
    uploadEdgeData(state, edges);

    // Compute and upload deformed vertices (reuses memory if size matches)
    std::array<Vertex, TRIANGLE_COUNT * 3> vertices_deformed = applyDeformation(vertices, g_vertices_deformation_map, state.params.epsilon);
    uploadDeformedVertexData(state, vertices_deformed);

    // Build or rebuild the acceleration structure
    buildAccelerationStructure(state, vertices.size());
}

void createSBT(
    PathTracerState &state,
    const std::array<float3, MAT_COUNT> &d_emission_colors,
    const std::array<float3, MAT_COUNT> &d_diffuse_colors,
    const std::array<bool, MAT_COUNT> &d_material_parameter_mask)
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
    ms_sbt[0].data.bg_color = make_float4(0.0f);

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
            hitgroup_records[sbt_idx].data.is_parameter = d_material_parameter_mask[i];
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
    sutil::CUDAOutputBuffer<uchar4> gradient_buffer(output_buffer_type, state.params.width, state.params.height);
    sutil::CUDAOutputBuffer<float4> color_buffer_radiance(output_buffer_type, state.params.width, state.params.height);
    sutil::CUDAOutputBuffer<float4> gradient_buffer_radiance(output_buffer_type, state.params.width, state.params.height);

    state.params.launch_seed = seed;

    handleCameraUpdate(state.params);
    handleResize(output_buffer, state.params);
    handleResize(gradient_buffer, state.params);
    launchSubframe(output_buffer, gradient_buffer, color_buffer_radiance, gradient_buffer_radiance, state);

    // Copy data to avoid dangling pointers
    RenderResult result;
    result.width = output_buffer.width();
    result.height = output_buffer.height();

    const size_t pixel_count = result.width * result.height;

    // Copy uchar4 color data
    result.color_data.resize(pixel_count);
    std::memcpy(result.color_data.data(), output_buffer.getHostPointer(), pixel_count * sizeof(uchar4));

    // Copy uchar4 gradient data
    result.gradient_data.resize(pixel_count);
    std::memcpy(result.gradient_data.data(), gradient_buffer.getHostPointer(), pixel_count * sizeof(uchar4));

    // Copy float4 color radiance data
    result.color_radiance_data.resize(pixel_count);
    std::memcpy(result.color_radiance_data.data(), color_buffer_radiance.getHostPointer(), pixel_count * sizeof(float4));

    // Copy float4 gradient radiance data
    result.gradient_radiance_data.resize(pixel_count);
    std::memcpy(result.gradient_radiance_data.data(), gradient_buffer_radiance.getHostPointer(), pixel_count * sizeof(float4));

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
    if (state.d_vertices_deformed)
    {
        CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_vertices_deformed)));
        // state.d_vertices_deformed = 0;
    }
    if (state.d_edges)
    {
        CUDA_CHECK(cudaFree(reinterpret_cast<void *>(state.d_edges)));
        // state.d_edges = 0;
    }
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

    int ITERATIONS = 200;
    float LEARNING_RATE = 0.1f;
    int32_t SAMPLES_PER_LAUNCH = 64;
    float y_pos_param_init = 0.0f;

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
        else if (arg == "--iterations" || arg == "-n")
        {
            if (i >= argc - 1)
                printUsageAndExit(argv[0]);
            ITERATIONS = atoi(argv[++i]);
        }
        else if (arg == "--learning-rate" || arg == "-l")
        {
            if (i >= argc - 1)
                printUsageAndExit(argv[0]);
            LEARNING_RATE = static_cast<float>(atof(argv[++i]));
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

        createSBT(state, g_emission_colors, g_diffuse_colors_gt, g_material_parameter_mask);

        // Clear the loss file at the start of the program
        std::ofstream loss_file_clear("misc/output/loss.txt", std::ios::trunc);
        if (loss_file_clear.is_open())
        {
            loss_file_clear.close();
        }

        // Generate ground truth
        updateMeshAccel(state, g_vertices_gt);
        initLaunchParams(state, 128);
        auto gt_result = render(state, output_buffer_type, 0);

        std::string outfile("misc/output/I_gt.png");
        sutil::saveImage(outfile.c_str(), gt_result.getColorBuffer(), false);

        // Update with initial geometry (reuses allocated memory)
        updateMeshAccel(state, g_vertices_init);
        // Render initial geometry with high sample count
        // initLaunchParams(state, 512); // 4096
        auto init_result = render(state, output_buffer_type, 0);

        std::string outfile_grad("misc/output/I_init_ad.png");
        sutil::saveImage(outfile_grad.c_str(), init_result.getGradientBufferRedBlue(), false);

        // Generate finite difference gradient image by rendering with epsilon perturbation
        {

            // Render with geometry shifted by epsilon from initial
            float epsilon = 1.0; // Use the same epsilon as in boundary term
            std::array<Vertex, TRIANGLE_COUNT * 3> init_deformed = applyDeformation(g_vertices_init, g_vertices_deformation_map, epsilon);
            updateMeshAccel(state, init_deformed);

            // Use same high sample count to reduce finite difference variance
            // Variance is amplified by 1/epsilon, so need many samples
            auto init_deformed_result = render(state, output_buffer_type, 0);

            // Compute finite difference: (I_prime - I) / epsilon
            std::vector<uchar4> finite_diff_gradient(state.params.width * state.params.height);
            for (unsigned int idx = 0; idx < state.params.width * state.params.height; ++idx)
            {
                float4 color_original = init_result.color_radiance_data[idx];
                float4 color_perturbed = init_deformed_result.color_radiance_data[idx];

                // Average colors first, then compute gradient
                float avg_original = (color_original.x + color_original.y + color_original.z) / 3.0f;
                float avg_perturbed = (color_perturbed.x + color_perturbed.y + color_perturbed.z) / 3.0f;

                // Negate because deformation might be in opposite direction from optimization
                float grad_avg = (avg_perturbed - avg_original) / epsilon;

                // Visualize: Red = positive gradient, Blue = negative gradient
                // Scale for visibility (adjust multiplier as needed)
                float scale = 600.0f;
                float grad_scaled = grad_avg * scale;

                unsigned char red = 0;
                unsigned char blue = 0;

                if (grad_scaled > 0.0f)
                {
                    // Positive gradient -> red channel
                    red = static_cast<unsigned char>(std::min(grad_scaled * 255.0f, 255.0f));
                }
                else if (grad_scaled < 0.0f)
                {
                    // Negative gradient -> blue channel
                    blue = static_cast<unsigned char>(std::min(-grad_scaled * 255.0f, 255.0f));
                }

                finite_diff_gradient[idx].x = red;
                finite_diff_gradient[idx].y = 0; // Green = 0
                finite_diff_gradient[idx].z = blue;
                finite_diff_gradient[idx].w = 255;
            }

            sutil::ImageBuffer finite_diff_buffer;
            finite_diff_buffer.data = finite_diff_gradient.data();
            finite_diff_buffer.width = state.params.width;
            finite_diff_buffer.height = state.params.height;
            finite_diff_buffer.pixel_format = sutil::BufferImageFormat::UNSIGNED_BYTE4;

            std::string outfile_finite_diff("misc/output/I_init_fd.png");
            sutil::saveImage(outfile_finite_diff.c_str(), finite_diff_buffer, false);

            // Save the two renders used for finite difference for debugging
            std::string outfile_init("misc/output/I_init.png");
            sutil::saveImage(outfile_init.c_str(), init_result.getColorBuffer(), false);
            std::string outfile_init_deformed("misc/output/I_init_deformed.png");
            sutil::saveImage(outfile_init_deformed.c_str(), init_deformed_result.getColorBuffer(), false);

            // MeshAccel will be rebuilt at the start of the optimization loop
        }

        for (int i = 0; i < ITERATIONS; i++)
        {
            std::array<Vertex, TRIANGLE_COUNT * 3> deformed = applyDeformation(g_vertices_init, g_vertices_deformation_map, y_pos_param_init);
            updateMeshAccel(state, deformed);

            createSBT(state, g_emission_colors, g_diffuse_colors_init, g_material_parameter_mask);
            initLaunchParams(state, SAMPLES_PER_LAUNCH);
            auto result = render(state, output_buffer_type, i * 2 + 0);
            auto result_grad = render(state, output_buffer_type, i * 2 + 1); // needs independent sampling

            // float gradient_r = 0.0f;
            // float gradient_g = 0.0f;
            // float gradient_b = 0.0f;
            float gradient_theta = 0.0f;
            float loss = 0.0f;

            for (unsigned int idx = 0; idx < state.params.width * state.params.height; ++idx)
            {
                // Use high-precision float4 radiance buffers instead of quantized uint8 buffers
                float4 color_theta = result.color_radiance_data[idx];
                float4 color_init = gt_result.color_radiance_data[idx];
                float4 grad_data = result_grad.gradient_radiance_data[idx];

                float r_theta = color_theta.x;
                float g_theta = color_theta.y;
                float b_theta = color_theta.z;
                float x_theta = (r_theta + g_theta + b_theta) / 3.0f;
                float r_init = color_init.x;
                float g_init = color_init.y;
                float b_init = color_init.z;
                float x_init = (r_init + g_init + b_init) / 3.0f;
                float r_grad = grad_data.x;
                float g_grad = grad_data.y;
                float b_grad = grad_data.z;
                float theta_grad = grad_data.x; // overlapping use of grad_data variable

                // gradient_r += (r_theta - r_init) * r_grad;
                // gradient_g += (g_theta - g_init) * g_grad;
                // gradient_b += (b_theta - b_init) * b_grad;
                gradient_theta += (x_theta - x_init) * theta_grad;
                // loss += (r_theta - r_init) * (r_theta - r_init);
                // loss += (g_theta - g_init) * (g_theta - g_init);
                // loss += (b_theta - b_init) * (b_theta - b_init);
                loss += (x_theta - x_init) * (x_theta - x_init);
            }

            loss /= state.params.width * state.params.height;

            // std::cout << "Iteration " << i << " - Loss: " << loss
            //           << " | Gradient R: " << gradient_r
            //           << " G: " << gradient_g
            //           << " B: " << gradient_b << std::endl;

            std::cout << "Iteration " << i << " - Loss: " << loss
                      << " | Gradient theta: " << gradient_theta << std::endl;

            // Save loss to text file
            std::ofstream loss_file("misc/output/loss.txt", std::ios::app);
            if (loss_file.is_open())
            {
                loss_file << i << " " << loss << std::endl;
                loss_file.close();
            }

            // for (size_t j = 0; j < g_material_parameter_mask.size(); ++j)
            // {
            //     if (g_material_parameter_mask[j])
            //     {
            //         g_diffuse_colors_init[j].x -= LEARNING_RATE * gradient_r / (state.params.width * state.params.height);
            //         g_diffuse_colors_init[j].y -= LEARNING_RATE * gradient_g / (state.params.width * state.params.height);
            //         g_diffuse_colors_init[j].z -= LEARNING_RATE * gradient_b / (state.params.width * state.params.height);
            //         g_diffuse_colors_init[j].x = std::max(0.0f, std::min(1.0f, g_diffuse_colors_init[j].x));
            //         g_diffuse_colors_init[j].y = std::max(0.0f, std::min(1.0f, g_diffuse_colors_init[j].y));
            //         g_diffuse_colors_init[j].z = std::max(0.0f, std::min(1.0f, g_diffuse_colors_init[j].z));
            //         std::cout << "Updated parameters to: "
            //                   << g_diffuse_colors_init[j].x << ", "
            //                   << g_diffuse_colors_init[j].y << ", "
            //                   << g_diffuse_colors_init[j].z << std::endl;

            //         float mse = ((g_diffuse_colors_init[j].x - g_diffuse_colors_gt[j].x) * (g_diffuse_colors_init[j].x - g_diffuse_colors_gt[j].x) +
            //                      (g_diffuse_colors_init[j].y - g_diffuse_colors_gt[j].y) * (g_diffuse_colors_init[j].y - g_diffuse_colors_gt[j].y) +
            //                      (g_diffuse_colors_init[j].z - g_diffuse_colors_gt[j].z) * (g_diffuse_colors_init[j].z - g_diffuse_colors_gt[j].z)) /
            //                     3.0f;
            //         std::cout << "Albedo MSE vs GT: " << mse << std::endl;

            //         break;
            //     }
            // }

            // y_pos_param_init -= LEARNING_RATE * gradient_theta / (state.params.width * state.params.height);

            std::string outfile("misc/output/I_" + std::to_string(i) + ".png");
            sutil::saveImage(outfile.c_str(), result.getColorBuffer(), false);
            std::string outfile_grad("misc/output/I_grad_" + std::to_string(i) + ".png");
            sutil::saveImage(outfile_grad.c_str(), result.getGradientBufferRedBlue(), false);
        }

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
