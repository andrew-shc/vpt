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

#include "optixVolPathTracer.h"
#include "random.h"

#include <sutil/vec_math.h>
#include <cuda/helpers.h>

// for intellisense
#include <optix_device.h>

extern "C"
{
    __constant__ Params params;
}

//------------------------------------------------------------------------------
//
// Orthonormal basis helper
//
//------------------------------------------------------------------------------

struct Onb
{
    __forceinline__ __device__ Onb(const float3 &normal)
    {
        m_normal = normal;

        if (fabs(m_normal.x) > fabs(m_normal.z))
        {
            m_binormal.x = -m_normal.y;
            m_binormal.y = m_normal.x;
            m_binormal.z = 0;
        }
        else
        {
            m_binormal.x = 0;
            m_binormal.y = -m_normal.z;
            m_binormal.z = m_normal.y;
        }

        m_binormal = normalize(m_binormal);
        m_tangent = cross(m_binormal, m_normal);
    }

    __forceinline__ __device__ void inverse_transform(float3 &p) const
    {
        p = p.x * m_tangent + p.y * m_binormal + p.z * m_normal;
    }

    float3 m_tangent;
    float3 m_binormal;
    float3 m_normal;
};

//------------------------------------------------------------------------------
//
// Utility functions
//
//------------------------------------------------------------------------------

static __forceinline__ __device__ void cosine_sample_hemisphere(const float u1, const float u2, float3 &p)
{
    // Uniformly sample disk.
    const float r = sqrtf(u1);
    const float phi = 2.0f * M_PIf * u2;
    p.x = r * cosf(phi);
    p.y = r * sinf(phi);

    // Project up to hemisphere.
    p.z = sqrtf(fmaxf(0.0f, 1.0f - p.x * p.x - p.y * p.y));
}

static __forceinline__ __device__ void basic_sample_hemisphere(const float u1, const float u2, float3 &p)
{
    const float z = u1; // uniform in [0,1]
    const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    const float phi = 2.0f * M_PIf * u2;
    p.x = r * cosf(phi);
    p.y = r * sinf(phi);
    p.z = z;
}

static __forceinline__ __device__ void traceRadiance(
    OptixTraversableHandle handle,
    float3 ray_origin,
    float3 ray_direction,
    float tmin,
    float tmax,
    RadiancePRD &prd)
{
    unsigned int *payload = packStructToPayload(prd);
    unsigned int idx = 0;

    optixTraverse(
        PAYLOAD_TYPE_RADIANCE,
        handle,
        ray_origin,
        ray_direction,
        tmin,
        tmax,
        0.0f,
        OptixVisibilityMask(1),
        OPTIX_RAY_FLAG_NONE,
        0,
        RAY_TYPE_COUNT,
        0,
        RadiancePRD_EXPAND_ARRAY(payload, idx));

    optixReorder();

    idx = 0; // reset index for unpacking
    optixInvoke(
        PAYLOAD_TYPE_RADIANCE,
        RadiancePRD_EXPAND_ARRAY(payload, idx));

    unpackStructFromPayload(payload, prd);
}

// Returns true if ray is occluded, else false
static __forceinline__ __device__ bool traceOcclusion(
    OptixTraversableHandle handle,
    float3 ray_origin,
    float3 ray_direction,
    float tmin,
    float tmax)
{
    // We are only casting probe rays so no shader invocation is needed
    optixTraverse(
        handle,
        ray_origin,
        ray_direction,
        tmin,
        tmax, 0.0f, // rayTime
        OptixVisibilityMask(1),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0,              // SBT offset
        RAY_TYPE_COUNT, // SBT stride
        0               // missSBTIndex
    );
    return optixHitObjectIsHit();
}

// Test if two points are mutually visible (no occlusion between them)
static __forceinline__ __device__ bool mutuallyVisible(
    OptixTraversableHandle handle,
    const float3 &p1,
    const float3 &p2)
{
    float3 direction = p2 - p1;
    float distance = length(direction);
    direction /= distance; // normalize

    // Test occlusion between the two points
    // Use small epsilon to avoid self-intersection at endpoints
    bool is_occluded = traceOcclusion(
        handle,
        p1,
        direction,
        0.001f,          // tmin
        distance - 0.01f // tmax (stop just before p2)
    );

    return !is_occluded; // mutually visible means NOT occluded
}

//------------------------------------------------------------------------------
//
// Programs
//
//------------------------------------------------------------------------------

extern "C" __global__ void __raygen__rg()
{
    const int w = params.width;
    const int h = params.height;
    const float3 eye = params.eye;
    const float3 U = params.U;
    const float3 V = params.V;
    const float3 W = params.W;
    const float3 W_normalized = normalize(W); // Normalized camera forward direction
    const uint3 idx = optixGetLaunchIndex();
    const int launch_seed = params.launch_seed;
    const unsigned int image_index = idx.y * w + idx.x;

    unsigned int seed = tea<4>(image_index, launch_seed);

    float3 result = make_float3(0.0f);
    int i = params.samples_per_launch;
    do
    {
        // The center of each pixel is at fraction (0.5,0.5)
        const float2 subpixel_jitter = make_float2(rnd(seed), rnd(seed));

        const float2 d = 2.0f * make_float2(
                                    (static_cast<float>(idx.x) + subpixel_jitter.x) / static_cast<float>(w),
                                    (static_cast<float>(idx.y) + subpixel_jitter.y) / static_cast<float>(h)) -
                         1.0f;
        float3 ray_direction = normalize(d.x * U + d.y * V + W);
        float3 ray_origin = eye;

        // Cosine term between ray direction and camera forward direction
        float cos_vignette = dot(ray_direction, W_normalized);

        RadiancePRD prd;
        prd.attenuation = make_float3(1.f) * cos_vignette;
        prd.seed = seed;
        prd.depth = 0;

        for (;;)
        {
            traceRadiance(
                params.handle,
                ray_origin,
                ray_direction,
                0.01f, // tmin
                1e16f, // tmax
                prd);

            result += prd.emitted;
            result += prd.radiance * prd.attenuation;

            // Russian roulette using attenuation magnitude as survival probability
            const float survival_prob = length(prd.attenuation) * 0.9;
            const bool russian_roulette_terminate = rnd(prd.seed) > survival_prob;

            if (prd.done || russian_roulette_terminate)
                break;

            // Compensate for Russian roulette
            prd.attenuation /= survival_prob;

            ray_origin = prd.origin;
            ray_direction = prd.direction;

            ++prd.depth;
        }
    } while (--i);

    float3 accum_color = result / static_cast<float>(params.samples_per_launch);

    params.accum_buffer[image_index] = make_float4(accum_color, 1.0f);
    params.frame_buffer[image_index] = make_color(accum_color);
}

extern "C" __global__ void __miss__radiance()
{
    optixSetPayloadTypes(PAYLOAD_TYPE_RADIANCE);

    MissData *rt_data = reinterpret_cast<MissData *>(optixGetSbtDataPointer());
    RadiancePRD prd = optixLoadPayload<RadiancePRD, ShaderType::MISS>();

    prd.radiance = make_float3(rt_data->bg_color); // keep 0; not sure if PDFs are needed for this
    prd.emitted = make_float3(0.f);
    prd.done = true;

    optixStorePayload<RadiancePRD, ShaderType::MISS>(prd);
}

extern "C" __global__ void __closesthit__radiance()
{
    optixSetPayloadTypes(PAYLOAD_TYPE_RADIANCE);

    HitGroupData *rt_data = (HitGroupData *)optixGetSbtDataPointer();

    const int prim_idx = optixGetPrimitiveIndex();
    const float3 ray_dir = optixGetWorldRayDirection();
    const int vert_idx_offset = prim_idx * 3;

    const float3 v0 = make_float3(params.vertices[vert_idx_offset + 0]);
    const float3 v1 = make_float3(params.vertices[vert_idx_offset + 1]);
    const float3 v2 = make_float3(params.vertices[vert_idx_offset + 2]);
    const float3 N_0 = normalize(cross(v1 - v0, v2 - v0));

    const float3 N = faceforward(N_0, -ray_dir, N_0);
    const float3 P = optixGetWorldRayOrigin() + optixGetRayTmax() * ray_dir;

    RadiancePRD prd = optixLoadPayload<RadiancePRD, ShaderType::CLOSEST_HIT>();

    if (prd.depth == 0)
        prd.emitted = rt_data->emission_color;
    else
        prd.emitted = make_float3(0.0f);

    unsigned int seed = prd.seed;
    {
        const float z1 = rnd(seed);
        const float z2 = rnd(seed);

        float3 w_in;
        cosine_sample_hemisphere(z1, z2, w_in);
        Onb onb(N);
        onb.inverse_transform(w_in);
        prd.direction = w_in;
        prd.origin = P;

        float3 f = rt_data->diffuse_color;
        prd.attenuation *= f;
    }

    const float z1 = rnd(seed);
    const float z2 = rnd(seed);
    prd.seed = seed;

    ParallelogramLight light = params.light;

    const float3 light_pos = light.corner + light.v1 * z1 + light.v2 * z2;

    // Calculate properties of light sample (for area based pdf)
    const float Ldist = length(light_pos - P);
    const float3 L = normalize(light_pos - P);
    const float nDl = dot(N, L);
    const float LnDl = -dot(light.normal, L);

    const float A = length(cross(light.v1, light.v2));

    const bool occluded = traceOcclusion(
        params.handle,
        P,
        L,
        0.01f,          // tmin
        Ldist - 0.01f); // tmax

    prd.radiance = make_float3(0.0f);
    if (!occluded && (nDl > 0.0f && LnDl > 0.0f))
    {
        float G = nDl * LnDl / (M_PIf * Ldist * Ldist);
        float pdf = 1.0f / A;
        prd.radiance = light.emission * G / pdf;
    }

    prd.done = false;

    optixStorePayload<RadiancePRD, ShaderType::CLOSEST_HIT>(prd);
}
