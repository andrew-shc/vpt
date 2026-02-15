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

// Uniform spherical sampling for isotropic phase function
static __forceinline__ __device__ float3 sample_sphere_uniform(const float u1, const float u2)
{
    const float z = 1.0f - 2.0f * u1; // uniform in [-1, 1]
    const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    const float phi = 2.0f * M_PIf * u2;
    return make_float3(r * cosf(phi), r * sinf(phi), z);
}

// Sample distance from exponential distribution with rate sigma_t
// Returns the sampled distance d ~ Exp(sigma_t)
static __forceinline__ __device__ float sample_exponential(const float sigma_t, const float u)
{
    return -logf(1.0f - u) / sigma_t;
}

// Compute transmittance through homogeneous medium
static __forceinline__ __device__ float3 transmittance(const float3 &sigma_t, const float distance)
{
    return make_float3(
        expf(-sigma_t.x * distance),
        expf(-sigma_t.y * distance),
        expf(-sigma_t.z * distance));
}

// Compute sigma_s from rho and sigma_a: sigma_s = rho / (1 - rho) * sigma_a
static __forceinline__ __device__ float3 compute_sigma_s(const float3 &rho, const float3 &sigma_a)
{
    return make_float3(
        rho.x / (1.0f - rho.x) * sigma_a.x,
        rho.y / (1.0f - rho.y) * sigma_a.y,
        rho.z / (1.0f - rho.z) * sigma_a.z);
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
    const float3 cam_normal = normalize(W); // Camera forward direction (n)
    const uint3 idx = optixGetLaunchIndex();
    const int launch_seed = params.launch_seed;
    const unsigned int image_index = idx.y * w + idx.x;

    unsigned int seed = tea<4>(image_index, launch_seed);

    // Volume parameters from algorithm
    const float3 sigma_a = params.sigma_a; // Absorption coefficient
    const float3 rho = params.rho;         // Single-scattering albedo

    // Step 1: sigma_s = rho / (1 - rho) * sigma_a
    const float3 sigma_s = compute_sigma_s(rho, sigma_a);

    // Step 2: sigma_t = sigma_a + sigma_s
    const float3 sigma_t = sigma_a + sigma_s;

    // Use average sigma_t for distance sampling (monochromatic approximation)
    const float sigma_t_avg = (sigma_t.x + sigma_t.y + sigma_t.z) / 3.0f;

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

        // ray_dir: direction FROM camera INTO scene (standard convention)
        // In the algorithm's notation: ray_dir = -omega_i (since omega_i points towards sensor)
        float3 ray_dir = normalize(d.x * U + d.y * V + W);

        // Step 5: x = x_p (sensor position)
        float3 x = eye;

        // Step 3: L_o = 0
        float3 L_o = make_float3(0.0f);

        // Step 4: beta = |omega_i · n| = |ray_dir · cam_normal| (path throughput with sensor importance)
        float3 beta = make_float3(fabsf(dot(ray_dir, cam_normal)));

        int depth = 0;

        // Precompute light area once
        const float light_area = length(cross(params.light.v1, params.light.v2));

        // Step 7: while True
        while (true)
        {
            // Step 7.3: Trace ray to find intersection
            RadiancePRD prd;
            prd.attenuation = beta;
            prd.seed = seed;
            prd.depth = depth;

            traceRadiance(
                params.handle,
                x,
                ray_dir, // Standard ray direction (into scene)
                0.001f,
                1e16f,
                prd);

            seed = prd.seed;
            const float t = prd.done ? -1.0f : length(prd.origin - x); // t is undefined if ray miss
            const bool ray_hit = !prd.done;
            const float3 hit_normal = prd.direction; // Surface normal at hit point
            const float3 hit_pos = prd.origin;       // Hit position

            // Direct lighting: if we hit an emissive surface, add its contribution with transmittance
            if (ray_hit && (prd.emitted.x > 0.0f || prd.emitted.y > 0.0f || prd.emitted.z > 0.0f))
            {
                const float3 transmit = transmittance(sigma_t, t);
                L_o += beta * prd.emitted * transmit;
            }

            // Russian roulette with fixed survival probability
            const float rr_q = params.rr_q;
            if (rnd(seed) > rr_q)
            {
                break;
            }
            // Compensate for Russian roulette
            beta /= rr_q;

            // Step 7.8: u ~ U[0,1)
            const float u = rnd(seed);

            float3 x_prime;

            // Step 7.9: if u < 0.5: do surface scattering
            if (u < 0.5f)
            {
                // Step 7.9.1: if t is undefined (ray miss)
                if (!ray_hit)
                {
                    // Step 7.9.2: break
                    break;
                }

                // Step 7.9.2: x' = x + ray_dir * t (move along ray to hit point)
                x_prime = x + ray_dir * t;

                // Step 7.9.3: sample new direction ~ cosWeightedBRDF
                const float z1 = rnd(seed);
                const float z2 = rnd(seed);
                float3 w_local;
                cosine_sample_hemisphere(z1, z2, w_local);

                // Transform to world space using surface normal
                Onb onb(hit_normal);
                onb.inverse_transform(w_local);
                ray_dir = w_local; // New outgoing direction (into scene from surface)

                // Step 7.9.4: beta *= diffuse / pi (Lambertian diffuse BSDF)
                beta *= prd.diffuse / M_PIf;

                // Step 7.9.5: beta *= exp(-sigma_t * t) (transmittance through medium)
                beta *= transmittance(sigma_t, t);
            }
            // Step 7.10: else: do volumetric scattering
            else
            {
                float d;

                // Step 7.10.1: if t is undefined (ray miss)
                if (!ray_hit)
                {
                    // Step 7.10.1.1: d ~ Exp(sigma_t)
                    d = sample_exponential(sigma_t_avg, rnd(seed));

                    // Step 7.10.1.2: beta *= 1/sigma_t (PDF still has an extra factor)
                    beta /= sigma_t_avg;
                }
                // Step 7.10.2: else (ray hit)
                else
                {
                    // Step 7.10.2.1: d ~ U[0, t)
                    d = rnd(seed) * t;

                    // Step 7.10.2.2: beta *= t * exp(-sigma_t * d)
                    beta *= t * transmittance(sigma_t, d);
                }

                // Step 7.10.3: x' = x + ray_dir * d
                x_prime = x + ray_dir * d;

                // Step 7.10.4: omega_i ~ sphericalPhase (uniform sphere sampling)
                ray_dir = sample_sphere_uniform(rnd(seed), rnd(seed));

                // Step 7.10.5: beta *= sigma_s (where the actual color scattering occurs)
                beta *= sigma_s;

                // Step 7.10.6: beta *= 1 (uniform sampling over spherical domain cancels phase function)
                // (implicit, no operation needed)
            }

            // Step 7.11: NEE - sample light and check visibility from x'
            const float light_u1 = rnd(seed);
            const float light_u2 = rnd(seed);
            const float3 y = params.light.corner + params.light.v1 * light_u1 + params.light.v2 * light_u2;
            const float3 n_y = params.light.normal;

            if (mutuallyVisible(params.handle, x_prime, y))
            {
                // G* = |n_y · (x' - y)| / |x' - y|^2 * exp(-sigma_t * ||y - x'||)
                const float3 dir_to_light = x_prime - y;
                const float dist_sq = dot(dir_to_light, dir_to_light);
                const float dist = sqrtf(dist_sq);
                const float3 dir_normalized = dir_to_light / dist;

                const float cos_light = fabsf(dot(n_y, dir_normalized));
                const float3 transmit = transmittance(sigma_t, dist);

                // G* = geometric term with transmittance
                const float3 G_star = make_float3(cos_light / dist_sq) * transmit;

                // L_o += beta * G* * L_e * (1/A)
                L_o += beta * G_star * params.light.emission / light_area;
            }

            // Step 7.12: x = x'
            x = x_prime;

            ++depth;
        }

        // Step 8: return L_o
        result += L_o;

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

    // Store hit information for the volumetric path tracer
    prd.origin = P;                        // Hit position
    prd.direction = N;                     // Surface normal (used for cosine-weighted sampling)
    prd.emitted = rt_data->emission_color; // Always return emission for direct hit check
    prd.diffuse = rt_data->diffuse_color;  // Material diffuse color for BSDF
    prd.radiance = make_float3(0.0f);
    prd.done = false;

    optixStorePayload<RadiancePRD, ShaderType::CLOSEST_HIT>(prd);
}
