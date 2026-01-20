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
// Edge sampling utilities
//
//------------------------------------------------------------------------------

// Sample a point along an edge
__device__ float3 sampleEdgePoint(float4 *&vertices, const EdgeInfo &edge, float t, float3 &v0, float3 &v1)
{
    // t is in [0, 1], interpolates between v0 and v1
    v0 = make_float3(vertices[edge.v0_idx]);
    v1 = make_float3(vertices[edge.v1_idx]);
    return v0 + t * (v1 - v0);
}

// Sample a uniform random direction in full sphere
__device__ float3 sampleSphereDirection(unsigned int &seed)
{
    float u1 = rnd(seed);
    float u2 = rnd(seed);

    float z = 1.0f - 2.0f * u1; // Uniform in [-1, 1]
    float r = sqrtf(1.0f - z * z);
    float phi = 2.0f * M_PIf * u2;

    return make_float3(r * cosf(phi), r * sinf(phi), z);
}

// Check if a direction satisfies the wedge constraint for an edge
// For interior edges: (ωB · n) * (ωB · n') < 0
// This ensures the direction is between the two face normals
__device__ bool isValidEdgeDirection(const float3 &direction, const EdgeInfo &edge)
{
    bool is_boundary = (edge.tri2_idx == -1);

    if (is_boundary)
    {
        // Boundary edges only have one normal - direction must be in hemisphere
        return dot(direction, edge.normal1) > 0.0f;
    }
    else
    {
        // Interior edge - must satisfy wedge constraint
        float dot_n1 = dot(direction, edge.normal1);
        float dot_n2 = dot(direction, edge.normal2);

        // The constraint: (ωB · n) * (ωB · n') < 0
        // This means the direction must be on opposite sides of the two face normals
        return (dot_n1 * dot_n2) < 0.0f;
    }
}

// Trace a ray and get intersection information (position and normal)
// Returns true if hit, false otherwise
// Output parameters are only written if hit occurs
__device__ bool traceSimpleIntersection(
    OptixTraversableHandle handle,
    const float3 &ray_origin,
    const float3 &ray_direction,
    float tmin,
    float tmax,
    float3 &out_position,
    float3 &out_normal,
    float &out_t)
{
    // Use optixTraverse to check for intersection
    optixTraverse(
        handle,
        ray_origin,
        ray_direction,
        tmin,
        tmax,
        0.0f, // rayTime
        OptixVisibilityMask(1),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0,              // SBT offset
        RAY_TYPE_COUNT, // SBT stride
        0               // missSBTIndex
    );

    if (optixHitObjectIsHit())
    {
        // Get hit information using OptiX built-in functions
        float ray_t = optixHitObjectGetRayTmax();
        out_t = ray_t;
        out_position = ray_origin + ray_direction * ray_t;

        // Get primitive index to compute normal from vertices
        unsigned int prim_idx = optixHitObjectGetPrimitiveIndex();
        const int vert_idx_offset = prim_idx * 3;

        // Access vertices to compute normal
        const float3 v0 = make_float3(params.vertices[vert_idx_offset + 0]);
        const float3 v1 = make_float3(params.vertices[vert_idx_offset + 1]);
        const float3 v2 = make_float3(params.vertices[vert_idx_offset + 2]);

        // Compute face normal
        float3 normal = normalize(cross(v1 - v0, v2 - v0));

        // Face-forward the normal (ensure it points towards ray origin)
        out_normal = faceforward(normal, -ray_direction, normal);

        return true;
    }

    return false;
}

// Validate that direction from edge point has valid intersections in both directions
// This checks the second constraint: sampleInteraction(xB, -ωB) and sampleInteraction(xB, ωB)
// should both return valid intersection points
// Returns intersection information via output parameters
__device__ bool hasValidBidirectionalIntersections(
    OptixTraversableHandle handle,
    const float3 &x_b,
    const float3 &direction,
    const EdgeInfo &edge,
    float3 &x_s0,
    float3 &n_s0,
    float3 &x_d0,
    float3 &n_d0,
    const float3 &x_b_prime,
    float3 &x_d0_prime)
{
    float3 ray_origin = x_b + edge.normal1 * 0.001f;

    // Check forward direction: sampleInteraction(xB, ωB)
    float forward_t;
    bool forward_hit = traceSimpleIntersection(handle, ray_origin, direction, 0.001f, 1e16f,
                                               x_s0, n_s0, forward_t);

    // Check backward direction: sampleInteraction(xB, -ωB)
    float backward_t;
    bool backward_hit = traceSimpleIntersection(handle, ray_origin, -direction, 0.001f, 1e16f,
                                                x_d0, n_d0, backward_t);

    // for finite difference of dp/theta
    float3 ray_origin_prime = x_b_prime + edge.normal1 * 0.001f;
    float prime_t;
    float3 n_d0_prime; // discard
    bool prime_hit = traceSimpleIntersection(handle, ray_origin_prime, -direction, 0.001f, 1e16f,
                                             x_d0_prime, n_d0_prime, prime_t);

    return forward_hit && backward_hit && prime_hit;
}

// Sample a valid edge direction with full validation including mesh intersection checks
// This version checks both the wedge constraint AND bidirectional intersection validity
// Returns true if successful, false if rejection sampling failed after max_attempts
__device__ bool sampleValidEdgeDirection(
    OptixTraversableHandle handle,
    const EdgeInfo &edge,
    const float3 &x_b,
    unsigned int &seed,
    float3 &w_b,
    float3 &x_s0,
    float3 &n_s0,
    float3 &x_d0,
    float3 &n_d0,
    const float3 &x_b_prime,
    float3 &x_d0_prime,
    bool compute_w_b = false,
    int max_attempts = 100)
{
    // If compute_w_b is true, use the provided x_d0 to compute w_b deterministically
    if (compute_w_b)
    {
        float3 w_b_dir = x_b - x_d0;
        float w_b_len = length(w_b_dir);

        if (w_b_len < 1e-10f)
        {
            return false; // Degenerate case: x_b and x_d0 coincide
        }

        w_b = w_b_dir / w_b_len;

        // Use the same validation logic as sampling path
        return hasValidBidirectionalIntersections(handle, x_b, w_b, edge,
                                                  x_s0, n_s0, x_d0, n_d0, x_b_prime, x_d0_prime);
    }

    // Original sampling behavior
    bool is_boundary = (edge.tri2_idx == -1);

    if (is_boundary)
    {
        // Boundary edges - sample hemisphere and validate intersections
        for (int attempt = 0; attempt < max_attempts; ++attempt)
        {
            float3 w_b_candidate;
            basic_sample_hemisphere(rnd(seed), rnd(seed), w_b_candidate);
            Onb onb(edge.normal1);
            onb.inverse_transform(w_b_candidate);
            w_b_candidate = normalize(w_b_candidate);

            // Check if both forward and backward rays have valid intersections
            if (hasValidBidirectionalIntersections(handle, x_b, w_b_candidate, edge,
                                                   x_s0, n_s0, x_d0, n_d0, x_b_prime, x_d0_prime))
            {
                w_b = w_b_candidate;
                return true;
            }
        }
    }
    else
    {
        // Interior edge - validate both wedge constraint and intersections
        for (int attempt = 0; attempt < max_attempts; ++attempt)
        {
            float3 w_b_candidate = sampleSphereDirection(seed);
            w_b_candidate = normalize(w_b_candidate);

            // Check wedge constraint first (cheaper)
            if (isValidEdgeDirection(w_b_candidate, edge) &&
                hasValidBidirectionalIntersections(handle, x_b, w_b_candidate, edge,
                                                   x_s0, n_s0, x_d0, n_d0, x_b_prime, x_d0_prime))
            {
                w_b = w_b_candidate;
                return true;
            }
        }
    }

    // Fallback: return false if rejection sampling fails
    return false;
}

// if compute_w_b, expect x_d0 to be provided
__forceinline__ __device__ bool boundarySamplingAndJacobian(float3 &x_s0, float3 &n_s0, float3 &x_d0, float3 &n_d0, float3 &x_b, float3 &w_b, float &J, float3 &curve_normal, unsigned int seed, float3 &x_d0_prime, bool compute_w_b = false)
{
    int edge_idx = (int)(rnd(seed) * params.num_edges);
    EdgeInfo edge = params.edges[edge_idx];

    float3 v0, v1;
    float t = rnd(seed); // Random point parameter in [0, 1]
    // float t = 0.5; // temporary for validation
    // float3
    x_b = sampleEdgePoint(params.vertices, edge, t, v0, v1);
    float3 x_b_prime = sampleEdgePoint(params.vertices_deformed, edge, t, v0, v1);

    // float3 x_s0;
    // float3 n_s0;
    // float3 x_d0;
    // float3 n_d0;
    // float3
    bool success = sampleValidEdgeDirection(params.handle, edge, x_b, seed, w_b, x_s0, n_s0, x_d0, n_d0, x_b_prime, x_d0_prime, compute_w_b);

    if (!success)
    {
        return false;
    }

    // https://projects.shuangz.com/dtrt-sa19/diff_rendering.pdf
    // eq. (24)
    float3 curve_cross = cross(v0 - x_d0, v1 - x_d0);
    float curve_cross_len = length(curve_cross);

    // Check for degenerate case (zero cross product)
    // when the the two vertices of an edge overlaps or are collinear, there are no curve
    // normal to be computed
    if (curve_cross_len < 1e-10f)
    {
        J = 0.0f;
        return false;
    }

    curve_normal = curve_cross / curve_cross_len; // Safe normalization
    float3 curve_tangent = cross(n_d0, curve_normal);

    // surface to surface Jacobian

    float r_s = length(x_b - x_s0);
    float r_d = length(x_d0 - x_s0);
    float sin_phi_b = length(cross(normalize(v0 - v1), w_b));
    float cos_phi_s = dot(n_s0, w_b);
    float sin_phi_d = length(cross(w_b, curve_tangent));

    // Check for degenerate denominators
    if (sin_phi_d < 1e-10f || abs(cos_phi_s) < 1e-10f)
    {
        J = 0.0f;
        return false;
    }

    J = r_s * r_d * sin_phi_b / (sin_phi_d * abs(cos_phi_s));

    return true;
}

__device__ float3
evaluateBoundaryTerm(unsigned int boundary_image_index, unsigned int N, unsigned int K, unsigned int seed)
{
    float3 result = make_float3(0.0f);
    if (params.edges && params.num_edges > 0)
    {
        // 1.
        // - Select a random edge
        // - Sample boundary point on it (x_b)
        // - Sample boundary direction (ω_b) satisfying wedge constraint and bidirectional intersection validity
        // - Compute Jacobian

        float3 x_s0, n_s0, x_d0, n_d0, x_b, w_b, x_d0_prime, curve_normal;
        float J;
        bool success = boundarySamplingAndJacobian(x_s0, n_s0, x_d0, n_d0, x_b, w_b, J, curve_normal, seed, x_d0_prime);
        // success = false;

        // Check if rejection sampling failed
        if (success)
        {
            result *= J;
            // result *= J * 0.000000001f;

            // 2. Compute scalar normal velocity

            // temporary: compute via finite difference with the same edge point sampling
            float3 dp_d0 = (x_d0 - x_d0_prime) / params.epsilon;
            result *= dot(dp_d0, curve_normal);
            // result *= dot(dp_d0, curve_normal);

            // 3. Compute difference in visbility (G term)
            float G = dot(n_s0, normalize(x_d0 - x_s0)) * dot(n_d0, normalize(x_s0 - x_d0)) / (length(x_d0 - x_s0) * length(x_d0 - x_s0));
            result *= G;
            // result *= G * 1000.f;

            // 4. Sampling detector subpath (K to N w/ W_e)
            // need to handle pinhole sensor
            RadiancePRD prd1;
            {
                float3 f_d = make_float3(0.0f);

                // find x_d0 implicitly again for the sake of ease of reusing existing code
                float3 ray_direction = -w_b;
                float3 ray_origin = x_b;
                // we need the last position to be camera.......
                // is it better to just sample from camera to K then K to light instead of
                // K to camera and K to light like <---- spreaded out ---->

                // boundary_image_index = 0;

                prd1.attenuation = make_float3(1.f); // vignetting handled within sensor_importance
                prd1.seed = seed;
                prd1.depth = 0;
                prd1.image_index = boundary_image_index;
                prd1.num_params_hit = 0;
                prd1.sensor_importance = make_float3(1.f);
                prd1.sample_X_n = false;

                // Initialize PDFs and gradients for boundary evaluation
                params.pdf_throughput[boundary_image_index] = 1.0f;
                params.pdf_radiance[boundary_image_index] = 1.0f;
                params.gradient_throughput[boundary_image_index] = make_float3(1.f);
                params.gradient_radiance[boundary_image_index] = make_float3(1.f);

                for (unsigned int i = 2; i <= N + 1 - K; i++)
                {
                    traceRadiance(
                        params.handle,
                        ray_origin,
                        ray_direction,
                        0.01f, // tmin       // TODO: smarter offset
                        1e16f, // tmax
                        prd1);

                    // sensor pdf is 1 due to it being a single vertex (pinhole)
                    f_d += prd1.sensor_importance * prd1.attenuation / (params.pdf_throughput[boundary_image_index]);

                    if (prd1.done)
                        break;

                    ray_origin = prd1.origin;
                    ray_direction = prd1.direction;
                    ++prd1.depth;
                }

                result *= f_d;
                // result *= f_d * 0.01f;
            }

            // 5. Sampling source subpath (0 to K-1 w/ L_e)
            {
                // unlike Eq (5.5.-5.7) from https://holmes969.github.io/document/thesis.pdf
                // this will employ variance reduction with light sampling at each traversal
                // with improved pdf sampling removing the need for G and cos term
                float3 f_s = make_float3(0.0f);

                // find x_s0 implicitly again for the sake of ease of reusing existing code
                float3 ray_direction = w_b;
                float3 ray_origin = x_b;

                RadiancePRD prd;
                prd.attenuation = make_float3(1.f);
                prd.seed = prd1.seed;
                prd.depth = 0;
                prd.image_index = boundary_image_index;
                prd.num_params_hit = 0;
                prd.sensor_importance = make_float3(1.f);
                prd.sample_X_n = false;

                // Re-initialize PDFs and gradients for source subpath
                params.pdf_throughput[boundary_image_index] = 1.0f;
                params.pdf_radiance[boundary_image_index] = 1.0f;
                params.gradient_throughput[boundary_image_index] = make_float3(1.f);
                params.gradient_radiance[boundary_image_index] = make_float3(1.f);

                for (unsigned int i = 0; i <= K - 1; i++)
                {
                    traceRadiance(
                        params.handle,
                        ray_origin,
                        ray_direction,
                        0.01f, // tmin       // TODO: smarter offset
                        1e16f, // tmax
                        prd);

                    f_s += prd.emitted; // emission???? (likely not, since we're planning to ignore
                    // marginal cases)
                    f_s += prd.radiance * prd.attenuation / (params.pdf_radiance[boundary_image_index] * params.pdf_throughput[boundary_image_index]);

                    if (prd.done)
                        break;

                    ray_origin = prd.origin;
                    ray_direction = prd.direction;

                    ++prd.depth;
                }

                result *= f_s;
                // result *= f_s * 0.1f;
            }
        }
        else
        {
            result *= 0;
        }

        // Encode edge_idx in the x channel (should be 0-39 for 40 edges)
        // result = make_float3((float)edge_idx) * 0.0001f;

        // case (4/6)
        {
            float3 case46_result = make_float3(1.0f);

            // case46_result *= J;

            float3 x_s0, n_s0, x_d0, n_d0, x_b, w_b, x_d0_prime, curve_normal;
            float J;
            x_d0 = params.x_N[boundary_image_index];
            bool success = boundarySamplingAndJacobian(x_s0, n_s0, x_d0, n_d0, x_b, w_b, J, curve_normal, seed, x_d0_prime, true);
            // success = false; // temporary disable

            if (success)
            {
                // case46_result *= J;
                // case46_result *= J * 0.00000000001f;

                // temporary: compute via finite difference with the same edge point sampling
                float3 dp_d0 = (x_d0 - x_d0_prime) / params.epsilon;
                // case46_result *= dot(dp_d0, curve_normal);
                // case46_result *= dot(dp_d0, curve_normal) * 0.000001f;

                // 3. Compute difference in visbility (G term)
                float G = dot(n_s0, normalize(x_d0 - x_s0)) * dot(n_d0, normalize(x_s0 - x_d0)) / (length(x_d0 - x_s0) * length(x_d0 - x_s0));
                // case46_result *= G;
                // case46_result *= G * 10.f;

                // 4. Sampling detector subpath (only for i=1)
                // need to handle pinhole sensor
                {
                    float3 f_d = make_float3(0.0f);

                    // find x_d0 implicitly again for the sake of ease of reusing existing code
                    float3 ray_direction = -w_b;
                    float3 ray_origin = x_b;
                    // we need the last position to be camera.......
                    // is it better to just sample from camera to K then K to light instead of
                    // K to camera and K to light like <---- spreaded out ---->

                    RadiancePRD prd;
                    prd.attenuation = make_float3(1.f); // vignetting handled within sensor_importance
                    prd.seed = seed;
                    prd.depth = 0;
                    prd.image_index = boundary_image_index;
                    prd.num_params_hit = 0;
                    prd.sensor_importance = make_float3(1.f);
                    prd.sample_X_n = false;

                    // Initialize PDFs and gradients for boundary evaluation
                    params.pdf_throughput[boundary_image_index] = 1.0f;
                    params.pdf_radiance[boundary_image_index] = 1.0f;
                    params.gradient_throughput[boundary_image_index] = make_float3(1.f);
                    params.gradient_radiance[boundary_image_index] = make_float3(1.f);

                    for (unsigned int i = 1; i <= 1; i++)
                    {
                        traceRadiance(
                            params.handle,
                            ray_origin,
                            ray_direction,
                            0.01f, // tmin       // TODO: smarter offset
                            1e16f, // tmax
                            prd);

                        // sensor pdf is 1 due to it being a single vertex (pinhole)
                        f_d += prd.sensor_importance * prd.attenuation / (params.pdf_throughput[boundary_image_index]);
                    }

                    // case46_result *= f_d;
                    // case46_result *= f_d * 0.005f;
                    // case46_result *= f_d * 0.00000001f;
                    // case46_result *= f_d * 0.000000001f;
                }

                // 5. Sampling source subpath (0 to K-1 w/ L_e)
                {
                    // unlike Eq (5.5.-5.7) from https://holmes969.github.io/document/thesis.pdf
                    // this will employ variance reduction with light sampling at each traversal
                    // with improved pdf sampling removing the need for G and cos term
                    float3 f_s = make_float3(0.0f);

                    // find x_s0 implicitly again for the sake of ease of reusing existing code
                    float3 ray_direction = w_b;
                    float3 ray_origin = x_b;

                    RadiancePRD prd;
                    prd.attenuation = make_float3(1.f);
                    prd.seed = seed;
                    prd.depth = 0;
                    prd.image_index = boundary_image_index;
                    prd.num_params_hit = 0;
                    prd.sensor_importance = make_float3(1.f);
                    prd.sample_X_n = false;

                    // Re-initialize PDFs and gradients for source subpath
                    params.pdf_throughput[boundary_image_index] = 1.0f;
                    params.pdf_radiance[boundary_image_index] = 1.0f;
                    params.gradient_throughput[boundary_image_index] = make_float3(1.f);
                    params.gradient_radiance[boundary_image_index] = make_float3(1.f);

                    for (unsigned int i = 0; i <= K - 1; i++)
                    {
                        traceRadiance(
                            params.handle,
                            ray_origin,
                            ray_direction,
                            0.01f, // tmin       // TODO: smarter offset
                            1e16f, // tmax
                            prd);

                        f_s += prd.emitted;
                        f_s += prd.radiance * prd.attenuation / (params.pdf_radiance[boundary_image_index] * params.pdf_throughput[boundary_image_index]);

                        if (prd.done)
                            break;

                        ray_origin = prd.origin;
                        ray_direction = prd.direction;

                        ++prd.depth;
                    }

                    // case46_result *= f_s;
                    case46_result *= f_s * 0.01f;
                }
            }
            else
            {
                case46_result *= 0.0f;
            }

            result += case46_result;
            // result += case46_result;
        }

        // case (3/5)  (using the special last G)
    }

    return result;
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
    float3 result_grads = make_float3(0.0f);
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
        prd.image_index = image_index;
        prd.num_params_hit = 0;
        prd.sensor_importance = make_float3(1.f);
        prd.sample_X_n = false;

        // Initialize PDFs and gradients in launch param buffers
        params.pdf_throughput[image_index] = 1.0f;
        params.pdf_radiance[image_index] = 1.0f;
        params.gradient_throughput[image_index] = make_float3(1.f) * cos_vignette;
        params.gradient_radiance[image_index] = make_float3(1.f);

        // initialization of x_Ns by clearing
        params.x_N[image_index] = make_float3(0.0f);
        params.x_N_f[image_index] = make_float3(0.0f);
        params.x_N_normal[image_index] = make_float3(0.0f);
        params.x_N_mask[image_index] = false;

        for (unsigned int N = 0;; N++)
        {
            // Enable x_N and x_N_normal sampling on the first bounce
            prd.sample_X_n = (N == 0);

            traceRadiance(
                params.handle,
                ray_origin,
                ray_direction,
                0.01f, // tmin       // TODO: smarter offset
                1e16f, // tmax
                prd);

            result += prd.emitted;
            result += prd.radiance * prd.attenuation / (params.pdf_radiance[image_index] * params.pdf_throughput[image_index]);

            // ensure the boundary term is not evaluated for missed rays (ensures x_N is valid)
            if (N == 0 && prd.done)
                break;

            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            if (prd.num_params_hit > 1)
            {
                r = powf(params.parameter.x, prd.num_params_hit - 1);
                g = powf(params.parameter.y, prd.num_params_hit - 1);
                b = powf(params.parameter.z, prd.num_params_hit - 1);
            }
            else if (prd.num_params_hit == 1)
            {
                r = 1.0f;
                g = 1.0f;
                b = 1.0f;
            }
            // result_grads += (params.gradient_throughput[image_index] * params.gradient_radiance[image_index]) / (params.pdf_radiance[image_index] * params.pdf_throughput[image_index]) * prd.num_params_hit * make_float3(r, g, b);

            // boundary term

            // TODO clear results grads before???

            // due to sampling restrictions, K=2..N (instead of K=1..N+1)
            // no more sampling restrictuions, do K=1..N
            for (unsigned int K = 1; K <= N; K++)
            {
                // if (K != N - 4)
                //     continue; // temporary for validation

                // Only evaluate boundary term if we the boundary path can even reach the sensor
                // ie., x_N was sampled for this pixel
                if (params.x_N_mask[image_index])
                {
                    result_grads += evaluateBoundaryTerm(image_index, N, K, prd.seed);
                }
            }

            // Russian roulette using attenuation magnitude as survival probability
            const float survival_prob = length(prd.attenuation) * 0.9;
            const bool russian_roulette_terminate = rnd(prd.seed) > survival_prob;

            if (prd.done || russian_roulette_terminate)
                break;

            // Compensate for Russian roulette
            params.pdf_throughput[image_index] *= survival_prob;

            ray_origin = prd.origin;
            ray_direction = prd.direction;

            ++prd.depth;
        }
    } while (--i);

    // for (int N = 0; N < 10; N++)
    // {
    //     for (int K = 1; K <= N; K++)
    //     {
    //         // Only evaluate boundary term if x_N was sampled for this pixel
    //         if (params.x_N_mask[image_index])
    //         {
    //             result_grads += evaluateBoundaryTerm(image_index, N, K, seed);
    //         }
    //     }
    // }

    float3 accum_color = result / static_cast<float>(params.samples_per_launch);

    float3 accum_gradients = result_grads / static_cast<float>(params.samples_per_launch);

    // subframe index is used when you're sampling again and again to get better result over time
    // different to what we want

    // if (subframe_index > 0)
    // {
    //     const float a = 1.0f / static_cast<float>(subframe_index + 1);
    //     const float3 accum_color_prev = make_float3(params.accum_buffer[image_index]);
    //     accum_color = lerp(accum_color_prev, accum_color, a);
    // }
    params.accum_buffer[image_index] = make_float4(accum_color, 1.0f);
    params.frame_buffer[image_index] = make_color(accum_color);
    params.gradient_buffer[image_index] = make_color(accum_gradients);

    params.frame_buffer_radiance[image_index] = make_float4(accum_color, 1.0f);
    params.gradient_buffer_radiance[image_index] = make_float4(accum_gradients, 1.0f);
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
    const bool is_parameter = rt_data->is_parameter;
    const float3 N_0 = normalize(cross(v1 - v0, v2 - v0));

    const float3 N = faceforward(N_0, -ray_dir, N_0);
    const float3 P = optixGetWorldRayOrigin() + optixGetRayTmax() * ray_dir;

    RadiancePRD prd = optixLoadPayload<RadiancePRD, ShaderType::CLOSEST_HIT>();

    if (is_parameter)
    {
        prd.num_params_hit += 1;
    }

    if (prd.depth == 0)
        prd.emitted = rt_data->emission_color;
    else
        prd.emitted = make_float3(0.0f);

    unsigned int seed = prd.seed;
    {
        const float z1 = rnd(seed);
        const float z2 = rnd(seed);

        float3 w_in;
        // basic_sample_hemisphere(z1, z2, w_in);
        cosine_sample_hemisphere(z1, z2, w_in);
        Onb onb(N);
        onb.inverse_transform(w_in);
        prd.direction = w_in;
        prd.origin = P;

        // float cos_theta = dot(w_in, N);
        // float3 f = rt_data->diffuse_color / M_PIf * cos_theta;
        float3 f = rt_data->diffuse_color;
        prd.attenuation *= f;
        params.pdf_throughput[prd.image_index] *= 1.0; // cosine-weighted sampling PDF cancels with BRDF*cos

        if (!is_parameter)
            params.gradient_throughput[prd.image_index] *= f;

        // Sample x_N, x_N_normal, and x_N_f if requested
        if (prd.sample_X_n)
        {
            params.x_N[prd.image_index] = P;
            params.x_N_normal[prd.image_index] = N;
            params.x_N_f[prd.image_index] = f;
            params.x_N_mask[prd.image_index] = true;
        }
    }

    const float z1 = rnd(seed);
    const float z2 = rnd(seed);
    prd.seed = seed;

    ParallelogramLight light = params.light;

    // light sampling only when the final depth is reached OR light is accessible

    const float3 light_pos = light.corner + light.v1 * z1 + light.v2 * z2;

    // Calculate properties of light sample (for area based pdf)
    const float Ldist = length(light_pos - P);
    const float3 L = normalize(light_pos - P);
    const float nDl = dot(N, L);
    const float LnDl = -dot(light.normal, L);

    const float A = length(cross(light.v1, light.v2));
    // TODO: use the same function for testing occlusion between two points
    const bool occluded =
        traceOcclusion(
            params.handle,
            P,
            L,
            0.01f,          // tmin
            Ldist - 0.01f); // tmax

    //           MAX DEPTH
    // if (prd.depth >= 20 || !occluded)

    prd.radiance = make_float3(0.0f);
    params.gradient_radiance[prd.image_index] = make_float3(0.0f);
    params.pdf_radiance[prd.image_index] = 1.0f;
    if (!occluded && (nDl > 0.0f && LnDl > 0.0f))
    {

        float G = nDl * LnDl / (M_PIf * Ldist * Ldist);

        float3 LeG = light.emission * G;
        prd.radiance = LeG;
        params.gradient_radiance[prd.image_index] = LeG; // if (!is_parameter) // assume the light is never the parameter (for now)
        params.pdf_radiance[prd.image_index] *= 1.0f / A;
    }

    // ======================= sensor sampling =======================

    // const bool sensor_visible = mutuallyVisible(
    //     params.handle,
    //     P,
    //     params.eye);

    const float3 n_prime = params.x_N_normal[prd.image_index];
    const float Wdist1 = length(params.x_N[prd.image_index] - P);

    // do we want to sensor-NEE on x_N or, instead, the x_cam itself?
    const bool NEE_ON_X_N = true;

    // Crude approximation: if P is very close to x_N, assume they're the same point
    const float epsilon = 1e-4f;
    const bool P_is_x_N = (Wdist1 < epsilon) || !NEE_ON_X_N; //

    prd.sensor_importance = make_float3(0.0f);
    if (P_is_x_N)
    {
        // P and x_N are the same point, so G = 1 (no geometry term needed)
        // Skip visibility check (always visible to itself)
        const float3 n_cam = normalize(params.W);
        // NOTE: use P instead of x_N, since there's a case where we don't NEE on x_N, P != x_N.
        const float3 w = normalize(params.eye - P);
        const float WnDw = -dot(n_cam, w);
        float G_N = WnDw;

        // params.x_N_f[prd.image_index] *
        // the x_N_f term is already included if we treat the current P as x_N
        prd.sensor_importance = G_N * make_float3(1.f);
    }
    else
    {
        // Original path: P is distinct from x_N
        const bool x_N_visible = mutuallyVisible(
            params.handle,
            P,
            params.x_N[prd.image_index]);

        const float3 w1 = normalize(params.x_N[prd.image_index] - P);
        const float nDw1 = dot(N, w1);
        const float n_primeDw1 = -dot(n_prime, w1);

        // x_N to x_cam will always be visible and nDw and WnDw is always valid (last G term is always valid)

        if (x_N_visible && (nDw1 > 0.0f && n_primeDw1 > 0.0f))
        {
            float G = nDw1 * n_primeDw1 / (Wdist1 * Wdist1);

            const float3 n_cam = normalize(params.W);
            // const float Wdist = length(params.eye - params.x_N[prd.image_index]);
            const float3 w = normalize(params.eye - params.x_N[prd.image_index]);
            // const float nDw = dot(params.x_N_normal[prd.image_index], w);
            const float WnDw = -dot(n_cam, w);

            float G_N = WnDw;

            // NOTE: SINCE WE ARE USING THE SAMPLED x_N (even if later make it truely random), BOTH WOULD STILL BE SAMPLED
            // BY PIXEL LOCATION, SO THE LAST G is cosω*=camera normal * ray direction.

            // assume the pixel reconstruction filter P is always 1
            // we will also be mutiplying the final G (which is the only explicit G term anyways)
            // P is not x_N_f, so we have to create the remaining two paths manually with the last f term manually
            prd.sensor_importance = G * params.x_N_f[prd.image_index] * G_N * make_float3(1.f);
        }
    }

    prd.done = false;

    optixStorePayload<RadiancePRD, ShaderType::CLOSEST_HIT>(prd);
}
