#pragma once

#include <optix.h>

#if defined(__CUDACC__) || defined(__INTELLISENSE__)
#include <optix_device.h>
#include <cuda_runtime.h>
#endif

//==============================================================================
// OptiX Payload Utilities
// Provides high-level abstractions for working with OptiX payloads
//==============================================================================

#if defined(__CUDACC__) || defined(__INTELLISENSE__)

//------------------------------------------------------------------------------
// Dynamic payload accessors - maps runtime index to static optixGetPayload_N()
// Supports indices 0-31 (OptiX maximum is 32 payload slots)
//------------------------------------------------------------------------------

static __forceinline__ __device__ unsigned int optixGetPayload(int &id)
{
    switch (id++)
    {
    case 0:
        return optixGetPayload_0();
    case 1:
        return optixGetPayload_1();
    case 2:
        return optixGetPayload_2();
    case 3:
        return optixGetPayload_3();
    case 4:
        return optixGetPayload_4();
    case 5:
        return optixGetPayload_5();
    case 6:
        return optixGetPayload_6();
    case 7:
        return optixGetPayload_7();
    case 8:
        return optixGetPayload_8();
    case 9:
        return optixGetPayload_9();
    case 10:
        return optixGetPayload_10();
    case 11:
        return optixGetPayload_11();
    case 12:
        return optixGetPayload_12();
    case 13:
        return optixGetPayload_13();
    case 14:
        return optixGetPayload_14();
    case 15:
        return optixGetPayload_15();
    case 16:
        return optixGetPayload_16();
    case 17:
        return optixGetPayload_17();
    case 18:
        return optixGetPayload_18();
    case 19:
        return optixGetPayload_19();
    case 20:
        return optixGetPayload_20();
    case 21:
        return optixGetPayload_21();
    case 22:
        return optixGetPayload_22();
    case 23:
        return optixGetPayload_23();
    case 24:
        return optixGetPayload_24();
    case 25:
        return optixGetPayload_25();
    case 26:
        return optixGetPayload_26();
    case 27:
        return optixGetPayload_27();
    case 28:
        return optixGetPayload_28();
    case 29:
        return optixGetPayload_29();
    case 30:
        return optixGetPayload_30();
    case 31:
        return optixGetPayload_31();
    default:
        return 0;
    }
}

static __forceinline__ __device__ void optixSetPayload(int &id, unsigned int value)
{
    switch (id++)
    {
    case 0:
        optixSetPayload_0(value);
        break;
    case 1:
        optixSetPayload_1(value);
        break;
    case 2:
        optixSetPayload_2(value);
        break;
    case 3:
        optixSetPayload_3(value);
        break;
    case 4:
        optixSetPayload_4(value);
        break;
    case 5:
        optixSetPayload_5(value);
        break;
    case 6:
        optixSetPayload_6(value);
        break;
    case 7:
        optixSetPayload_7(value);
        break;
    case 8:
        optixSetPayload_8(value);
        break;
    case 9:
        optixSetPayload_9(value);
        break;
    case 10:
        optixSetPayload_10(value);
        break;
    case 11:
        optixSetPayload_11(value);
        break;
    case 12:
        optixSetPayload_12(value);
        break;
    case 13:
        optixSetPayload_13(value);
        break;
    case 14:
        optixSetPayload_14(value);
        break;
    case 15:
        optixSetPayload_15(value);
        break;
    case 16:
        optixSetPayload_16(value);
        break;
    case 17:
        optixSetPayload_17(value);
        break;
    case 18:
        optixSetPayload_18(value);
        break;
    case 19:
        optixSetPayload_19(value);
        break;
    case 20:
        optixSetPayload_20(value);
        break;
    case 21:
        optixSetPayload_21(value);
        break;
    case 22:
        optixSetPayload_22(value);
        break;
    case 23:
        optixSetPayload_23(value);
        break;
    case 24:
        optixSetPayload_24(value);
        break;
    case 25:
        optixSetPayload_25(value);
        break;
    case 26:
        optixSetPayload_26(value);
        break;
    case 27:
        optixSetPayload_27(value);
        break;
    case 28:
        optixSetPayload_28(value);
        break;
    case 29:
        optixSetPayload_29(value);
        break;
    case 30:
        optixSetPayload_30(value);
        break;
    case 31:
        optixSetPayload_31(value);
        break;
    }
}

//------------------------------------------------------------------------------
// Typed payload accessors - automatic type conversion
// Supports: float, float3, int, unsigned int, bool
//------------------------------------------------------------------------------

// Primary template declaration
template <typename T>
static __forceinline__ __device__ T optixGetPayloadTyped(int &id);

// Template specializations for supported types
template <>
__forceinline__ __device__ float optixGetPayloadTyped<float>(int &id)
{
    return __uint_as_float(optixGetPayload(id));
}

template <>
__forceinline__ __device__ int optixGetPayloadTyped<int>(int &id)
{
    return static_cast<int>(optixGetPayload(id));
}

template <>
__forceinline__ __device__ unsigned int optixGetPayloadTyped<unsigned int>(int &id)
{
    return optixGetPayload(id);
}

template <>
__forceinline__ __device__ bool optixGetPayloadTyped<bool>(int &id)
{
    return optixGetPayload(id) != 0u;
}

template <>
__forceinline__ __device__ float3 optixGetPayloadTyped<float3>(int &id)
{
    float3 result;
    result.x = __uint_as_float(optixGetPayload(id));
    result.y = __uint_as_float(optixGetPayload(id));
    result.z = __uint_as_float(optixGetPayload(id));
    return result;
}

// Overloaded setters for different types
static __forceinline__ __device__ void optixSetPayloadTyped(int &id, float value)
{
    optixSetPayload(id, __float_as_uint(value));
}

static __forceinline__ __device__ void optixSetPayloadTyped(int &id, int value)
{
    optixSetPayload(id, static_cast<unsigned int>(value));
}

static __forceinline__ __device__ void optixSetPayloadTyped(int &id, unsigned int value)
{
    optixSetPayload(id, value);
}

static __forceinline__ __device__ void optixSetPayloadTyped(int &id, bool value)
{
    optixSetPayload(id, value ? 1u : 0u);
}

static __forceinline__ __device__ void optixSetPayloadTyped(int &id, float3 value)
{
    optixSetPayload(id, __float_as_uint(value.x));
    optixSetPayload(id, __float_as_uint(value.y));
    optixSetPayload(id, __float_as_uint(value.z));
}

//------------------------------------------------------------------------------
// Array-based payload accessors for raygen/caller code
// Used when working with payload arrays before calling optixTraverse/optixInvoke
//------------------------------------------------------------------------------

// Get typed value from payload array
template <typename T>
static __forceinline__ __device__ T getPayloadFromArray(unsigned int *payload, int &id);

template <>
__forceinline__ __device__ float getPayloadFromArray<float>(unsigned int *payload, int &id)
{
    return __uint_as_float(payload[id++]);
}

template <>
__forceinline__ __device__ int getPayloadFromArray<int>(unsigned int *payload, int &id)
{
    return static_cast<int>(payload[id++]);
}

template <>
__forceinline__ __device__ unsigned int getPayloadFromArray<unsigned int>(unsigned int *payload, int &id)
{
    return payload[id++];
}

template <>
__forceinline__ __device__ bool getPayloadFromArray<bool>(unsigned int *payload, int &id)
{
    return payload[id++] != 0u;
}

template <>
__forceinline__ __device__ float3 getPayloadFromArray<float3>(unsigned int *payload, int &id)
{
    float3 result;
    result.x = __uint_as_float(payload[id++]);
    result.y = __uint_as_float(payload[id++]);
    result.z = __uint_as_float(payload[id++]);
    return result;
}

// Set typed value to payload array
static __forceinline__ __device__ void setPayloadToArray(unsigned int *payload, int &id, float value)
{
    payload[id++] = __float_as_uint(value);
}

static __forceinline__ __device__ void setPayloadToArray(unsigned int *payload, int &id, int value)
{
    payload[id++] = static_cast<unsigned int>(value);
}

static __forceinline__ __device__ void setPayloadToArray(unsigned int *payload, int &id, unsigned int value)
{
    payload[id++] = value;
}

static __forceinline__ __device__ void setPayloadToArray(unsigned int *payload, int &id, bool value)
{
    payload[id++] = value ? 1u : 0u;
}

static __forceinline__ __device__ void setPayloadToArray(unsigned int *payload, int &id, float3 value)
{
    payload[id++] = __float_as_uint(value.x);
    payload[id++] = __float_as_uint(value.y);
    payload[id++] = __float_as_uint(value.z);
}

//------------------------------------------------------------------------------
// Array expansion macros - expands p[0]...p[N-1] into function arguments
// Supports all sizes from 1 to 32 (OptiX maximum payload slots)
// Usage: EXPAND_PAYLOAD_ARRAY_N(arr) expands to arr[0], arr[1], ..., arr[N-1]
//------------------------------------------------------------------------------

#define EXPAND_PAYLOAD_ARRAY_1(arr) arr[0]
#define EXPAND_PAYLOAD_ARRAY_2(arr) EXPAND_PAYLOAD_ARRAY_1(arr), arr[1]
#define EXPAND_PAYLOAD_ARRAY_3(arr) EXPAND_PAYLOAD_ARRAY_2(arr), arr[2]
#define EXPAND_PAYLOAD_ARRAY_4(arr) EXPAND_PAYLOAD_ARRAY_3(arr), arr[3]
#define EXPAND_PAYLOAD_ARRAY_5(arr) EXPAND_PAYLOAD_ARRAY_4(arr), arr[4]
#define EXPAND_PAYLOAD_ARRAY_6(arr) EXPAND_PAYLOAD_ARRAY_5(arr), arr[5]
#define EXPAND_PAYLOAD_ARRAY_7(arr) EXPAND_PAYLOAD_ARRAY_6(arr), arr[6]
#define EXPAND_PAYLOAD_ARRAY_8(arr) EXPAND_PAYLOAD_ARRAY_7(arr), arr[7]
#define EXPAND_PAYLOAD_ARRAY_9(arr) EXPAND_PAYLOAD_ARRAY_8(arr), arr[8]
#define EXPAND_PAYLOAD_ARRAY_10(arr) EXPAND_PAYLOAD_ARRAY_9(arr), arr[9]
#define EXPAND_PAYLOAD_ARRAY_11(arr) EXPAND_PAYLOAD_ARRAY_10(arr), arr[10]
#define EXPAND_PAYLOAD_ARRAY_12(arr) EXPAND_PAYLOAD_ARRAY_11(arr), arr[11]
#define EXPAND_PAYLOAD_ARRAY_13(arr) EXPAND_PAYLOAD_ARRAY_12(arr), arr[12]
#define EXPAND_PAYLOAD_ARRAY_14(arr) EXPAND_PAYLOAD_ARRAY_13(arr), arr[13]
#define EXPAND_PAYLOAD_ARRAY_15(arr) EXPAND_PAYLOAD_ARRAY_14(arr), arr[14]
#define EXPAND_PAYLOAD_ARRAY_16(arr) EXPAND_PAYLOAD_ARRAY_15(arr), arr[15]
#define EXPAND_PAYLOAD_ARRAY_17(arr) EXPAND_PAYLOAD_ARRAY_16(arr), arr[16]
#define EXPAND_PAYLOAD_ARRAY_18(arr) EXPAND_PAYLOAD_ARRAY_17(arr), arr[17]
#define EXPAND_PAYLOAD_ARRAY_19(arr) EXPAND_PAYLOAD_ARRAY_18(arr), arr[18]
#define EXPAND_PAYLOAD_ARRAY_20(arr) EXPAND_PAYLOAD_ARRAY_19(arr), arr[19]
#define EXPAND_PAYLOAD_ARRAY_21(arr) EXPAND_PAYLOAD_ARRAY_20(arr), arr[20]
#define EXPAND_PAYLOAD_ARRAY_22(arr) EXPAND_PAYLOAD_ARRAY_21(arr), arr[21]
#define EXPAND_PAYLOAD_ARRAY_23(arr) EXPAND_PAYLOAD_ARRAY_22(arr), arr[22]
#define EXPAND_PAYLOAD_ARRAY_24(arr) EXPAND_PAYLOAD_ARRAY_23(arr), arr[23]
#define EXPAND_PAYLOAD_ARRAY_25(arr) EXPAND_PAYLOAD_ARRAY_24(arr), arr[24]
#define EXPAND_PAYLOAD_ARRAY_26(arr) EXPAND_PAYLOAD_ARRAY_25(arr), arr[25]
#define EXPAND_PAYLOAD_ARRAY_27(arr) EXPAND_PAYLOAD_ARRAY_26(arr), arr[26]
#define EXPAND_PAYLOAD_ARRAY_28(arr) EXPAND_PAYLOAD_ARRAY_27(arr), arr[27]
#define EXPAND_PAYLOAD_ARRAY_29(arr) EXPAND_PAYLOAD_ARRAY_28(arr), arr[28]
#define EXPAND_PAYLOAD_ARRAY_30(arr) EXPAND_PAYLOAD_ARRAY_29(arr), arr[29]
#define EXPAND_PAYLOAD_ARRAY_31(arr) EXPAND_PAYLOAD_ARRAY_30(arr), arr[30]
#define EXPAND_PAYLOAD_ARRAY_32(arr) EXPAND_PAYLOAD_ARRAY_31(arr), arr[31]

// Generic macro - pass the size as parameter
#define EXPAND_PAYLOAD_ARRAY(arr, N) EXPAND_PAYLOAD_ARRAY_##N(arr)

//------------------------------------------------------------------------------
// Fully automatic struct serialization using memory layout
// No field list needed - works with any standard-layout struct!
//------------------------------------------------------------------------------

// Calculate number of payload slots needed for a struct
template <typename T>
__host__ __device__ constexpr unsigned int payloadSlotsForStruct()
{
    // Each payload slot is 32 bits (4 bytes)
    return (sizeof(T) + 3) / 4; // Round up to nearest multiple of 4 bytes
}

template <typename T>
static __forceinline__ __device__ unsigned int *packStructToPayload(const T &data)
{
    static __device__ unsigned int payload[T::NUM_PAYLOAD_SLOTS];
    const unsigned int *src = reinterpret_cast<const unsigned int *>(&data);
    for (unsigned int i = 0; i < T::NUM_PAYLOAD_SLOTS; ++i)
    {
        payload[i] = src[i];
    }
    return payload;
}

// Generic struct deserialization from payload array
template <typename T>
static __forceinline__ __device__ void unpackStructFromPayload(const unsigned int *payload, T &data)
{
    constexpr unsigned int numSlots = T::NUM_PAYLOAD_SLOTS;
    static_assert(numSlots <= 32, "Struct too large for OptiX payload (max 32 slots)");

    unsigned int *dst = reinterpret_cast<unsigned int *>(&data);
    for (unsigned int i = 0; i < numSlots; ++i)
    {
        dst[i] = payload[i];
    }
}

// Generic load from OptiX payloads
template <typename T>
static __forceinline__ __device__ T loadPayloadStruct()
{
    T data = {};
    constexpr unsigned int numSlots = payloadSlotsForStruct<T>();
    unsigned int *dst = reinterpret_cast<unsigned int *>(&data);

    // Use fall-through switch for efficient access to individual payload slots
    switch (numSlots)
    {
    case 32:
        dst[31] = optixGetPayload_31();
    case 31:
        dst[30] = optixGetPayload_30();
    case 30:
        dst[29] = optixGetPayload_29();
    case 29:
        dst[28] = optixGetPayload_28();
    case 28:
        dst[27] = optixGetPayload_27();
    case 27:
        dst[26] = optixGetPayload_26();
    case 26:
        dst[25] = optixGetPayload_25();
    case 25:
        dst[24] = optixGetPayload_24();
    case 24:
        dst[23] = optixGetPayload_23();
    case 23:
        dst[22] = optixGetPayload_22();
    case 22:
        dst[21] = optixGetPayload_21();
    case 21:
        dst[20] = optixGetPayload_20();
    case 20:
        dst[19] = optixGetPayload_19();
    case 19:
        dst[18] = optixGetPayload_18();
    case 18:
        dst[17] = optixGetPayload_17();
    case 17:
        dst[16] = optixGetPayload_16();
    case 16:
        dst[15] = optixGetPayload_15();
    case 15:
        dst[14] = optixGetPayload_14();
    case 14:
        dst[13] = optixGetPayload_13();
    case 13:
        dst[12] = optixGetPayload_12();
    case 12:
        dst[11] = optixGetPayload_11();
    case 11:
        dst[10] = optixGetPayload_10();
    case 10:
        dst[9] = optixGetPayload_9();
    case 9:
        dst[8] = optixGetPayload_8();
    case 8:
        dst[7] = optixGetPayload_7();
    case 7:
        dst[6] = optixGetPayload_6();
    case 6:
        dst[5] = optixGetPayload_5();
    case 5:
        dst[4] = optixGetPayload_4();
    case 4:
        dst[3] = optixGetPayload_3();
    case 3:
        dst[2] = optixGetPayload_2();
    case 2:
        dst[1] = optixGetPayload_1();
    case 1:
        dst[0] = optixGetPayload_0();
    }
    return data;
}

// Generic store to OptiX payloads
template <typename T>
static __forceinline__ __device__ void storePayloadStruct(const T &data)
{
    constexpr unsigned int numSlots = payloadSlotsForStruct<T>();
    const unsigned int *src = reinterpret_cast<const unsigned int *>(&data);

    // Use switch for efficient access to individual payload slots
    switch (numSlots)
    {
    case 32:
        optixSetPayload_31(src[31]);
    case 31:
        optixSetPayload_30(src[30]);
    case 30:
        optixSetPayload_29(src[29]);
    case 29:
        optixSetPayload_28(src[28]);
    case 28:
        optixSetPayload_27(src[27]);
    case 27:
        optixSetPayload_26(src[26]);
    case 26:
        optixSetPayload_25(src[25]);
    case 25:
        optixSetPayload_24(src[24]);
    case 24:
        optixSetPayload_23(src[23]);
    case 23:
        optixSetPayload_22(src[22]);
    case 22:
        optixSetPayload_21(src[21]);
    case 21:
        optixSetPayload_20(src[20]);
    case 20:
        optixSetPayload_19(src[19]);
    case 19:
        optixSetPayload_18(src[18]);
    case 18:
        optixSetPayload_17(src[17]);
    case 17:
        optixSetPayload_16(src[16]);
    case 16:
        optixSetPayload_15(src[15]);
    case 15:
        optixSetPayload_14(src[14]);
    case 14:
        optixSetPayload_13(src[13]);
    case 13:
        optixSetPayload_12(src[12]);
    case 12:
        optixSetPayload_11(src[11]);
    case 11:
        optixSetPayload_10(src[10]);
    case 10:
        optixSetPayload_9(src[9]);
    case 9:
        optixSetPayload_8(src[8]);
    case 8:
        optixSetPayload_7(src[7]);
    case 7:
        optixSetPayload_6(src[6]);
    case 6:
        optixSetPayload_5(src[5]);
    case 5:
        optixSetPayload_4(src[4]);
    case 4:
        optixSetPayload_3(src[3]);
    case 3:
        optixSetPayload_2(src[2]);
    case 2:
        optixSetPayload_1(src[1]);
    case 1:
        optixSetPayload_0(src[0]);
    }
}

#endif // __CUDACC__ || __INTELLISENSE__

enum class ShaderType
{
    TRACE_CALLER,
    CLOSEST_HIT,
    MISS,
    ANY_HIT,
    INTERSECTION
};

//==============================================================================
#define EMIT_FIELD(type, name, c, h, m) type name;

#define SEM(c, h, m) (OPTIX_PAYLOAD_SEMANTICS_##c | OPTIX_PAYLOAD_SEMANTICS_##h | OPTIX_PAYLOAD_SEMANTICS_##m),
#define EMIT_SEM_float(c, h, m) SEM(c, h, m)
#define EMIT_SEM_float3(c, h, m) SEM(c, h, m) SEM(c, h, m) SEM(c, h, m)
#define EMIT_SEM_int(c, h, m) SEM(c, h, m)
#define EMIT_SEM_unsigned(c, h, m) SEM(c, h, m)
#define EMIT_SEM_bool(c, h, m) SEM(c, h, m)
#define EMIT_SEMANTICS(type, name, c, h, m) EMIT_SEM_##type(c, h, m)

#define SLOTS_float 1
#define SLOTS_float3 3
#define SLOTS_int 1
#define SLOTS_unsigned 1
#define SLOTS_bool 1
#define COUNT_SLOTS(type, name, c, h, m) +SLOTS_##type

#define PAYLOAD_SLOT_COUNT(FIELDS) (0 FIELDS(COUNT_SLOTS))

#define AUTO_SLOTS_float(arr, idx) arr[idx++]
#define AUTO_SLOTS_float3(arr, idx) arr[idx++], arr[idx++], arr[idx++]
#define AUTO_SLOTS_int(arr, idx) arr[idx++]
#define AUTO_SLOTS_unsigned(arr, idx) arr[idx++]
#define AUTO_SLOTS_bool(arr, idx) arr[idx++]

#define EMIT_AUTO_EXPANSION(type, name, c, h, m, arr, idx) , AUTO_SLOTS_##type(arr, idx)

#define SKIP_FIRST_ARG(...) SKIP_FIRST_ARG_IMPL(__VA_ARGS__)
#define SKIP_FIRST_ARG_IMPL(first, ...) __VA_ARGS__

// Load/store helpers - check semantics, advance index if not accessible
#define CAN_READ_CALLER(c) ((OPTIX_PAYLOAD_SEMANTICS_##c & OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ) != 0)
#define CAN_READ_CH(h) ((OPTIX_PAYLOAD_SEMANTICS_##h & OPTIX_PAYLOAD_SEMANTICS_CH_READ) != 0)
#define CAN_READ_MS(m) ((OPTIX_PAYLOAD_SEMANTICS_##m & OPTIX_PAYLOAD_SEMANTICS_MS_READ) != 0)
#define CAN_WRITE_CALLER(c) ((OPTIX_PAYLOAD_SEMANTICS_##c & OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE) != 0)
#define CAN_WRITE_CH(h) ((OPTIX_PAYLOAD_SEMANTICS_##h & OPTIX_PAYLOAD_SEMANTICS_CH_WRITE) != 0)
#define CAN_WRITE_MS(m) ((OPTIX_PAYLOAD_SEMANTICS_##m & OPTIX_PAYLOAD_SEMANTICS_MS_WRITE) != 0)

#define LOAD_CALLER(t, n, c, h, m)            \
    if (CAN_READ_CALLER(c))                   \
        prd.n = optixGetPayloadTyped<t>(idx); \
    else                                      \
        idx += SLOTS_##t;
#define LOAD_CH(t, n, c, h, m)                \
    if (CAN_READ_CH(h))                       \
        prd.n = optixGetPayloadTyped<t>(idx); \
    else                                      \
        idx += SLOTS_##t;
#define LOAD_MS(t, n, c, h, m)                \
    if (CAN_READ_MS(m))                       \
        prd.n = optixGetPayloadTyped<t>(idx); \
    else                                      \
        idx += SLOTS_##t;

#define STORE_CALLER(t, n, c, h, m)       \
    if (CAN_WRITE_CALLER(c))              \
        optixSetPayloadTyped(idx, prd.n); \
    else                                  \
        idx += SLOTS_##t;
#define STORE_CH(t, n, c, h, m)           \
    if (CAN_WRITE_CH(h))                  \
        optixSetPayloadTyped(idx, prd.n); \
    else                                  \
        idx += SLOTS_##t;
#define STORE_MS(t, n, c, h, m)           \
    if (CAN_WRITE_MS(m))                  \
        optixSetPayloadTyped(idx, prd.n); \
    else                                  \
        idx += SLOTS_##t;

#define DEFINE_PAYLOAD_STRUCT(Name, FIELDS)                                      \
    struct Name                                                                  \
    {                                                                            \
        FIELDS(EMIT_FIELD)                                                       \
        static constexpr unsigned int NUM_PAYLOAD_SLOTS = 0 FIELDS(COUNT_SLOTS); \
    };

#define GENERATE_PAYLOAD_SEMANTICS_ARRAY(Name, FIELDS) \
    const unsigned int Name##_payload_semantics[] = {FIELDS(EMIT_SEMANTICS)};

#if defined(__CUDACC__) || defined(__INTELLISENSE__)

#define GENERATE_PAYLOAD_LOAD_FUNCTIONS(Name, FIELDS)                                  \
    template <>                                                                        \
    __forceinline__ __device__ Name optixLoadPayload<Name, ShaderType::TRACE_CALLER>() \
    {                                                                                  \
        Name prd = {};                                                                 \
        int idx = 0;                                                                   \
        FIELDS(LOAD_CALLER)                                                            \
        return prd;                                                                    \
    }                                                                                  \
    template <>                                                                        \
    __forceinline__ __device__ Name optixLoadPayload<Name, ShaderType::CLOSEST_HIT>()  \
    {                                                                                  \
        Name prd = {};                                                                 \
        int idx = 0;                                                                   \
        FIELDS(LOAD_CH)                                                                \
        return prd;                                                                    \
    }                                                                                  \
    template <>                                                                        \
    __forceinline__ __device__ Name optixLoadPayload<Name, ShaderType::MISS>()         \
    {                                                                                  \
        Name prd = {};                                                                 \
        int idx = 0;                                                                   \
        FIELDS(LOAD_MS)                                                                \
        return prd;                                                                    \
    }

// Generate store functions
#define GENERATE_PAYLOAD_STORE_FUNCTIONS(Name, FIELDS)                                                 \
    template <>                                                                                        \
    __forceinline__ __device__ void optixStorePayload<Name, ShaderType::TRACE_CALLER>(const Name &prd) \
    {                                                                                                  \
        int idx = 0;                                                                                   \
        FIELDS(STORE_CALLER)                                                                           \
    }                                                                                                  \
    template <>                                                                                        \
    __forceinline__ __device__ void optixStorePayload<Name, ShaderType::CLOSEST_HIT>(const Name &prd)  \
    {                                                                                                  \
        int idx = 0;                                                                                   \
        FIELDS(STORE_CH)                                                                               \
    }                                                                                                  \
    template <>                                                                                        \
    __forceinline__ __device__ void optixStorePayload<Name, ShaderType::MISS>(const Name &prd)         \
    {                                                                                                  \
        int idx = 0;                                                                                   \
        FIELDS(STORE_MS)                                                                               \
    }

template <typename PayloadType, ShaderType shader>
static __forceinline__ __device__ PayloadType optixLoadPayload();

template <typename PayloadType, ShaderType shader>
static __forceinline__ __device__ void optixStorePayload(const PayloadType &prd);

#endif // __CUDACC__ || __INTELLISENSE__
