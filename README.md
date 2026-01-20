# VPT

Volumetric path tracer

## Compilation Steps

```sh
rm -rf build  # for hard reset
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release  # initial setup
cmake --build build -j"$(nproc)"  # rebuild

./build/bin/optixVolPathTracer
./build/bin/optixVolPathTracer --iterations 200 --learning-rate 0.1 --launch-samples 128
```
