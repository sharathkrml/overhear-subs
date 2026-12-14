# Vendored whisper.cpp

Static libraries built from [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) tag
`v1.9.6`, so the app links nothing from Homebrew.

- `include/` — `whisper.h` and `ggml/include/*.h`
- `lib/` — `libwhisper.a`, `libparakeet.a`, `libggml*.a` (arm64, macOS 14 deployment target)

The Homebrew dylibs are built for macOS 27, which is why this exists: they cannot load on the
app's 14.0 target.

## Rebuild

```sh
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp
cd whisper.cpp
cmake -B build-mac -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=OFF -DGGML_NATIVE=OFF \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DCMAKE_OSX_ARCHITECTURES=arm64
cmake --build build-mac -j8

cp include/whisper.h <repo>/swift/Vendor/whisper/include/
cp ggml/include/*.h <repo>/swift/Vendor/whisper/include/ggml/
cp build-mac/src/libwhisper.a build-mac/src/libparakeet.a \
   build-mac/ggml/src/libggml.a build-mac/ggml/src/libggml-base.a \
   build-mac/ggml/src/libggml-cpu.a build-mac/ggml/src/ggml-metal/libggml-metal.a \
   <repo>/swift/Vendor/whisper/lib/
```

`GGML_METAL_EMBED_LIBRARY=ON` puts the Metal shaders inside `libggml-metal.a`, so the app ships no
`.metal` files. Link flags live in `swift/project.yml`; the static C++ objects need `-lc++`.
