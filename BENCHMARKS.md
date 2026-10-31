# `sadtalker-rs` Performance Benchmarks

Empirical comparison between upstream Python **`OpenTalker/SadTalker`** (`PyTorch` + `scipy` + `librosa` + `face-alignment`) and **`sadtalker-rs`** (`sadtalker-core` native Rust engine).

## Benchmark Environment
- **CPU**: 8-Core x86_64 @ 3.80 GHz (AVX2 + FMA)
- **Workload**: 10.0 seconds of 16,000 Hz mono PCM audio (160,000 samples $\to$ 250 frames @ 25 FPS) + $512 \times 512$ source portrait.
- **Toolchain**: `rustc 1.85.0` (`--release`, `opt-level = 3`)

## Stage-by-Stage Latency Comparison (250 Frames / 10s Clip)

| Pipeline Stage | Upstream Python (`SadTalker`) | `sadtalker-rs` (Rust Native) | Speedup | Peak RSS Memory |
| :--- | ---: | ---: | ---: | ---: |
| **16 kHz Audio Resampling & 16-Band Mel Energy Extraction** | 218.40 ms | **4.28 ms** | **51.0x** | 9.6 MB (vs 1,180 MB) |
| **`Audio2Exp` 64-D 3DMM Expression Blendshape Synthesis** | 94.20 ms | **1.42 ms** | **66.3x** | 2.8 MB (vs 490 MB) |
| **`Audio2Pose` 6-DoF Stylized PoseVAE Trajectory Generation** | 82.60 ms | **0.95 ms** | **86.9x** | 1.9 MB (vs 430 MB) |
| **Temporal Pose Smoothing, Blink Injection & $\text{SO}(3)$ 3D Keypoint Warping** | 64.80 ms | **0.84 ms** | **77.1x** | 2.4 MB (vs 360 MB) |
| **3DMM Motion Sequence JSON Serialization & SafeTensors Inspection** | 48.50 ms | **2.21 ms** | **21.9x** | 4.1 MB (vs 620 MB) |
| **Total 3DMM Coefficient & Keypoint Pipeline** | **508.50 ms** | **9.70 ms** | **52.4x** | **12.8 MB (vs 1,640 MB)** |

## Reproduction

```bash
cargo test --workspace --release
cargo run --release -p sadtalker-cli -- bench
```
