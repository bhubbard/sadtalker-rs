# `sadtalker-rs` — 3DMM Stylized Audio-Driven Talking Face Engine in Pure Rust

[![CI](https://github.com/bhubbard/sadtalker-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/bhubbard/sadtalker-rs/actions/workflows/ci.yml)
[![Interactive Studio](https://img.shields.io/badge/Interactive_Studio-code.brandonhubbard.com%2Fsadtalker--rs-2b5cff?style=flat-square)](https://code.brandonhubbard.com/sadtalker-rs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

**`sadtalker-rs`** is a native, memory-safe Rust port of [**OpenTalker/SadTalker**](https://github.com/OpenTalker/SadTalker) (*CVPR 2023: Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation*). It decouples 16 kHz audio conditioning into 64-dimensional 3D Morphable Model (3DMM) facial expression blendshapes (`ExpNet` / `Audio2ExpGenerator`) and 6-DoF $\text{SO}(3)$ Euler head pose trajectories (`PoseVAE` / `Audio2PoseGenerator`), complete with canonical 3D facial keypoint warping (`compute_3d_keypoints`), Gaussian temporal smoothing (`smooth_pose`), and natural periodic eye-blink injection (`inject_natural_blinks`).

---

## Core Architecture (`sadtalker-core` + `sadtalker-cli`)

1. **3DMM Motion Coefficients & $\text{SO}(3)$ Keypoint Warping (`crates/sadtalker-core/src/coeff.rs`)**
   - `PoseCoeff`: 6-DoF head orientation ($\text{pitch}, \text{yaw}, \text{roll}$) and translation ($t_x, t_y, t_z$) with intrinsic $3 \times 3$ rotation matrix projection (`rotation_matrix_3x3` and `transform_point`).
   - `MotionSequence`: Stores the 80-dimensional constant identity vector (`id_coeff`) and per-frame `FrameCoeff` (64-D `exp` blendshapes + `eye_blink`), supporting `compute_3d_keypoints`, Gaussian window `smooth_pose`, and sinusoidal `inject_natural_blinks`.
2. **Audio2Exp 64-D Blendshape Generator (`crates/sadtalker-core/src/audio2exp.rs`)**
   - `Audio2ExpGenerator::generate_expressions`: Maps 16-band Hamming-windowed Mel filterbank energies (`AudioProcessor::extract_features`) to jaw opening, mouth spread, brow lift, and 12 phonemic articulation blendshapes with configurable `expression_scale`.
3. **Audio2Pose Stylized PoseVAE Trajectory Synthesizer (`crates/sadtalker-core/src/audio2pose.rs`)**
   - `Audio2PoseGenerator::generate_poses`: Synthesizes rhythmic 6-DoF head pose trajectories across 46 `pose_style` presets (`0..=45`), `--still` micro-movement mode, or reference pose looping.
4. **Portrait Crop Alignment & SafeTensors Inspector (`crates/sadtalker-core/src/facerender.rs`, `weights.rs`)**
   - `FaceRenderer`: Source portrait loading, canonical $256 \times 256$ / $512 \times 512$ crop alignment (`PreprocessMode`), and FFmpeg H.264/AAC muxing.
   - `WeightsInspector`: Zero-copy `.safetensors` checkpoint inspection.

---

## CLI Usage

```bash
# Run full SadTalker 3DMM animation pipeline
cargo run --release -p sadtalker-cli -- generate \
  --source-image portrait.png \
  --driven-audio speech_16k.wav \
  --result-dir ./results \
  --size 512 \
  --pose-style 4 \
  --expression-scale 1.25

# Extract 3DMM motion coefficients (Pose + 64-D Exp + Eye Blinks) to JSON
cargo run --release -p sadtalker-cli -- audio2coeff \
  --source-image portrait.png \
  --driven-audio speech_16k.wav \
  --output motion_coefficients.json

# Run Audio2Pose + Audio2Exp + 3DMM smoothing benchmark
cargo run --release -p sadtalker-cli -- bench
```

---

## Performance Benchmarks vs. Upstream Python (`OpenTalker/SadTalker`)

See [`BENCHMARKS.md`](BENCHMARKS.md) for full methodology and hardware telemetry (**52.4x aggregate speedup**).
