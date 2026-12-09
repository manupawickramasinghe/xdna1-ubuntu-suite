# xdna1-ubuntu-suite

Tooling for the **1st-gen AMD XDNA NPU** (Ryzen 7040 / 8040 / 8000G "Phoenix / Hawk Point",
PCI `1022:1502`, `RyzenAI-npu1`) on Ubuntu / Pop!_OS 24.04:

| Component | Status | What it is |
| --- | --- | --- |
| `include/xdna_telemetry.hpp` + `tools/xdna_stat` | ✅ working, tested on 8600G | Header-only C++20 telemetry reader for the in-tree `amdxdna` driver |
| `btop-patch/` | ✅ working, tested on 8600G | Adds the NPU as a panel in [btop](https://github.com/aristocratos/btop): `btop-patch/build_btop.sh` |
| `scripts/install_xdna1_ubuntu.sh` | ✅ installed XRT 2.27.0 on Pop!_OS 24.04, `xrt-smi validate` PASS | Staged XRT + `xrt_plugin-amdxdna` builder/installer with a Pop!_OS flavor shim |
| `runtime-cpp/` | ✅ verified on hardware: **10-min burn PASS, 6.3M runs, 0 errors** ([results](docs/results/README.md)) | XRT `.xclbin` runner, Unix-socket daemon, `xdna_burn` benchmark/burn test |
| `monitor-rs/` | ✅ working, tested on 8600G | Standalone Rust TUI (`xdna-top`): AIE tile grid, utilisation chart, contexts, BO memory |
| `telemetry-rs/` | ✅ used by `xdna-top` and `npu-face` | Rust telemetry crate, same rules as `xdna_telemetry.hpp` (never wakes a suspended NPU) |
| `npu-face-rs/` | ✅ serving Frigate on the 8600G: ArcFace **127 ms** p50, every NPU layer validated | Runs face-embedding CNNs' conv/FC layers as bf16 matmuls on the NPU (small ONNX interpreter + XRT), serves embeddings over TCP |
| `frigate-npu/` | ✅ deployed with Frigate on the 8600G | Frigate side: `device: npu` runner, System-page NPU usage hook, `npu-face` systemd unit |
| `examples/face-rtsp/` | 🧪 experiment: correct, but 170 ms/face on the NPU vs 20 ms on CPU | RTSP face recognition (YuNet + SFace) with CPU and NPU (IREE) embedding backends |

## What the kernel actually exposes (verified on kernel 7.1, Ryzen 5 8600G)

Measured with `xdna_stat` against the real driver; see [docs/FINDINGS.md](docs/FINDINGS.md).

| Data | Source | On 8600G |
| --- | --- | --- |
| Array topology | `GET_INFO / QUERY_AIE_METADATA` | 5 cols × 6 rows (4 core, 1 mem, 1 shim), AIE v1.1 |
| Clocks | `GET_INFO / QUERY_CLOCK_METADATA` | MP-NPU 960 MHz, H-clock 1800 MHz |
| Firmware | `GET_INFO / QUERY_FIRMWARE_VERSION` | 1.5.5.391 |
| Power / per-column utilisation | `GET_INFO / QUERY_SENSORS` | **`ENODEV`**: no amd-pmf NPU metrics on desktop APUs |
| Hardware contexts | `GET_ARRAY / HW_CONTEXT_ALL` | ✅ (pid, column partition, state, cmd counters) |
| Per-process BO memory | `GET_ARRAY / BO_USAGE` | ✅ |
| `/proc/<pid>/fdinfo` `drm-*` keys | fdinfo | ❌ not emitted by `amdxdna` on 7.1 |

Because the sensors aren't available, utilisation falls back to **column occupancy**: the
percentage of the 5 AIE columns owned by contexts that are `ACTIVE`, have commands in flight, or
completed commands since the last sample. That measures partition occupancy, not ALU
utilisation.

### Runtime PM

The NPU runtime-suspends about 5 s after its last ioctl, and **any** `GET_INFO` ioctl wakes it.
`xdna::Device::sample()` reads `power/runtime_status` first and issues no ioctls while the
device is suspended. After 3 idle samples it re-queries only every 10 s, so a 1 Hz monitor
doesn't keep an idle NPU powered.

## Build

```bash
cmake -S . -B build && cmake --build build -j
./build/xdna_stat            # one sample (won't wake a suspended NPU)
./build/xdna_stat -w         # wake and query
./build/xdna_stat -i 1000    # live, 1 s interval
./build/xdna_stat --json --scan-pids
```

Your user must be in the `render` group (`/dev/accel/accel0` is `root:render 0660`).

## Layout

```text
include/       amdxdna_accel.h (vendored UAPI), xdna_telemetry.hpp
tools/         xdna_stat.cpp
scripts/       XRT installer, NPU kernel helpers, release script
runtime-cpp/   XRT runner, daemon, burn test
btop-patch/    patch for aristocratos/btop
monitor-rs/    Rust TUI (xdna-top)
telemetry-rs/  Rust telemetry crate shared by monitor-rs and npu-face-rs
npu-face-rs/   face embeddings on the NPU (Rust), served to Frigate
frigate-npu/   Frigate integration: runner, stats hook, systemd unit
examples/      face-rtsp: RTSP face recognition experiments (Python)
docs/          hardware findings, benchmark and burn-test results
```

The Rust components build independently:

```bash
cargo build --release --manifest-path monitor-rs/Cargo.toml                   # xdna-top, no XRT needed
CC=gcc-14 CXX=g++-14 cargo build --release --manifest-path npu-face-rs/Cargo.toml   # needs XRT, see npu-face-rs/README.md
```
