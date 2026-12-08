# xdna-telemetry

Rust crate that reads AMD XDNA NPU telemetry from the in-tree `amdxdna` driver
(`GET_INFO` / `GET_ARRAY` ioctls on `/dev/accel/accelN`), without XRT. Used by
`monitor-rs` (xdna-top) and `npu-face-rs` (the `/stats` endpoint).

It follows the same rules as the C++ reader, `include/xdna_telemetry.hpp`:
polling never wakes a runtime-suspended NPU, and a context counts as busy only
with commands in flight or completions since the previous sample.

```bash
cargo test --manifest-path telemetry-rs/Cargo.toml
```
