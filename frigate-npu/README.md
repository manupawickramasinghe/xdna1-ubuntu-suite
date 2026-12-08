# Frigate face recognition on the XDNA NPU

```text
Frigate container (host network)                     host
  face_recognition: {model_size: large, device: npu}
  ArcfaceEmbedding → get_optimized_runner()
     └─ NpuServiceRunner ── TCP 127.0.0.1:5800 ──▶ npu-face (Rust, systemd)
                                                     ArcFace IResNet-100, 104 conv/FC as
                                                     bf16 matmuls on /dev/accel/accel0 (XRT)
```

## NPU usage on the System page

`npu-face` also serves `GET http://127.0.0.1:5801/stats` (inference port + 1): NPU busy % since the
last poll, embeddings/s, mean latency, H-clock, NPU buffer memory. Frigate's `set_npu_usages()`
(patched by `patch_stats.py`) reports it as `npu_usages["amd-xdna"]`, which the existing **System →
General → NPU usage** chart renders. No web UI change is needed.

## Deploy

`<frigate>` is the directory with Frigate's `docker-compose.yml` and `config/`. Tested on a Ryzen 5
8600G (2026-10-15).

1. `npu-face-rs`: `CC=gcc-14 CXX=g++-14 cargo build --release`
2. Copy `arcface.onnx` into `<frigate>/config/model_cache/facedet/`, or let Frigate download it.
3. Install the service. It runs as the user in its instance name, who must be in the `render` group:
   ```bash
   sudo install -m755 npu-face-rs/target/release/npu-face /usr/local/bin/
   sudo install -Dm644 -t /usr/local/share/npu-face/kernels npu-face-rs/kernels/*
   sudo install -m644 frigate-npu/npu-face.env.example /etc/default/npu-face
   sudoedit /etc/default/npu-face          # set NPU_FACE_MODEL to <frigate>/config/model_cache/facedet/arcface.onnx
   sudo install -m644 frigate-npu/npu-face@.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now npu-face@$USER
   ```
   The service validates every NPU layer at startup and won't serve if any layer is wrong. After
   rebuilding, re-run the first `install` line and `sudo systemctl restart npu-face@$USER`.
4. `docker build -t frigate-ncnn-vulkan-npu:latest .` (FROM the current image; adds the runner and the stats hook).
5. In `docker-compose.yml`, set `image: frigate-ncnn-vulkan-npu:latest`. In `config.yml`:
   ```yaml
   face_recognition:
     enabled: true
     model_size: large
     device: npu        # or npu://host:port
   ```
6. `docker compose up -d frigate`. The log should show `Using NPU service at 127.0.0.1:5800`.

### Migrating from the old `npu-face.service`

Earlier versions had a single unit with the user and paths written into it. Replace it with the
template:

```bash
sudo systemctl disable --now npu-face
sudo rm /etc/systemd/system/npu-face.service
# then step 3 above
```

## Rollback

```bash
cd <frigate>
cp config/config.yml.bak-npu-<ts> config/config.yml
cp docker-compose.yml.bak-npu-<ts> docker-compose.yml
docker compose up -d frigate
sudo systemctl disable --now npu-face@$USER
```

If the service is down, Frigate keeps running; the runner logs `NPU service unavailable` and face
recognition returns no result.
