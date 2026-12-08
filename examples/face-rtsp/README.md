# face-rtsp: RTSP face recognition with NPU embeddings (experiment)

YuNet detects faces in an RTSP stream and SFace embeds them; an embedding matches an enrolled person
when the cosine similarity is ≥ 0.363 (SFace's threshold). This was the first attempt at face
embeddings on the XDNA1 NPU; the production path is [`npu-face-rs`](../../npu-face-rs) (Rust + XRT).

```bash
./get_models.sh                                   # YuNet + SFace from the OpenCV zoo
export FACE_RTSP_URL=rtsp://camera:8554/stream    # or pass --url
python3 face_rtsp.py enroll --name me --seconds 20
python3 face_rtsp.py run --seconds 60 --embed npu
```

Embedding backends (`--embed`):

| Backend | How | Needs |
| --- | --- | --- |
| `cpu` (default) | onnxruntime | `opencv-python numpy onnxruntime` |
| `npu` | `npu_cnn.py`: regular convs (im2col) and the FC run as padded bf16 matmuls on the NPU through IREE; depthwise conv and elementwise ops on the CPU | an [iree-amd-aie](https://github.com/nod-ai/iree-amd-aie) build (`IREE_AIE_BUILD`), Peano (`PEANO_INSTALL_DIR`), `onnx ml_dtypes` |
| `iree` | one IREE module for the whole model (`--vmfb`, `--device`) | a compiled module; SFace doesn't compile for npu1 |

Result on the 8600G ([docs/FINDINGS.md](../../docs/FINDINGS.md)): NPU and CPU embeddings agree
(cosine ≥ 0.9999, identical decisions on 194 faces), but the NPU path takes **170 ms/face vs 20 ms
on the CPU** because each IREE dispatch costs ~10 ms. `npu-face-rs` avoids that with XRT directly.

Enrolled embeddings are stored in `enrolled/<name>.npy`. They're biometric data and are gitignored;
don't commit them.
