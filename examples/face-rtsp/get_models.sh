#!/usr/bin/env bash
# Download YuNet + SFace (OpenCV zoo) at a pinned commit, verify their SHA-256,
# and strip SFace's initializer-as-input entries, which otherwise turn the
# weights into runtime arguments for IREE.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models

# opencv/opencv_zoo commit; the checksums are the files' git-lfs oids there.
ZOO_COMMIT="${ZOO_COMMIT:-48b10fa505aeb51fbd127fc60a5c660040e823b7}"
base="https://github.com/opencv/opencv_zoo/raw/$ZOO_COMMIT/models"

fetch() { # fetch PATH_IN_ZOO DEST SHA256
	local part="$2.part"
	curl -fL -o "$part" "$base/$1"
	if ! echo "$3  $part" | sha256sum --check --quiet -; then
		rm -f "$part"
		echo "SHA-256 mismatch for $1 (expected $3); not using it" >&2
		exit 1
	fi
	mv "$part" "$2"
}

fetch face_detection_yunet/face_detection_yunet_2023mar.onnx models/face_detection_yunet_2023mar.onnx \
	8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
fetch face_recognition_sface/face_recognition_sface_2021dec.onnx models/face_recognition_sface_2021dec.onnx \
	0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79

python3 - <<'PY'
import onnx
p = "models/face_recognition_sface_2021dec.onnx"
m = onnx.load(p)
inits = {i.name for i in m.graph.initializer}
keep = [i for i in m.graph.input if i.name not in inits]
del m.graph.input[:]
m.graph.input.extend(keep)
onnx.checker.check_model(m)
onnx.save(m, p)
print("SFace inputs:", [i.name for i in m.graph.input])
PY
