"""Download the other HSEmotion / EmotiEffLib ONNX models compared in results/ (Apache-2.0) into models/.

Only the chosen model (enet_b0_8_va_mtl) and the MediaPipe face landmarker are committed to git; the comparison
models are needed only to re-run the full tables. POSTER V2 and DDAMFN++ have no ONNX release: export them with
evaluation/export_torch_fer.py (needs torch + their repositories, see evaluation/README.md).

    python evaluation\\download_models.py
"""
import os
import urllib.request

BASE = "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/"
MODELS = ["enet_b0_8_best_vgaf", "enet_b0_8_best_afew", "enet_b2_7", "enet_b2_8", "mbf_va_mtl", "mobilevit_va_mtl"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

for name in MODELS:
    path = os.path.join(OUT, name + ".onnx")
    if os.path.exists(path):
        print("have", path)
        continue
    print("downloading", name)
    urllib.request.urlretrieve(BASE + name + ".onnx", path)
print("done")
