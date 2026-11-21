"""The chosen emotion model: HSEmotion / EmotiEffLib enet_b0_8_va_mtl (Savchenko, Apache-2.0), run with ONNX Runtime.

EfficientNet-B0, pre-trained for face identification on VGGFace2 and fine-tuned on AffectNet as a multi-task model.
Input: RGB face crop 224x224, /255, ImageNet mean/std, NCHW float32.
Output (10 values): logits of 8 AffectNet classes (anger, contempt, disgust, fear, happiness, neutral, sadness,
surprise), then valence and arousal (roughly -1..1; checked on RAVDESS: happy has the highest valence, surprise /
anger the highest arousal, sadness the lowest).
Contempt is not used (no such class in the evaluation datasets, nor in THA4's expression set): the softmax is taken
over the other 7 logits.
"""
import onnxruntime  # noqa: F401  (load ONNX Runtime's DLLs before other libraries that ship MSVC runtimes)

import os

import cv2
import numpy

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
MODEL_CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
MEAN = numpy.array([0.485, 0.456, 0.406], numpy.float32)
STD = numpy.array([0.229, 0.224, 0.225], numpy.float32)
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models",
                             "enet_b0_8_va_mtl.onnx")


def default_providers():
    available = onnxruntime.get_available_providers()
    return [p for p in ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"] if p in available]


class EmotionRecognizer:
    def __init__(self, model_path=DEFAULT_MODEL, providers=None):
        options = onnxruntime.SessionOptions()
        options.enable_mem_pattern = False  # required by the DirectML provider
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        self.session = onnxruntime.InferenceSession(model_path, options, providers=providers or default_providers())
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])
        self.columns = [MODEL_CLASSES.index(e) for e in EMOTIONS]

    def preprocess(self, face_rgb):
        x = cv2.resize(face_rgb, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(numpy.float32) / 255.0
        return ((x - MEAN) / STD).transpose(2, 0, 1)

    def predict(self, faces_rgb):
        """faces_rgb: list of HxWx3 uint8 RGB crops -> (probs (n, 7) in EMOTIONS order, valence (n,), arousal (n,))."""
        x = numpy.stack([self.preprocess(f) for f in faces_rgb])
        out = self.session.run(None, {self.input_name: x})[0]
        z = out[:, self.columns]
        z = numpy.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True), out[:, -2], out[:, -1]

    def predict_one(self, face_rgb):
        probs, valence, arousal = self.predict([face_rgb])
        return probs[0], float(valence[0]), float(arousal[0])

    def providers(self):
        return self.session.get_providers()
