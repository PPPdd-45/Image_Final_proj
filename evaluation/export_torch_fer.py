"""Export recent PyTorch FER models (AffectNet-7 checkpoints) to ONNX, so they run with onnxruntime like HSEmotion.

  posterv2_affectnet7   POSTER V2 / POSTER++ (Mao et al., arXiv 2301.12149, 2023), github.com/Talented-Q/POSTER_V2
  ddamfnpp_affectnet7   DDAMFN++ (Zhang et al., Electronics 12(17):3595, 2023), github.com/SainingZhang/DDAMFN

Both output 7 logits in AffectNet order: neutral, happiness, sadness, surprise, fear, disgust, anger.
Input: RGB, resized (224 / 112), /255, ImageNet mean/std (as in the repos' test scripts).

    python evaluation\\export_torch_fer.py
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
# Every checkpoint is read with safe_pickle.torch_load: the files come from third-party Google Drive / GitHub links,
# and safe_pickle only resolves an allow-list of globals (tensors, OrderedDict, ...), so a pickle cannot run code.
# torch.load itself is replaced while the repos' model code runs, so their own torch.load calls go through it too.
# (torch 1.13's weights_only=True cannot read the legacy-format mobilefacenet checkpoint, and torch.load ignores
# pickle_module= unless weights_only is set; see safe_pickle.torch_load.)
import os
import sys

import numpy
import torch

import safe_pickle

REPOS = "third_party/fer_repos"
OUT = "models"  # next to the other emotion ONNX models


def safe_build(root, make, redirect=None):
    """Import and construct a repo's model with torch.load routed through safe_pickle."""
    real_load = torch.load

    def load(path, *a, **k):
        if redirect is not None:
            path = redirect(path)
        return safe_pickle.torch_load(path)

    sys.path.insert(0, root)
    torch.load = load
    try:
        return make()
    finally:
        torch.load = real_load
        sys.path.remove(root)


def window_reverse_any_batch(windows, window_size, H, W, h_w, w_w):
    """POSTER V2's window_reverse with the batch size left as -1. The original computes
    B = int(windows.shape[0] / ...), which the ONNX trace freezes to the export batch size."""
    c = windows.shape[-1]
    x = windows.view(-1, h_w, w_w, window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, c)


def build_poster():
    root = os.path.join(REPOS, "POSTER_V2")
    pretrain = os.path.join(root, "models", "pretrain")

    def redirect(path):  # the repo hard-codes its author's Windows paths for the backbone weights
        if isinstance(path, str) and "86187" in path:
            return os.path.join(pretrain, os.path.basename(path))
        return path

    def make():
        import models.PosterV2_7cls as poster
        poster.window_reverse = window_reverse_any_batch
        return poster.pyramid_trans_expr2(img_size=224, num_classes=7)

    model = safe_build(root, make, redirect)
    ckpt = safe_pickle.torch_load(os.path.join(root, "checkpoint", "affectnet7.pth"))
    sd = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd)
    for m in list(sys.modules):
        if m == "models" or m.startswith("models."):
            del sys.modules[m]
    return model, 224, lambda out: out


class MeanPool(torch.nn.Module):
    """AdaptiveAvgPool2d((None, 1)) / ((1, None)) == mean over one spatial axis; the adaptive form has no ONNX export
    when the other axis size is not a constant."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.mean(dim=self.dim, keepdim=True)


def build_ddamfn():
    root = os.path.join(REPOS, "DDAMFN", "DDAMFN++")

    def make():
        from networks.DDAM import DDAMNet
        from networks.MixedFeatureNet import CoordAtt
        return DDAMNet(num_class=7, num_head=2, pretrained=False), CoordAtt

    model, CoordAtt = safe_build(root, make)
    ckpt = safe_pickle.torch_load(os.path.join(root, "checkpoints_ver2.0", "affecnet7_epoch19_acc0.671.pth"))
    model.load_state_dict(ckpt["model_state_dict"])
    for m in model.modules():
        if isinstance(m, CoordAtt):
            m.pool_h, m.pool_w = MeanPool(3), MeanPool(2)  # (N,C,H,1) and (N,C,1,W), same as the originals
    return model, 112, lambda out: out[0]  # forward returns (logits, feat, heads)


class Wrap(torch.nn.Module):
    def __init__(self, model, pick):
        super().__init__()
        self.model, self.pick = model, pick

    def forward(self, x):
        return self.pick(self.model(x))


def main():
    import onnxruntime
    os.makedirs(OUT, exist_ok=True)
    for name, build in [("posterv2_affectnet7", build_poster), ("ddamfnpp_affectnet7", build_ddamfn)]:
        try:
            export_one(onnxruntime, name, build)
        except Exception:
            import traceback
            print("FAILED %s:" % name)
            traceback.print_exc()


def export_one(onnxruntime, name, build):
    model, size, pick = build()
    net = Wrap(model, pick).eval()
    x = torch.randn(4, 3, size, size)
    with torch.no_grad():
        ref = net(x).numpy()
    path = os.path.join(OUT, name + ".onnx")
    torch.onnx.export(net, x, path, input_names=["input"], output_names=["output"], opset_version=17,
                      dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}})
    sess = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    for b in (1, 4, 13):  # other batch sizes than the export one: catches sizes frozen by the trace
        x = torch.randn(b, 3, size, size)
        with torch.no_grad():
            ref = net(x).numpy()
        got = sess.run(None, {"input": x.numpy()})[0]
        print("%s batch %2d: max |onnx - torch| = %.2e, argmax same: %s" % (
            name, b, numpy.abs(got - ref).max(), (got.argmax(1) == ref.argmax(1)).all()))
    print("wrote", path)


if __name__ == "__main__":
    main()
