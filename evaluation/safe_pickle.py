"""A restricted pickle module for torch.load(..., pickle_module=safe_pickle).

torch 1.13's weights_only unpickler rejects some opcodes used by old (legacy, non-zip) checkpoints. This module
supports every opcode (it is the standard pickle.Unpickler) but only resolves an allow-list of globals, so a
malicious checkpoint cannot import os/subprocess/builtins.eval etc. Storage classes are resolved by torch itself
(its UnpicklerWrapper handles names containing "Storage" before calling find_class here).
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: emotion/, tha_mediapipe/
import pickle

ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"),
    ("torch", "device"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("argparse", "Namespace"),
    ("_codecs", "encode"),  # str -> bytes; how protocol-2 pickles store numpy array buffers
}


class Placeholder:
    """Stands in for training-script classes pickled from __main__ (e.g. POSTER V2's RecorderMeter loss/accuracy
    log). Only stores the attributes; has no behaviour."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        if module == "__main__":
            return Placeholder
        raise pickle.UnpicklingError("safe_pickle: blocked global %s.%s" % (module, name))


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()


def torch_load(path, map_location="cpu"):
    """torch.load through this restricted unpickler.

    Do NOT use torch.load(..., pickle_module=safe_pickle): torch 1.13 silently replaces pickle_module with the
    standard pickle when weights_only is False (torch/serialization.py, `else: pickle_module = pickle`). So this
    calls the same internal loaders torch.load dispatches to, with this module as the pickle module."""
    from torch import serialization as s
    with s._open_file_like(path, "rb") as f:
        if s._is_zipfile(f):
            with s._open_zipfile_reader(f) as z:
                return s._load(z, map_location, __import__(__name__), encoding="utf-8")
        return s._legacy_load(f, map_location, __import__(__name__), encoding="utf-8")

