"""Pinned multilingual E5 encoder. No model-specific Python code is downloaded."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE = Path(__file__).resolve().parent / ".cache"
FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def model_file(config, name):
    path = CACHE / "model" / Path(name).name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/{config['model']}/resolve/{config['revision']}/{name}"
        print("Downloading", name, flush=True)
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
            copyfileobj(src, dst)
        if sha256(tmp.read_bytes()).hexdigest() != FILES[name]:
            raise ValueError(f"Checksum mismatch: {url}")
        tmp.replace(path)
    elif sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Remove damaged model file and retry: {path}")
    return path


class Encoder:
    def __init__(self, config):
        self.tokenizer = Tokenizer.from_file(str(model_file(config, "tokenizer.json")))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_file(config, "onnx/model_quantized.onnx")),
            opts, providers=["CPUExecutionProvider"]
        )

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def vector(self, ids, prefix):
        # Encode one item at a time: no padding, and dynamic quantization
        # cannot depend on unrelated examples in a batch.
        sequence = [self.tokenizer.token_to_id("<s>"), *self.tokens(prefix), *ids,
                    self.tokenizer.token_to_id("</s>")]
        if len(sequence) > 512:
            raise ValueError("E5 input exceeds 512 tokens")
        x = np.asarray([sequence], dtype=np.int64)
        states = self.session.run(["last_hidden_state"], {
            "input_ids": x, "attention_mask": np.ones_like(x), "token_type_ids": np.zeros_like(x)
        })[0]
        pooled = states[0].mean(axis=0)
        return pooled / np.linalg.norm(pooled)
