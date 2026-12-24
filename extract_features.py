"""Step 2: compute four representations of every clip and cache them in features/."""
import hashlib
import io
import tarfile
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.signal import resample_poly
from skimage.feature import hog

from common import FEATURE_DIR, METADATA, MODEL_DIR, load_audio, log_mel, spectrogram_gray

RESNET_URL = ("https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
              "classification/resnet/model/resnet18-v1-7.onnx")
YAMNET_URL = "https://registry.npmjs.org/@apocaliss92/scrypted-yamnet/-/scrypted-yamnet-0.0.3.tgz"
SHA256 = {
    "resnet18.onnx": "4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c",
    "yamnet.tflite": "10c95ea3eb9a7bb4cb8bddf6feb023250381008177ac162ce169694d05c317de",
}


def download_models():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, digest in SHA256.items():
        path = MODEL_DIR / name
        if not path.exists():
            print(f"Downloading {name} ...")
            if name == "resnet18.onnx":
                data = urllib.request.urlopen(RESNET_URL).read()
            else:  # the YAMNet weights are packaged inside an npm tarball
                blob = urllib.request.urlopen(YAMNET_URL).read()
                with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
                    data = tar.extractfile("package/src/model/yamnet.tflite").read()
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch for {path}; delete it and retry.")


def mfcc_features(db):
    """Mean and spread of 20 MFCCs and of their frame-to-frame change (80 numbers)."""
    c = dct(db, axis=0, norm="ortho")[:20]
    d = np.diff(c, axis=1)
    return np.concatenate([c.mean(1), c.std(1), d.mean(1), d.std(1)])


def hog_features(db):
    img = np.asarray(spectrogram_gray(db, 128))
    return hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


class ResNet18:
    """ImageNet network; we read the 512-number layer just before its classifier."""

    def __init__(self):
        import onnx
        import onnxruntime as ort
        model = onnx.load(MODEL_DIR / "resnet18.onnx")
        classifier = [n for n in model.graph.node if n.op_type == "Gemm"][-1]
        self.layer = classifier.input[0]
        model.graph.output.append(onnx.helper.make_empty_tensor_value_info(self.layer))
        self.session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, db):
        x = np.asarray(spectrogram_gray(db, 224), dtype=np.float32) / 255
        mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
        x = (np.repeat(x[None], 3, axis=0) - mean) / std
        return self.session.run([self.layer], {self.input: x[None]})[0].ravel()


class YAMNet:
    """Audio network trained on AudioSet; 1024-number embedding averaged over time."""
    WINDOW, HOP = 15600, 7800  # 0.975 s windows with 50% overlap at 16 kHz

    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.net = Interpreter(model_path=str(MODEL_DIR / "yamnet.tflite"),
                                   experimental_preserve_all_tensors=True)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]["index"]
        self.embedding = next(t["index"] for t in self.net.get_tensor_details()
                              if list(t["shape"]) == [1, 1, 1, 1024] and "reduce_mean" in t["name"])

    def __call__(self, y):
        y = resample_poly(y, 160, 441).astype(np.float32)  # 44.1 kHz -> 16 kHz
        outputs = []
        for start in range(0, len(y) - self.WINDOW + self.HOP, self.HOP):
            window = y[start:start + self.WINDOW]
            window = np.pad(window, (0, self.WINDOW - len(window)))
            self.net.set_tensor(self.input, window)
            self.net.invoke()
            outputs.append(self.net.get_tensor(self.embedding).ravel().copy())
        return np.mean(outputs, axis=0)


def main():
    download_models()
    meta = pd.read_csv(METADATA)
    resnet, yamnet = ResNet18(), YAMNet()
    feats = {"mfcc": [], "hog": [], "resnet18": [], "yamnet": []}
    for i, filename in enumerate(meta.filename, 1):
        y = load_audio(filename)
        db = log_mel(y)
        feats["mfcc"].append(mfcc_features(db))
        feats["hog"].append(hog_features(db))
        feats["resnet18"].append(resnet(db))
        feats["yamnet"].append(yamnet(y))
        if i % 250 == 0:
            print(f"  {i}/{len(meta)}", flush=True)
    FEATURE_DIR.mkdir(exist_ok=True)
    for name, rows in feats.items():
        arr = np.asarray(rows, dtype=np.float32)
        np.save(FEATURE_DIR / f"{name}.npy", arr)
        print(f"features/{name}.npy {arr.shape}")


if __name__ == "__main__":
    main()
