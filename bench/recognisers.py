"""Word recognisers for Indian languages behind one interface: rec(PIL.Image) -> str.

Models are loaded from paths you pass in; nothing is downloaded here.
"""
import io
import os, sys
import numpy as np
from PIL import Image


class Tesseract:
    """Tesseract 5 LSTM, tessdata_fast (kan is 3.6 MB). Built for printed pages."""

    def __init__(self, tessdata_dir, lang="kan"):
        import tesserocr
        self.name = f"tesseract_{lang}_fast"
        self.api = tesserocr.PyTessBaseAPI(path=tessdata_dir, lang=lang,
                                           psm=tesserocr.PSM.SINGLE_LINE)
        self.size_mb = os.path.getsize(os.path.join(tessdata_dir, f"{lang}.traineddata")) / 1e6

    def __call__(self, img):
        # Tesseract prefers dark text on light; flip if the crop is mostly dark.
        g = img.convert("L")
        if np.asarray(g).mean() < 110:
            g = Image.eval(g, lambda v: 255 - v)
        self.api.SetImage(g)
        return self.api.GetUTF8Text().strip()


def _fix_easyocr_tamil():
    """EasyOCR's tamil.pth (143 classes) was trained on the full ta_char.txt, but the
    package config lists only 126 characters (no vowel signs, no va/sha/sa/ha), so the
    model will not load. Rebuild the list the way the other scripts do."""
    import easyocr, easyocr.config as c
    m = c.recognition_models["gen1"]["tamil_g1"]
    path = os.path.join(os.path.dirname(easyocr.__file__), "character", "ta_char.txt")
    ta = [x for x in open(path, encoding="utf-8").read().split("\n") if x]
    base = "".join(ch for ch in m["characters"] if not 0x0B80 <= ord(ch) <= 0x0BFF)
    m["characters"] = base + "".join(ta)


class EasyOCR:
    """EasyOCR CRNN recogniser only (Kannada g2 is 15 MB). lang e.g. "kn", "hi", "ta"."""

    def __init__(self, model_dir, lang="kn", weights="kannada.pth"):
        import easyocr
        if lang == "ta":
            _fix_easyocr_tamil()
        self.name = f"easyocr_{os.path.splitext(weights)[0]}"
        self.r = easyocr.Reader([lang, "en"], gpu=False, detector=False,
                                model_storage_directory=model_dir, download_enabled=False,
                                verbose=False)
        self.size_mb = os.path.getsize(os.path.join(model_dir, weights)) / 1e6

    def __call__(self, img):
        a = np.asarray(img.convert("RGB"))
        h, w = a.shape[:2]
        out = self.r.recognize(a, horizontal_list=[[0, w, 0, h]], free_list=[], detail=0)
        return " ".join(out).strip()


def load_ckpt(path):
    """Read a Lightning checkpoint without running any code from it.

    Most PARSeq checkpoints load with torch.load(weights_only=True). Some
    (hi, mr, te, ml, bn) also store a learning-rate scheduler that the
    safe loader refuses. For those we unpickle with a whitelist of plain
    containers and tensors, and anything else becomes an inert stub.
    """
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        pass
    import pickle, zipfile, collections
    import numpy as np
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("/data.pkl")][0]
    root = pkl[:-len("data.pkl")]
    dtypes = {"FloatStorage": torch.float32, "HalfStorage": torch.float16,
              "LongStorage": torch.int64, "IntStorage": torch.int32,
              "BoolStorage": torch.bool, "DoubleStorage": torch.float64,
              "ByteStorage": torch.uint8, "BFloat16Storage": torch.bfloat16}

    class Stub:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return None
        def __setstate__(self, st): pass

    def rebuild(storage, offset, size, stride, *rest):
        return torch.as_strided(storage, size, stride, offset).clone()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if mod == "torch" and name in dtypes:
                return name
            return Stub()

        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            dt = dtypes[stype] if isinstance(stype, str) else torch.float32
            raw = bytearray(z.read(f"{root}data/{key}"))
            return torch.frombuffer(raw, dtype=dt)

    return U(io.BytesIO(z.read(pkl))).load()


class Parseq:
    """IndicPhotoOCR (IIT Jodhpur) PARSeq, one checkpoint per language (Kannada: 23.8M params).

    Loaded WITHOUT unpickling: weights via torch.load(weights_only=True),
    model built from the repo's own PARSeq class.
    """
    def __init__(self, ckpt, ipocr_repo):
        import torch
        self.name = "indicphotoocr_parseq_" + os.path.splitext(os.path.basename(ckpt))[0]
        sys.path.insert(0, ipocr_repo)
        from IndicPhotoOCR.utils.strhub.models.parseq.system import PARSeq
        from torchvision import transforms as T
        ck = load_ckpt(ckpt)
        hp = dict(ck["hyper_parameters"])
        self.model = PARSeq(**hp).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.tf = T.Compose([T.Resize(tuple(hp["img_size"]), T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(0.5, 0.5)])
        self.torch = torch
        n = sum(p.numel() for p in self.model.parameters())
        self.size_mb = n * 4 / 1e6  # fp32 weights only

    def read(self, img):
        """-> (text, confidence), confidence = product of the per-character probabilities."""
        with self.torch.no_grad():
            x = self.tf(img.convert("RGB")).unsqueeze(0)
            p = self.model(x).softmax(-1)
            preds, probs = self.model.tokenizer.decode(p)
            return self.model.charset_adapter(preds[0]).strip(), float(probs[0].prod())

    def __call__(self, img):
        return self.read(img)[0]


EN_CHARSET = ("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
              "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


class ParseqEnglish(Parseq):
    """English PARSeq-tiny (Bautista & Atienza, Apache-2.0), 6.0M params, 24 MB fp32.

    Weights: github.com/baudm/parseq/releases/download/v1.0.0/parseq_tiny-e7a21b54.pt,
    a plain state dict (loaded with weights_only=True) built into the same PARSeq class.
    """
    def __init__(self, weights, ipocr_repo):
        import torch
        from torchvision import transforms as T
        sys.path.insert(0, ipocr_repo)
        from IndicPhotoOCR.utils.strhub.models.parseq.system import PARSeq
        self.name = "parseq_tiny_english"
        hp = dict(charset_train=EN_CHARSET, charset_test=EN_CHARSET, max_label_length=25, batch_size=384,
                  lr=7e-4, warmup_pct=0.075, weight_decay=0.0, img_size=[32, 128], patch_size=[4, 8],
                  embed_dim=192, enc_num_heads=3, enc_mlp_ratio=4, enc_depth=12, dec_num_heads=6,
                  dec_mlp_ratio=4, dec_depth=1, perm_num=6, perm_forward=True, perm_mirrored=True,
                  decode_ar=True, refine_iters=1, dropout=0.1)
        self.model = PARSeq(**hp).eval()
        self.model.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])
        self.torch = torch
        self.size_mb = sum(p.numel() for p in self.model.parameters()) * 4 / 1e6


class ParseqSmall(Parseq):
    """A small reader trained by train/distill.py: PARSeq-tiny (6M params) copying the big one.

    folder holds student.pt (plain weights, loaded with weights_only=True) and student.json.
    int8=True quantises the linear layers to 8 bits, as on a phone (about 7 MB).
    """
    def __init__(self, folder, ipocr_repo, int8=False):
        import io, json, torch
        from torchvision import transforms as T
        sys.path.insert(0, ipocr_repo)
        from IndicPhotoOCR.utils.strhub.models.parseq.system import PARSeq
        hp = json.load(open(os.path.join(folder, "student.json"), encoding="utf-8"))
        keep = {k: v for k, v in hp.items() if k not in ("lang", "teacher", "steps", "kd", "T", "name")}
        self.model = PARSeq(**keep).eval()
        self.model.model.load_state_dict(torch.load(os.path.join(folder, "student.pt"), map_location="cpu",
                                                    weights_only=True))
        if int8:
            # every linear layer but the output head, which PARSeq reads to find its device
            names = {n for n, m in self.model.model.named_modules()
                     if type(m) is torch.nn.Linear and n != "head"}
            self.model.model = torch.ao.quantization.quantize_dynamic(self.model.model, names, dtype=torch.qint8)
            buf = io.BytesIO(); torch.save(self.model.model.state_dict(), buf)
            self.size_mb = len(buf.getvalue()) / 1e6
        else:
            self.size_mb = sum(p.numel() for p in self.model.parameters()) * 4 / 1e6
        self.name = f"small_parseq_{hp.get('teacher', os.path.basename(folder))}" + ("_int8" if int8 else "")
        self.tf = T.Compose([T.Resize(tuple(hp["img_size"]), T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(0.5, 0.5)])
        self.torch = torch


# Names used by week 1 code
EasyOCRKannada = EasyOCR
ParseqKannada = Parseq


def build(kind, lang, tessdata="", easyocr_dir="", parseq_dir="", ipocr_repo=""):
    """Make a recogniser for a language from the folders that hold the weights."""
    from langs import LANGS
    L = LANGS[lang]
    if kind == "tesseract":
        return Tesseract(tessdata, L["tess"])
    if kind == "easyocr":
        if not L["easyocr"]:
            raise ValueError(f"EasyOCR has no {L['name']} model")
        return EasyOCR(easyocr_dir, *L["easyocr"])
    if kind == "parseq":
        return Parseq(os.path.join(parseq_dir, L["parseq"] + ".ckpt"), ipocr_repo)
    if kind in ("small", "small_int8", "small2", "small2_int8"):
        # SMALL_DIR/<checkpoint name>/student.pt, written by train/distill.py; round 2 in SMALL2_DIR
        base = os.environ.get("SMALL2_DIR" if kind.startswith("small2") else "SMALL_DIR", "")
        d = os.path.join(base, L["parseq"])
        if not (os.path.exists(os.path.join(d, "student.pt")) and os.path.exists(os.path.join(d, "student.json"))):
            raise ValueError(f"no small reader for {L['name']} in {d}")
        r = ParseqSmall(d, ipocr_repo, int8=kind.endswith("_int8"))
        if kind.startswith("small2"):
            r.name = r.name.replace("small_", "small2_", 1)
        return r
    raise ValueError(kind)
