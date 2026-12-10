"""Kannada word recognisers behind one interface: rec(PIL.Image) -> str.

Models are loaded from paths you pass in; nothing is downloaded here.
"""
import os, sys
import numpy as np
from PIL import Image


class Tesseract:
    """Tesseract 5 LSTM, tessdata_fast kan (3.6 MB). Built for printed pages."""
    name = "tesseract_kan_fast"

    def __init__(self, tessdata_dir, lang="kan"):
        import tesserocr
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


class EasyOCRKannada:
    """EasyOCR 'kannada_g2' CRNN (15 MB .pth), recogniser only."""
    name = "easyocr_kannada_g2"

    def __init__(self, model_dir):
        import easyocr
        self.r = easyocr.Reader(["kn", "en"], gpu=False, detector=False,
                                model_storage_directory=model_dir, download_enabled=False,
                                verbose=False)
        self.size_mb = os.path.getsize(os.path.join(model_dir, "kannada.pth")) / 1e6

    def __call__(self, img):
        a = np.asarray(img.convert("RGB"))
        h, w = a.shape[:2]
        out = self.r.recognize(a, horizontal_list=[[0, w, 0, h]], free_list=[], detail=0)
        return " ".join(out).strip()


class ParseqKannada:
    """IndicPhotoOCR (IIT Jodhpur) PARSeq Kannada, 23.8M params.

    Loaded WITHOUT unpickling: weights via torch.load(weights_only=True),
    model built from the repo's own PARSeq class.
    """
    name = "indicphotoocr_parseq_kn"

    def __init__(self, ckpt, ipocr_repo):
        import torch
        sys.path.insert(0, ipocr_repo)
        from IndicPhotoOCR.utils.strhub.models.parseq.system import PARSeq
        from torchvision import transforms as T
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        hp = dict(ck["hyper_parameters"])
        self.model = PARSeq(**hp).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.tf = T.Compose([T.Resize(tuple(hp["img_size"]), T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(0.5, 0.5)])
        self.torch = torch
        n = sum(p.numel() for p in self.model.parameters())
        self.size_mb = n * 4 / 1e6  # fp32 weights only

    def __call__(self, img):
        with self.torch.no_grad():
            x = self.tf(img.convert("RGB")).unsqueeze(0)
            p = self.model(x).softmax(-1)
            preds, _ = self.model.tokenizer.decode(p)
            return self.model.charset_adapter(preds[0]).strip()
