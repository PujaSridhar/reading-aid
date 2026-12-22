"""Turn the readers into ONNX files for the phone app, and check them against PyTorch.

python export/export_onnx.py --small_dir $SMALL2_DIR --out android/app/src/main/assets/models [--langs kn hi ...]

Writes, per reader (kannada, marathi, tamil, telugu, malayalam, bengali):
  rec_<reader>.onnx         small PARSeq, weights 8-bit (dynamic quantisation), about 7 MB
plus rec_english.onnx (English PARSeq-tiny), det.onnx (the PP-OCRv6 text finder that
rapidocr ships, copied as it is) and models.json, which holds each reader's characters
("vocab", entry 0 is the end-of-word mark) and PARSeq's charset adapter settings.

Each ONNX reader takes a 1x3x32x128 float image scaled to [-1, 1] and returns 1x26xC
probabilities, decoded greedily: stop at the first end-of-word mark; confidence is the
product of the chosen probabilities up to and including that mark (as PARSeq does).
"""
import argparse, glob, json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "bench")]


class Wrap(__import__("torch").nn.Module):
    """PARSeq inference with a fixed number of steps (no early stop), returning probabilities."""
    def __init__(self, system):
        super().__init__()
        self.model, self.tok = system.model, system.tokenizer

    def forward(self, x):
        """PARSeq's own forward (model.py) with two changes that ONNX Runtime needs: all 26
        steps always run, and no boolean mask is written to in place."""
        import torch
        m, tok = self.model, self.tok
        n = m.max_label_length + 1
        memory = m.encode(x)
        pos = m.pos_queries[:, :n].expand(x.shape[0], -1, -1)
        ones = torch.ones((n, n), dtype=torch.bool)
        tgt_mask = torch.triu(ones, 1)
        tgt_in = torch.full((x.shape[0], n), tok.pad_id, dtype=torch.long)
        tgt_in[:, 0] = tok.bos_id
        logits = []
        for i in range(n):
            j = i + 1
            out = m.decode(tgt_in[:, :j], memory, tgt_mask[:j, :j], tgt_query=pos[:, i:j],
                           tgt_query_mask=tgt_mask[i:j, :j])
            p_i = m.head(out)
            logits.append(p_i)
            if j < n:
                tgt_in[:, j] = p_i[:, 0].argmax(-1)
        logits = torch.cat(logits, dim=1)
        if m.refine_iters:
            qmask = tgt_mask & ~torch.triu(ones, 2)  # the 'cloze' mask: only the next position hidden
            bos = torch.full((x.shape[0], 1), tok.bos_id, dtype=torch.long)
            for _ in range(m.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
                pad = (tgt_in == tok.eos_id).int().cumsum(-1) > 0
                logits = m.head(m.decode(tgt_in, memory, tgt_mask, pad, pos, qmask[:, : tgt_in.shape[1]]))
        return logits.softmax(-1)


def vocab_of(system):
    t = system.tokenizer
    n = system.model.head.out_features
    return [t._itos[i] for i in range(n)]  # 0 = [E], then the characters


def adapter_of(system):
    """PARSeq's CharsetAdapter, written out: which characters it keeps and whether it changes case."""
    cs = system.hparams.charset_test if hasattr(system.hparams, "charset_test") else system.hparams["charset_test"]
    case = "lower" if cs == cs.lower() else ("upper" if cs == cs.upper() else "none")
    return {"charset_test": cs, "case": case}


def export_one(system, path, quant=True):
    import torch
    from onnxruntime.quantization import quantize_dynamic, QuantType
    w = Wrap(system).eval()
    x = torch.zeros(1, 3, 32, 128)
    tmp = path + ".fp32.onnx" if quant else path
    with torch.no_grad():
        torch.onnx.export(w, (x,), tmp, input_names=["image"], output_names=["probs"],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    if quant:
        # matrix products only: 8-bit convolutions (ConvInteger) are missing from older ONNX Runtimes
        quantize_dynamic(tmp, path, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
        os.remove(tmp)


def check(system, path, crops):
    """Same words from ONNX and PyTorch on some crops?"""
    import torch, onnxruntime as ort
    from PIL import Image
    from torchvision import transforms as T
    tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    voc = vocab_of(system)
    same = 0
    for f in crops:
        x = tf(Image.open(f).convert("RGB"))[None]
        with torch.no_grad():
            pt, _ = system.tokenizer.decode(system(x).softmax(-1))
        p = sess.run(None, {"image": x.numpy()})[0][0]
        ids = p.argmax(-1)
        out = ""
        for i in ids:
            if i == 0:
                break
            out += voc[i]
        same += out == pt[0]
    return same, len(crops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small_dir", required=True, help="folder with <reader>/student.pt + student.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", nargs="+", default=["kn", "hi", "mr", "ta", "te", "ml", "bn"])
    ap.add_argument("--ipocr_repo", default=os.environ.get("IPOCR_REPO", ""))
    ap.add_argument("--en_parseq", default=os.environ.get("EN_PARSEQ", ""))
    ap.add_argument("--check_crops", default=None, help="folder of crop images per language: <dir>/<lang>/*.png")
    ap.add_argument("--no_quant", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from langs import LANGS
    import recognisers as R
    os.makedirs(a.out, exist_ok=True)
    meta = {"image": [32, 128], "steps": 26, "readers": {}, "languages": {}}
    done = set()
    for lang in a.langs:
        reader = LANGS[lang]["parseq"]
        meta["languages"][lang] = {"reader": reader, "name": LANGS[lang]["name"], "block": LANGS[lang]["block"],
                                   "tts": lang}
        if reader in done:
            continue
        d = os.path.join(a.small_dir, reader)
        sm = R.ParseqSmall(d, a.ipocr_repo)
        path = os.path.join(a.out, f"rec_{reader}.onnx")
        export_one(sm.model, path, not a.no_quant)
        mb = os.path.getsize(path) / 1e6
        msg = f"{reader}: {mb:.1f} MB"
        if a.check_crops:
            crops = sorted(glob.glob(os.path.join(a.check_crops, lang, "*.png")))[:100]
            if crops:
                s, n = check(sm.model, path, crops)
                msg += f", same word as PyTorch on {s}/{n} crops"
        print(msg, flush=True)
        meta["readers"][reader] = {"file": f"rec_{reader}.onnx", "vocab": vocab_of(sm.model), "mb": round(mb, 1),
                                   **adapter_of(sm.model)}
        done.add(reader)
    if a.en_parseq:
        en = R.ParseqEnglish(a.en_parseq, a.ipocr_repo)
        path = os.path.join(a.out, "rec_english.onnx")
        export_one(en.model, path, not a.no_quant)
        meta["readers"]["english"] = {"file": "rec_english.onnx", "vocab": vocab_of(en.model),
                                      "mb": round(os.path.getsize(path) / 1e6, 1), **adapter_of(en.model)}
        print(f"english: {meta['readers']['english']['mb']} MB", flush=True)
    import rapidocr
    det = glob.glob(os.path.join(os.path.dirname(rapidocr.__file__), "models", "PP-OCRv6_det_small.onnx"))
    if det:
        shutil.copy(det[0], os.path.join(a.out, "det.onnx"))
        meta["detector"] = {"file": "det.onnx", "mb": round(os.path.getsize(det[0]) / 1e6, 1)}
    json.dump(meta, open(os.path.join(a.out, "models.json"), "w"), ensure_ascii=False, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
