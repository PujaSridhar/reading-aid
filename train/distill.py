"""Train a small reader (PARSeq-tiny, 6M parameters) for one Indian language by copying
a big one (IndicPhotoOCR PARSeq, 24M parameters).

    python train/distill.py --lang kn --out runs/kn [--steps 60000] [--real_crops DIR]

What it learns from, mixed in every batch:
  - words rendered on the fly with the language's fonts and damaged like street photos
    (blur, glare, low light, perspective, JPEG, medicine-strip foil), from a word list
    (train/words.py writes one from Wikipedia; test words are always left out)
  - random syllable strings, so rare letter combinations are seen too
  - optional real word crops with no labels (train/make_crops.py): the big reader's
    answer is the label, used only when it is confident

Loss = PARSeq's own training loss on the label + `--kd` x KL divergence to the big
reader's per-letter probabilities (temperature `--T`). The small reader starts from the
English PARSeq-tiny weights where shapes match (the image encoder and the decoder layer),
which saves most of the training an image encoder needs.

Writes to --out: student.pt (plain weights, fp32), student.json (settings and letters),
last.pt (to resume: submitting the same job again continues), log.jsonl, and
summary.json with accuracy against the big reader on the synthetic test set.
"""
import argparse, glob, json, math, os, random, sys, time

# Each data worker is its own process. Without these limits OpenCV and the maths
# libraries start one thread per core in every worker (128+ on a cluster node), and
# the node's thread limit kills the workers ("Can't spawn new thread").
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(REPO, "bench"))
from langs import LANGS  # noqa: E402

TINY = dict(embed_dim=192, enc_num_heads=3, enc_mlp_ratio=4, enc_depth=12, dec_num_heads=6,
            dec_mlp_ratio=4, dec_depth=1)


# ---------------------------------------------------------------- data
def test_words(lang):
    """Words in the synthetic test set (data/<lang>_phrases.txt, _extra_words.txt): never trained on."""
    out = set()
    for f in (f"{lang}_phrases.txt", f"{lang}_extra_words.txt"):
        p = os.path.join(REPO, "data", f)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                out.add(line.strip()); out.update(line.split())
    return out


def random_syllables(lang, rng, charset):
    """A made-up word: 1-4 syllables of consonant (+ virama + consonant) (+ vowel sign) (+ anusvara)."""
    import unicodedata
    b = LANGS[lang]["block"]
    ok = lambda c, lo, hi: b + lo <= ord(c) <= b + hi and unicodedata.name(c, "")  # skip unassigned code points
    cons = [c for c in charset if ok(c, 0x15, 0x39)]
    signs = [c for c in charset if ok(c, 0x3e, 0x4c)]
    vowels = [c for c in charset if ok(c, 0x05, 0x14)]
    virama, anus = chr(b + 0x4d), chr(b + 0x02)
    w = rng.choice(vowels) if vowels and rng.random() < 0.2 else ""
    for _ in range(rng.randint(1, 4)):
        s = rng.choice(cons)
        if rng.random() < 0.2 and virama in charset:
            s += virama + rng.choice(cons)
        if signs and rng.random() < 0.6:
            s += rng.choice(signs)
        if anus in charset and rng.random() < 0.1:
            s += anus
        w += s
    return w


def number_word(lang, rng, charset):
    b = LANGS[lang]["block"]
    native = [chr(b + 0x66 + i) for i in range(10)]
    digits = native if (native[0] in charset and rng.random() < 0.5) else list("0123456789")
    digits = [d for d in digits if d in charset] or list("0")
    return "".join(rng.choice(digits) for _ in range(rng.randint(1, 6)))


class Synth:
    """Endless stream of (PIL image, label). Safe to use in DataLoader workers."""
    def __init__(self, lang, fonts, words, charset, real_crops=None, real_frac=0.0, seed=0,
                 hard_frac=0.55, bg_photos=(), bg_frac=0.0, real_skip=()):
        self.lang, self.fonts, self.words, self.charset = lang, fonts, words, set(charset)
        self.charset_str = charset
        skip = set(real_skip)
        self.real = [f for f in sorted(glob.glob(os.path.join(real_crops, "*.png"))) if f not in skip] if real_crops else []
        self.real_frac = real_frac if self.real else 0.0
        self.seed, self.hard_frac = seed, hard_frac
        self.bg_photos, self.bg_frac = list(bg_photos), (bg_frac if bg_photos else 0.0)
        self._bg = {}

    def bg_patch(self, w, h, rng):
        """A random w x h patch of a real street photo (photos shrunk to 384 px and kept in memory)."""
        f = rng.choice(self.bg_photos)
        if f not in self._bg:
            if len(self._bg) >= 1000:
                self._bg.pop(next(iter(self._bg)))
            im = Image.open(f).convert("RGB"); im.thumbnail((384, 384))
            self._bg[f] = im
        im = self._bg[f]
        s = rng.uniform(0.6, 1.4)
        pw, ph = max(8, min(im.width, int(w * s))), max(8, min(im.height, int(h * s)))
        x, y = rng.randint(0, im.width - pw), rng.randint(0, im.height - ph)
        return im.crop((x, y, x + pw, y + ph)).resize((w, h))

    def on_photo(self, w, font, size, rng):
        """Text drawn straight onto a piece of a real photo, in a colour that stands out from it."""
        import make_synth as MS
        mask = np.array(MS.render(w, font, size, (255, 255, 255), (0, 0, 0), rng).convert("L"),
                        dtype=np.float32)[:, :, None] / 255.0
        h_, w_ = mask.shape[:2]
        from PIL import ImageFilter
        bg = np.array(self.bg_patch(w_, h_, rng).filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 4))),
                      dtype=np.float32)  # soft, so text in the photo can't be read as part of the word
        bg = bg.mean() + (bg - bg.mean()) * 0.5
        if rng.random() < 0.6:  # plain paint behind the letters, as on most boards
            bg = bg * 0.35 + np.array(rng.choice([(250, 250, 245), (20, 60, 140), (20, 110, 60), (240, 200, 30),
                                                  (170, 30, 30), (15, 15, 15)]), np.float32) * 0.65
        lum = bg.mean()
        fg = np.array([rng.randint(0, 60)] * 3 if lum > 128 else [rng.randint(200, 255)] * 3, np.float32)
        if rng.random() < 0.3:
            c = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
            fg = c if abs(c.mean() - lum) > 90 else fg  # any colour, if it still stands out
        return Image.fromarray(np.clip(bg * (1 - mask) + fg * mask, 0, 255).astype(np.uint8))

    def label(self, rng):
        r = rng.random()
        if r < 0.75 and self.words:
            w = rng.choice(self.words)
        elif r < 0.92:
            w = random_syllables(self.lang, rng, self.charset_str)
        else:
            w = number_word(self.lang, rng, self.charset_str)
        return w

    def render(self, w, rng, nrng):
        import make_synth as MS
        MS.LANG = LANGS[self.lang]["raqm"]

        class R:  # the helper interface make_synth expects
            uniform = staticmethod(rng.uniform); random = staticmethod(rng.random)
            choice = staticmethod(rng.choice); normal = staticmethod(nrng.normal)

        hard = rng.random() < self.hard_frac
        kind = rng.choice(["glare", "dark", "foil", None, None, None, None, None]) if hard else None
        fg, bg = MS.colours(rng, hard)
        if rng.random() < 0.15:  # light text on dark, any colour
            fg, bg = bg, fg
        if kind == "foil":
            fg, bg = (rng.randint(40, 90),) * 3, (190, 190, 190)
        size = rng.randint(22, 34) if kind == "foil" else rng.randint(24, 64)
        if kind != "foil" and self.bg_frac and rng.random() < self.bg_frac:
            img = self.on_photo(w, rng.choice(self.fonts), size, rng)
            kind = None if kind == "dark" else kind  # dark paint on a dark photo is unreadable
        else:
            img = MS.render(w, rng.choice(self.fonts), size, fg, bg, rng)
        if kind == "foil":
            t = np.array(img).astype(np.float32); mask = t.mean(2, keepdims=True) < 150
            img = Image.fromarray(np.where(mask, t, MS.foil(t.shape[1], t.shape[0], rng)).astype(np.uint8))
        img = MS.degrade(img, R, hard)
        if kind in ("glare", "dark"):
            img = MS.make_hard(img, R, kind)
        # the text finder's boxes are tighter than the render's margins
        w0, h0 = img.size
        cx = int(w0 * rng.uniform(0.0, 0.12)); cy = int(h0 * rng.uniform(0.0, 0.18))
        return img.crop((cx, cy, w0 - cx, h0 - cy))

    def __iter__(self):
        import torch
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = random.Random(self.seed * 1000 + wid + int(time.time()))
        nrng = np.random.default_rng(rng.randrange(1 << 30))
        while True:
            if self.real_frac and rng.random() < self.real_frac:
                yield Image.open(rng.choice(self.real)).convert("RGB"), ""   # label comes from the big reader
                continue
            w = self.label(rng)
            if not w or len(w) > 25 or not set(w) <= self.charset:
                continue
            try:
                yield self.render(w, rng, nrng), w
            except Exception:
                continue


def one_thread(_=None):
    """Keep a data worker (or the main process) to one OpenCV thread and one torch thread."""
    import cv2, torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class Stream(__import__("torch").utils.data.IterableDataset):
    def __init__(self, synth, tf):
        self.synth, self.tf = synth, tf

    def __iter__(self):
        for img, lab in self.synth:
            yield self.tf(img), lab


def load_words(paths, lang, charset):
    paths = [p for p in paths if p and os.path.exists(p)]
    if not paths:
        print("no word list found; training on made-up syllables and numbers only")
        return []
    bad = set().union(*(test_words(l) for l in LANGS if LANGS[l]["block"] == LANGS[lang]["block"]))
    cs = set(charset)
    words = [w.strip() for p in paths for w in open(p, encoding="utf-8")]
    words = [w for w in words if w and w not in bad and len(w) <= 25 and set(w) <= cs]
    print(f"{len(words)} training words from {', '.join(paths)} ({len(bad)} test words left out)")
    return words


# ---------------------------------------------------------------- models
def build_student(teacher_hp, en_weights=None):
    import torch
    from IndicPhotoOCR.utils.strhub.models.parseq.system import PARSeq
    hp = dict(teacher_hp); hp.update(TINY)
    hp.pop("name", None)
    st = PARSeq(**hp)
    if en_weights:
        sd = torch.load(en_weights, map_location="cpu", weights_only=True)
        own = st.model.state_dict()
        same = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(same); st.model.load_state_dict(own)
        print(f"started from English PARSeq-tiny: {len(same)}/{len(own)} tensors copied "
              f"(the letter embedding and output layer are new)")
    return st, hp


def plm_loss(sys_, memory, tgt):
    """PARSeq's permutation training loss (system.training_step without Lightning).
    Also returns the decoder logits for the left-to-right order, used for distillation."""
    import torch.nn.functional as F
    tgt_perms = sys_.gen_tgt_perms(tgt)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    pad = (tgt_in == sys_.pad_id) | (tgt_in == sys_.eos_id)
    loss, numel, n, fwd = 0, 0, (tgt_out != sys_.pad_id).sum().item(), None
    for i, perm in enumerate(tgt_perms):
        tmask, qmask = sys_.generate_attn_masks(perm)
        logits = sys_.model.head(sys_.model.decode(tgt_in, memory, tmask, pad, tgt_query_mask=qmask))
        if i == 0:
            fwd = logits
        loss = loss + n * F.cross_entropy(logits.flatten(end_dim=1), tgt_out.flatten(), ignore_index=sys_.pad_id)
        numel += n
        if i == 1:
            tgt_out = tgt_out.masked_fill(tgt_out == sys_.eos_id, sys_.pad_id)
            n = (tgt_out != sys_.pad_id).sum().item()
    return loss / numel, fwd


def teacher_fwd_logits(teacher, memory, tgt):
    """Teacher's per-letter logits for the same labels, left-to-right with teacher forcing."""
    tgt_in = tgt[:, :-1]
    pad = (tgt_in == teacher.pad_id) | (tgt_in == teacher.eos_id)
    perm = teacher.gen_tgt_perms(tgt)[0]
    tmask, qmask = teacher.generate_attn_masks(perm)
    return teacher.model.head(teacher.model.decode(tgt_in, memory, tmask, pad, tgt_query_mask=qmask))


def read(sys_, x):
    p = sys_(x).softmax(-1)
    preds, probs = sys_.tokenizer.decode(p)
    return preds, [float(q.prod()) for q in probs]


# ---------------------------------------------------------------- eval
def synth_val(lang, tf, dirs):
    """The synthetic test set (bench/make_synth.py output) as tensors, if it exists."""
    xs, ys = [], []
    for d in dirs:
        lab = os.path.join(d, "labels.json")
        if not os.path.exists(lab):
            continue
        for fn, v in json.load(open(lab, encoding="utf-8")).items():
            xs.append(tf(Image.open(os.path.join(d, fn)).convert("RGB"))); ys.append(v["text"])
    return xs, ys


def accuracy(sys_, xs, ys, dev, bs=256):
    import torch
    sys_.eval(); right = 0
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            preds, _ = read(sys_, torch.stack(xs[i:i + bs]).to(dev))
            right += sum(p.strip() == y.strip() for p, y in zip(preds, ys[i:i + bs]))
    return right / max(1, len(xs))


def int8_size_mb(sys_):
    import io, torch
    names = {n for n, m in sys_.model.named_modules() if type(m) is torch.nn.Linear and n != "head"}
    q = torch.ao.quantization.quantize_dynamic(sys_.model.cpu(), names, dtype=torch.qint8)  # as bench ParseqSmall
    buf = io.BytesIO(); torch.save(q.state_dict(), buf)
    return len(buf.getvalue()) / 1e6


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=list(LANGS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--parseq_dir", default=os.environ.get("PARSEQ_DIR", ""))
    ap.add_argument("--ipocr_repo", default=os.environ.get("IPOCR_REPO", ""))
    ap.add_argument("--en_weights", default=os.environ.get("EN_PARSEQ", ""))
    ap.add_argument("--fonts", default=None, help="font folder (default third_party/fonts/<lang>)")
    ap.add_argument("--words", action="append", default=None,
                    help="word list, can repeat (default data/words/<lang>.txt; Marathi and Hindi share a reader, so give both)")
    ap.add_argument("--real_crops", default=None, help="folder of unlabelled real word crops (*.png)")
    ap.add_argument("--real_frac", type=float, default=0.15)
    ap.add_argument("--real_min_conf", type=float, default=0.8)
    ap.add_argument("--val", action="append", default=None, help="labelled crop folders for checking (default data/synth/<lang>/{clean,street,hard})")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--init", default=None, help="start from these small-reader weights (student.pt of an earlier run)")
    ap.add_argument("--hard_frac", type=float, default=0.55, help="share of practice words that get blur, low resolution, glare")
    ap.add_argument("--bg_photos", default=None, help="folder of real street photos to draw words onto")
    ap.add_argument("--bg_exclude", action="append", default=[], help="label TSVs whose photos stay out (test photos)")
    ap.add_argument("--bg_frac", type=float, default=0.0, help="share of practice words drawn onto real photos")
    ap.add_argument("--real_val", type=int, default=0,
                    help="hold out this many real crops, read by the big reader, to pick the best save by real crops")
    a = ap.parse_args()

    import torch, torch.nn.functional as F
    from torchvision import transforms as T
    sys.path.insert(0, a.ipocr_repo)
    import recognisers as Rz
    torch.manual_seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(4 if dev.type == "cuda" else max(1, min(8, len(os.sched_getaffinity(0)))))
    os.makedirs(a.out, exist_ok=True)
    fonts_dir = a.fonts or os.path.join(REPO, "third_party", "fonts", a.lang)
    fonts = sorted(f for f in glob.glob(os.path.join(fonts_dir, "**", "*.ttf"), recursive=True) if "Italic" not in f)
    assert fonts, f"no fonts in {fonts_dir}: run setup_models.sh {a.lang}"

    teacher = Rz.Parseq(os.path.join(a.parseq_dir, LANGS[a.lang]["parseq"] + ".ckpt"), a.ipocr_repo)
    thp = dict(teacher.model.hparams)
    tsys = teacher.model.to(dev).eval()
    for p in tsys.parameters():
        p.requires_grad_(False)
    charset = thp["charset_train"]
    student, shp = build_student(thp, None if a.init else (a.en_weights or None))
    if a.init:
        student.model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
        print(f"started from {a.init}", flush=True)
    student.to(dev)
    cfg = dict(shp); cfg.update(lang=a.lang, teacher=LANGS[a.lang]["parseq"], steps=a.steps, kd=a.kd, T=a.T)
    json.dump(cfg, open(os.path.join(a.out, "student.json"), "w"), ensure_ascii=False, indent=1)  # early, so a save can be scored
    print(f"big reader {sum(p.numel() for p in tsys.parameters()) / 1e6:.1f}M parameters, "
          f"small {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M", flush=True)

    tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])
    words = load_words(a.words or [os.path.join(REPO, "data", "words", f"{a.lang}.txt")], a.lang, charset)
    real = a.real_crops if a.real_crops and os.path.isdir(a.real_crops) else None
    held = []
    if real and a.real_val:
        pool = sorted(glob.glob(os.path.join(real, "*.png")))
        held = random.Random(1234).sample(pool, min(a.real_val, len(pool) // 4))
    bg = []
    if a.bg_photos and os.path.isdir(a.bg_photos):
        skip = set()
        for t in a.bg_exclude:
            skip |= {ln.split("\t")[0] for ln in open(t, encoding="utf-8") if ln.strip() and not ln.startswith("#")}
        bg = sorted(f for f in glob.glob(os.path.join(a.bg_photos, "*")) if os.path.basename(f) not in skip
                    and f.lower().endswith((".jpg", ".jpeg", ".png")))
        print(f"{len(bg)} street photos for backgrounds ({len(skip)} test photos left out)", flush=True)
    ds = Stream(Synth(a.lang, fonts, words, charset, real, a.real_frac, a.seed, a.hard_frac, bg, a.bg_frac, held), tf)
    nw = a.workers if a.workers is not None else max(1, len(os.sched_getaffinity(0)) - 1)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=nw,
                                     prefetch_factor=4 if nw else None, worker_init_fn=one_thread)
    vdirs = a.val or [os.path.join(REPO, "data", "synth", a.lang, s) for s in ("clean", "street", "hard")]
    vx, vy = synth_val(a.lang, tf, vdirs)
    print(f"{nw} data workers; {len(vx)} labelled test crops for checking", flush=True)

    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.075,
                                                cycle_momentum=False)
    step, best = 0, -1.0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=True)
        student.model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best = int(ck["step"]), float(ck["best"])
        print(f"resumed at step {step}", flush=True)

    teacher_acc = accuracy(tsys, vx, vy, dev) if vx else None
    if teacher_acc is not None:
        print(f"big reader on the test crops: {teacher_acc:.3f}", flush=True)
    rx, ry = [], []
    if held:  # real crops the big reader is sure of: the small one should read them the same way
        xs = [tf(Image.open(f).convert("RGB")) for f in held]
        with torch.no_grad():
            for i in range(0, len(xs), 256):
                preds, confs = read(tsys, torch.stack(xs[i:i + 256]).to(dev))
                for x, p, c in zip(xs[i:i + 256], preds, confs):
                    if c >= 0.9 and 0 < len(p) <= 25:
                        rx.append(x); ry.append(p)
        print(f"{len(rx)} held-out real crops the big reader is sure of, for checking", flush=True)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu", enabled=False)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0, seen, it, crashes = time.time(), 0, iter(dl), 0
    student.train()
    while step < a.steps:
        try:
            x, labels = next(it)
        except RuntimeError as e:  # a data worker died: start fresh workers, give up after 20
            crashes += 1
            if crashes > 20 or "DataLoader worker" not in str(e):
                raise
            print(f"data worker stopped ({e}); restarting workers ({crashes}/20)", flush=True)
            it = iter(dl)
            continue
        x = x.to(dev, non_blocking=True); labels = list(labels)
        with torch.no_grad(), torch.autocast(**amp):
            tmem = tsys.model.encode(x)
            if any(not l for l in labels):  # unlabelled real crops: the big reader's answer, if sure
                idx = [i for i, l in enumerate(labels) if not l]
                preds, confs = read(tsys, x[idx])
                for i, p, c in zip(idx, preds, confs):
                    labels[i] = p if (c >= a.real_min_conf and 0 < len(p) <= 25) else None
        keep = [i for i, l in enumerate(labels) if l]
        if len(keep) < 2:
            continue
        x, tmem, labels = x[keep], tmem[keep], [labels[i] for i in keep]
        tgt = student.tokenizer.encode(labels, dev)
        with torch.autocast(**amp):
            loss_ce, s_logits = plm_loss(student, student.model.encode(x), tgt)
            with torch.no_grad():
                t_logits = teacher_fwd_logits(tsys, tmem, tgt)
            m = (tgt[:, 1:] != student.pad_id).unsqueeze(-1)
            kl = F.kl_div(F.log_softmax(s_logits.float() / a.T, -1), F.log_softmax(t_logits.float() / a.T, -1),
                          log_target=True, reduction="none")
            loss_kd = (kl * m).sum() / m.sum() * a.T ** 2
            loss = loss_ce + a.kd * loss_kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 20.0)
        opt.step(); sched.step(); step += 1; seen += len(keep)
        if step % 100 == 0:
            r = dict(step=step, loss=round(loss.item(), 4), ce=round(loss_ce.item(), 4), kd=round(loss_kd.item(), 4),
                     lr=sched.get_last_lr()[0], img_per_s=round(seen / (time.time() - t0)))
            log.write(json.dumps(r) + "\n"); log.flush()
            if step % 500 == 0:
                print(r, flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            acc = accuracy(student, vx, vy, dev) if vx else 0.0
            ragree = accuracy(student, rx, ry, dev) if rx else None
            student.train()
            msg = dict(step=step, test_acc=round(acc, 4), big_reader=teacher_acc)
            if ragree is not None:
                msg["real_agree"] = round(ragree, 4)
            print(msg, flush=True); log.write(json.dumps(msg) + "\n"); log.flush()
            score = acc if ragree is None else (acc + ragree) / 2  # with real crops, they count half
            if score >= best:
                best = score
                torch.save(student.model.state_dict(), os.path.join(a.out, "student.pt"))
            torch.save(dict(model=student.model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, best=best), last + ".tmp")
            os.replace(last + ".tmp", last)

    cfg = {k: v for k, v in shp.items()}
    cfg.update(lang=a.lang, teacher=LANGS[a.lang]["parseq"], steps=a.steps, kd=a.kd, T=a.T)
    json.dump(cfg, open(os.path.join(a.out, "student.json"), "w"), ensure_ascii=False, indent=1)
    student.model.load_state_dict(torch.load(os.path.join(a.out, "student.pt"), map_location="cpu", weights_only=True))
    student.to(dev)
    acc_s = accuracy(student, vx, vy, dev) if vx else 0.0
    real_s = round(accuracy(student, rx, ry, dev), 4) if rx else None
    student.cpu()
    summary = dict(lang=a.lang, steps=step, test_acc_small=round(acc_s, 4), test_acc_big=teacher_acc,
                   real_agree_small=real_s, real_check_crops=len(rx),
                   test_crops=len(vx), size_mb_fp32=round(os.path.getsize(os.path.join(a.out, "student.pt")) / 1e6, 1),
                   size_mb_int8=round(int8_size_mb(student), 1), hours=round((time.time() - t0) / 3600, 2))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
