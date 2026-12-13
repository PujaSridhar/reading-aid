"""One place for per-language settings.

block      first code point of the script's Unicode block (each block is 128 code points)
raqm       language tag for text shaping when rendering synthetic words
tess       Tesseract traineddata name (tessdata_fast)
easyocr    (EasyOCR language code, weights file) or None when EasyOCR has no model
parseq     IndicPhotoOCR (IIT Jodhpur) checkpoint name, <name>.ckpt. Hindi uses the
           Marathi checkpoint: same script, and it read our Hindi test set far better
           (99% vs 81% clean, 90% vs 75% hard; see results/RESULTS.md)
espeak     eSpeak NG voice
"""
LANGS = {
    "kn": dict(name="Kannada",   block=0x0C80, raqm="kn", tess="kan", easyocr=("kn", "kannada.pth"),    parseq="kannada",   espeak="kn"),
    "hi": dict(name="Hindi",     block=0x0900, raqm="hi", tess="hin", easyocr=("hi", "devanagari.pth"), parseq="marathi",     espeak="hi"),
    "mr": dict(name="Marathi",   block=0x0900, raqm="mr", tess="mar", easyocr=("mr", "devanagari.pth"), parseq="marathi",   espeak="mr"),
    "ta": dict(name="Tamil",     block=0x0B80, raqm="ta", tess="tam", easyocr=("ta", "tamil.pth"),      parseq="tamil",     espeak="ta"),
    "te": dict(name="Telugu",    block=0x0C00, raqm="te", tess="tel", easyocr=("te", "telugu.pth"),     parseq="telugu",    espeak="te"),
    "ml": dict(name="Malayalam", block=0x0D00, raqm="ml", tess="mal", easyocr=None,                     parseq="malayalam", espeak="ml"),
    "bn": dict(name="Bengali",   block=0x0980, raqm="bn", tess="ben", easyocr=("bn", "bengali.pth"),    parseq="bengali",   espeak="bn"),
}


def block_class(lang, lo, hi):
    b = LANGS[lang]["block"]
    return f"\\u{b + lo:04x}-\\u{b + hi:04x}"
