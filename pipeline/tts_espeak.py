"""Offline Kannada speech with eSpeak NG (bundled by the espeakng-loader wheel).

Robotic but tiny (the library and all voice data are ~10 MB) and fully offline.
This is the fallback voice for the prototype. On the phone, the plan is the
phone's own offline Kannada voice through Android's TextToSpeech API.
"""
import ctypes, wave, array
import espeakng_loader

AUDIO_OUTPUT_SYNCHRONOUS = 2
espeakCHARS_UTF8 = 1
SAMPLE_RATE = 22050


_STATE = {}


def _init():
    """Load and initialise eSpeak NG once per process (re-initialising breaks it)."""
    if _STATE:
        return _STATE
    lib = ctypes.cdll.LoadLibrary(espeakng_loader.get_library_path())
    sr = lib.espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0,
                               espeakng_loader.get_data_path().encode(), 0)
    buf = array.array("h")
    CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)

    def cb(wav, n, events):
        if wav and n > 0:
            buf.extend(wav[:n])
        return 0

    cbf = CB(cb)  # keep a reference so it is not garbage-collected
    lib.espeak_SetSynthCallback(cbf)
    _STATE.update(lib=lib, sr=sr if sr > 0 else SAMPLE_RATE, buf=buf, cb=cbf)
    return _STATE


def synth_to_wav(text: str, path: str, voice: str = "kn", rate: int = 150) -> float:
    st = _init(); lib = st["lib"]; buf = st["buf"]
    del buf[:]
    lib.espeak_SetVoiceByName(voice.encode())
    lib.espeak_SetParameter(1, rate, 0)  # espeakRATE (words per minute)
    b = text.encode("utf-8")
    lib.espeak_Synth(ctypes.c_char_p(b), len(b) + 1, 0, 0, 0, espeakCHARS_UTF8, None, None)
    lib.espeak_Synchronize()
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(st["sr"])
        w.writeframes(buf.tobytes())
    return len(buf) / st["sr"]


def synth_segments_to_wav(segments, path: str, rate: int = 150, gap_s: float = 0.15) -> float:
    """segments: [(text, voice)], e.g. [("ಮೆಟ್ರೋ", "kn"), ("Metro", "en")]. One WAV, voices switched per piece."""
    st = _init(); lib = st["lib"]; buf = st["buf"]
    out = array.array("h")
    prev = None
    for text, voice in segments:
        if prev is not None and voice != prev:
            out.extend([0] * int(gap_s * st["sr"]))
        del buf[:]
        lib.espeak_SetVoiceByName(voice.encode())
        lib.espeak_SetParameter(1, rate, 0)
        b = text.encode("utf-8")
        lib.espeak_Synth(ctypes.c_char_p(b), len(b) + 1, 0, 0, 0, espeakCHARS_UTF8, None, None)
        lib.espeak_Synchronize()
        out.extend(buf); prev = voice
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(st["sr"])
        w.writeframes(out.tobytes())
    return len(out) / st["sr"]


if __name__ == "__main__":
    import sys
    print(synth_to_wav(sys.argv[1], sys.argv[2]))
