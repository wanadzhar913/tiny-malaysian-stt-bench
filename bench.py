"""Benchmark Scicom Tiny-Malaysian-STT (CTC, Transducer): FP32 vs dynamic INT8 on 1 CPU core.
usage: python bench.py            # prepare data (once), run all configs pinned to core 0, write results.json
Run configs: <model>_<variant>; variants: fp32 (reconstructed), dyn (ORT quantize_dynamic), shipped (authors' int8).
Prereq: python dl.py && python make_models.py
"""
import json, os, re, subprocess, sys, time, resource, io
import numpy as np

N = 100
PARQ = "data/ms_my_test.parquet"   # FLEURS ms_my test (google/fleurs, refs/convert/parquet)
CLIPS = "data/clips.npz"

def prep():
    if os.path.exists(CLIPS): return
    import pyarrow.parquet as pq, soundfile as sf
    t = pq.read_table(PARQ, columns=["audio", "transcription"]).slice(0, N).to_pylist()
    wavs, refs = [], []
    for r in t:
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        assert sr == 16000
        wavs.append(x); refs.append(r["transcription"])
    np.savez(CLIPS, wavs=np.array(wavs, dtype=object), refs=np.array(refs, dtype=object))

def norm(s):
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    s = s.replace("'", "")
    return " ".join(s.split())

def make_rec(name):
    import sherpa_onnx
    model, var = name.split("_")
    d = {"fp32": f"models/{model}_fp32", "dyn": f"models/{model}_dyn", "shipped": f"models/{model}", "dynenc": f"models/{model}_dynenc"}[var]
    sfx = "" if var == "fp32" else ".int8"
    tok = f"{d}/tokens.txt"
    if model == "CTC":
        return sherpa_onnx.OfflineRecognizer.from_zipformer_ctc(model=f"{d}/model{sfx}.onnx", tokens=tok,
            num_threads=1, sample_rate=16000, feature_dim=80)
    return sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{d}/encoder{sfx}.onnx",
        decoder=f"{d}/decoder{sfx}.onnx", joiner=f"{d}/joiner{sfx}.onnx", tokens=tok, num_threads=1,
        sample_rate=16000, feature_dim=80, decoding_method="greedy_search")

def size_mb(name):
    model, var = name.split("_")
    d = {"fp32": f"models/{model}_fp32", "dyn": f"models/{model}_dyn", "shipped": f"models/{model}", "dynenc": f"models/{model}_dynenc"}[var]
    return sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d) if f.endswith(".onnx")) / 1e6

def worker(name):
    import jiwer
    z = np.load(CLIPS, allow_pickle=True); wavs, refs = list(z["wavs"]), list(z["refs"])
    rec = make_rec(name)
    def dec(x):
        s = rec.create_stream(); s.accept_waveform(16000, x); rec.decode_stream(s); return s.result.text
    for x in wavs[:3]: dec(x)  # warm-up
    dur = sum(len(x) for x in wavs) / 16000
    passes, lats, hyps = [], [], None
    for p in range(2):
        h, L = [], []
        t0 = time.perf_counter()
        for x in wavs:
            a = time.perf_counter(); h.append(dec(x)); L.append(time.perf_counter() - a)
        passes.append(time.perf_counter() - t0); lats.append(L)
        if hyps is None: hyps = h
    tot = float(np.mean(passes)); L = np.concatenate(lats)
    wer = jiwer.wer([norm(r) for r in refs], [norm(h) for h in hyps])
    cer = jiwer.cer([norm(r) for r in refs], [norm(h) for h in hyps])
    out = dict(name=name, size_mb=round(size_mb(name), 1), audio_s=round(dur, 1), compute_s=round(tot, 2),
        rtf_audio_per_s=round(dur / tot, 1), lat_p50_ms=round(float(np.percentile(L, 50)) * 1e3, 1),
        lat_p95_ms=round(float(np.percentile(L, 95)) * 1e3, 1),
        peak_rss_mb=round(int(re.search(r"VmHWM:\s+(\d+)", open("/proc/self/status").read()).group(1)) / 1024),
        wer=round(100 * wer, 2), cer=round(100 * cer, 2), n=len(wavs), sample_hyp=hyps[0], sample_ref=refs[0])
    print("RESULT" + json.dumps(out))

def main():
    subprocess.run([sys.executable, __file__, '--prep'], check=True)
    names = [f"{m}_{v}" for m in ("CTC", "Transducer") for v in ("fp32", "dyn", "shipped")]
    names.insert(5, "Transducer_dynenc")
    res = []
    for n in names:
        p = subprocess.run(["taskset", "-c", "0", sys.executable, __file__, "--worker", n],
                           capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
        if not line: print(n, "FAILED", p.stderr[-800:]); continue
        r = json.loads(line[0][6:]); res.append(r); print(r)
    json.dump(res, open("results.json", "w"), indent=1)

if __name__ == "__main__":
    if sys.argv[1:2] == ["--prep"]: prep()
    elif len(sys.argv) > 2 and sys.argv[1] == "--worker": worker(sys.argv[2])
    else: main()
