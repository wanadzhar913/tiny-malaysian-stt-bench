"""Benchmark Scicom Tiny-Malaysian-STT (CTC, Transducer): FP32 vs dynamic INT8 on 1 CPU core.
usage: uv run python bench.py     # prepare data (once), run all configs pinned to core 0, write results.json
Run configs: <model>_<variant>; variants: fp32 (reconstructed), dyn (ORT quantize_dynamic), shipped (authors' int8).
Data: all of Revolab/ASR-Benchmark-Public (820 clips) and the full knoveleng/fleurs-malay test split (749 clips).
Scoring: Revolab by the benchmark's rule, FLEURS by Scicom's rule for other sets (see norm and norm_scicom).
Prereq: both parquet files in data/ (see README), then dl.py and make_models.py
"""

import io
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

SR = 16000
DATASETS = {
    "revolab": "data/revolab_public.parquet",
    "fleurs": "data/fleurs_malay_test.parquet",
}


def prep():
    """Decode each parquet once into raw float32 audio plus a JSON index, so workers can read one clip at a time."""
    import pyarrow.parquet as pq
    import soundfile as sf

    for ds, parquet in DATASETS.items():
        if os.path.exists(f"data/{ds}.json"):
            continue
        rows = pq.read_table(parquet).to_pylist()
        index, offset = [], 0
        with open(f"data/{ds}.f32", "wb") as f:
            for r in rows:
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                assert sr == SR and x.ndim == 1
                f.write(x.tobytes())
                refs = [r["text"]]
                if r.get("normalized_text", r["text"]) != r["text"]:
                    refs.append(r["normalized_text"])
                index.append(
                    {
                        "offset": offset,
                        "samples": len(x),
                        "refs": refs,
                        "variants": json.loads(r.get("canonical") or "{}"),
                        "category": r.get("category"),
                    }
                )
                offset += len(x)
        with open(f"data/{ds}.json", "w") as f:
            json.dump(index, f, ensure_ascii=False)


def norm(s):
    """Revolab: lowercase, no punctuation; the benchmark's own rule (nearer reference, variants) is in score()."""
    s = re.sub(r"\[[^\]]*\]", " ", s)  # non-speech tags such as [laugh]
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    s = s.replace("'", "")
    return " ".join(s.split())


# Filler respellings arXiv:2612.02114 gives as examples (sec. 3.3, step 1, and Table 2); its full list is not published.
FILLERS = [
    (r"\bla{2,}\b", "la"),
    (r"\bok+a+y+\b", "ok"),
    (r"\bh+m+\b|\bh?e+r+m+\b", "herm"),
    (r"\byeah\b", "ya"),
]


def norm_scicom(s):
    """FLEURS, scored as Scicom score sets outside the benchmark (arXiv:2612.02114, sec. 6): step 1 of their
    normalization on reference and output (bracketed spans removed with their content, fillers respelled),
    then lowercase, strip punctuation and join digit groups."""
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}", " ", s)
    for pat, rep in FILLERS:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    return re.sub(r"(?<=\d) (?=\d)", "", norm(s))  # 1 000 000 -> 1000000


NORMS = {"revolab": norm, "fleurs": norm_scicom}


def align(ref, hyp, variants):
    """Word edit distance where a listed spelling variant of a reference word counts as that word.
    Returns (errors, hyp with matched variants respelled as in the reference)."""
    ok = [{w, *variants.get(w, [])} for w in ref]
    D = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    D[:, 0], D[0, :] = np.arange(len(ref) + 1), np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            D[i, j] = min(
                D[i - 1, j - 1] + (hyp[j - 1] not in ok[i - 1]),
                D[i - 1, j] + 1,
                D[i, j - 1] + 1,
            )
    out, i, j = list(hyp), len(ref), len(hyp)
    while i and j:
        miss = hyp[j - 1] not in ok[i - 1]
        if D[i, j] == D[i - 1, j - 1] + miss:
            if not miss:
                out[j - 1] = ref[i - 1]
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(D[-1, -1]), out


def score(index, hyps, norm_fn):
    """Corpus WER/CER, each clip against the nearer of its references (the Revolab rule in arXiv:2612.02114)."""
    import jiwer

    errs = words = 0
    R, H = [], []
    for clip, h in zip(index, hyps, strict=True):
        hyp, best = norm_fn(h).split(), None
        for r in clip["refs"]:
            ref = norm_fn(r).split()
            e, out = align(ref, hyp, clip["variants"])
            if best is None or e / len(ref) < best[0] / len(best[1]):
                best = (e, ref, out)
        errs += best[0]
        words += len(best[1])
        R.append(" ".join(best[1]))
        H.append(" ".join(best[2]))
    return 100 * errs / words, 100 * jiwer.cer(R, H)


def model_dir(name):
    model, var = name.split("_")
    return f"models/{model}" if var == "shipped" else f"models/{model}_{var}"


def make_rec(name):
    import sherpa_onnx

    d, sfx = model_dir(name), "" if name.endswith("_fp32") else ".int8"
    common = {
        "tokens": f"{d}/tokens.txt",
        "num_threads": 1,
        "sample_rate": SR,
        "feature_dim": 80,
    }
    if name.startswith("CTC"):
        return sherpa_onnx.OfflineRecognizer.from_zipformer_ctc(
            model=f"{d}/model{sfx}.onnx", **common
        )
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{d}/encoder{sfx}.onnx",
        decoder=f"{d}/decoder{sfx}.onnx",
        joiner=f"{d}/joiner{sfx}.onnx",
        decoding_method="greedy_search",
        **common,
    )


def size_mb(name):
    d = model_dir(name)
    return (
        sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d) if f.endswith(".onnx"))
        / 1e6
    )


def peak_rss_mb():
    with open("/proc/self/status") as f:
        return round(int(re.search(r"VmHWM:\s+(\d+)", f.read()).group(1)) / 1024)


def worker(ds, name):
    with open(f"data/{ds}.json") as f:
        index = json.load(f)
    rec = make_rec(name)

    def load(c):
        return np.fromfile(
            f"data/{ds}.f32",
            dtype=np.float32,
            count=c["samples"],
            offset=4 * c["offset"],
        )

    def dec(x):
        s = rec.create_stream()
        s.accept_waveform(SR, x)
        rec.decode_stream(s)
        return s.result.text

    for c in index[:3]:
        dec(load(c))  # warm-up
    dur = sum(c["samples"] for c in index) / SR
    lats, hyps = [], None
    for _ in range(2):
        h, lat = [], []
        for c in index:
            x = load(c)  # outside the timer
            a = time.perf_counter()
            h.append(dec(x))
            lat.append(time.perf_counter() - a)
        lats.append(lat)
        hyps = hyps or h
    rss = peak_rss_mb()  # before scoring, so it covers the runtime and the model only
    passes = [sum(lat) for lat in lats]
    tot, L = float(np.mean(passes)), np.concatenate(lats)
    os.makedirs("data/hyps", exist_ok=True)
    with open(f"data/hyps/{ds}_{name}.json", "w") as f:
        json.dump({"hyps": hyps, "lats": lats}, f, ensure_ascii=False)
    wer, cer = score(index, hyps, NORMS[ds])
    out = {
        "dataset": ds,
        "name": name,
        "size_mb": round(size_mb(name), 1),
        "audio_s": round(dur, 1),
        "compute_s": round(tot, 2),
        "pass_s": [round(p, 2) for p in passes],
        "rtf_audio_per_s": round(dur / tot, 1),
        "lat_p50_ms": round(float(np.percentile(L, 50)) * 1e3, 1),
        "lat_p95_ms": round(float(np.percentile(L, 95)) * 1e3, 1),
        "peak_rss_mb": rss,
        "wer": round(wer, 2),
        "cer": round(cer, 2),
        "n": len(index),
        "sample_hyp": hyps[0],
        "sample_ref": index[0]["refs"][0],
    }
    print("RESULT" + json.dumps(out))


def main():
    subprocess.run([sys.executable, __file__, "--prep"], check=True)
    names = [
        f"{m}_{v}" for m in ("CTC", "Transducer") for v in ("fp32", "dyn", "shipped")
    ]
    names.insert(5, "Transducer_dynenc")
    res, failed = [], []
    for ds in DATASETS:
        for n in names:
            p = subprocess.run(
                ["taskset", "-c", "0", sys.executable, __file__, "--worker", ds, n],
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            line = next(
                (ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")), None
            )
            if line is None:
                failed.append(f"{ds}/{n}")
                print(ds, n, "FAILED", p.returncode, p.stderr[-800:], flush=True)
                continue
            r = json.loads(line[6:])
            res.append(r)
            print(r, flush=True)
            with open("results.json", "w") as f:
                json.dump(res, f, indent=1, ensure_ascii=False)
    if failed:
        sys.exit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--prep"]:
        prep()
    elif len(sys.argv) > 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
