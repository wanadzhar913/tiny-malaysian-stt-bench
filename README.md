# Tiny Malaysian STT benchmark: FP32 vs dynamic INT8 on 1 CPU core

CPU benchmark of [Scicom's tiny Malaysian speech-to-text models](https://huggingface.co/collections/Scicom-intl/tiny) (CTC and transducer, both released as INT8 ONNX under 50 MB), comparing FP32, dynamic INT8 quantization, and the INT8 files as shipped.

- Models: [Scicom-intl tiny collection](https://huggingface.co/collections/Scicom-intl/tiny) (`Scicom-intl/Tiny-Malaysian-STT-CTC`, `Scicom-intl/Tiny-Malaysian-STT-Transducer`)
- Preprint: [arXiv:2612.02114](https://arxiv.org/abs/2612.02114)

## Setup

**Hardware/OS:** MSI Thin GF63 12VE laptop, Intel Core i5-12450H, 16 GB RAM, Ubuntu 22.04 via WSL2 on Windows.
**Pinning:** `taskset -c 0`, `num_threads=1`, `OMP_NUM_THREADS=1`, greedy decoding, one utterance at a time, 3 warm-up clips, mean of 2 timed passes.
**Data:**

- **Revolab** (the paper's main set): all 820 clips of [`Revolab/ASR-Benchmark-Public`](https://huggingface.co/datasets/Revolab/ASR-Benchmark-Public) (7549.1 s of audio, 12 categories). Scored as the paper describes: each clip against the nearer of its two references, with the benchmark's listed spelling variants counted as correct.
- **FLEURS Malay:** the full [`knoveleng/fleurs-malay`](https://huggingface.co/datasets/knoveleng/fleurs-malay) test split, 749 clips (8150.4 s of audio). These are the same recordings, in the same order, as `google/fleurs` `ms_my`.

Both use human references. Revolab is lowercased and stripped of punctuation before the benchmark's rule above is applied. FLEURS is scored the way the paper scores test sets outside the benchmark: anything in brackets is removed, words included, from both the reference and the output; the fillers the paper lists are respelled (`laa` -> `la`, `hmm`/`erm` -> `herm`, `okayyy` -> `ok`, `yeah` -> `ya`); then the text is lowercased, punctuation is removed and digit groups are joined (`1 000` -> `1000`).

## Results

### Revolab (820 clips)

| model | precision | size MB | audio-s / s | p50 latency ms | p95 ms | peak RSS MB | WER % | CER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTC | FP32 (reconstructed*) | 149.7 | 38.3 | 200.4 | 552.9 | 761 | 13.64 | 5.39 |
| CTC | dynamic INT8 (ORT quantize_dynamic) | 42.1 | 49.1 | 150.7 | 453.2 | 662 | 13.79 | 5.38 |
| CTC | INT8 as shipped by Scicom | 42.1 | 49.5 | 148.4 | 445.7 | 660 | 13.79 | 5.38 |
| Transducer | FP32 (reconstructed*) | 171.2 | 23.4 | 335.9 | 891.6 | 792 | 9.31 | 4.14 |
| Transducer | dynamic INT8, all (enc+dec+joiner) | 47.4 | 45.6 | 167.6 | 470.9 | 672 | 10.53 | 5.23 |
| Transducer | dynamic INT8, encoder+joiner (decoder kept as shipped) | 49.8 | 46.0 | 165.0 | 466.7 | 675 | 9.55 | 4.30 |
| Transducer | INT8 as shipped by Scicom | 49.8 | 44.1 | 172.8 | 496.1 | 674 | 9.44 | 4.24 |

### FLEURS Malay (749 clips)

| model | precision | size MB | audio-s / s | p50 latency ms | p95 ms | peak RSS MB | WER % | CER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTC | FP32 (reconstructed*) | 149.7 | 34.5 | 286.0 | 527.0 | 701 | 16.29 | 6.01 |
| CTC | dynamic INT8 (ORT quantize_dynamic) | 42.1 | 52.5 | 189.9 | 345.4 | 603 | 16.31 | 6.03 |
| CTC | INT8 as shipped by Scicom | 42.1 | 51.6 | 195.9 | 355.0 | 602 | 16.31 | 6.03 |
| Transducer | FP32 (reconstructed*) | 171.2 | 25.4 | 395.1 | 691.4 | 728 | 11.83 | 4.86 |
| Transducer | dynamic INT8, all (enc+dec+joiner) | 47.4 | 48.6 | 206.9 | 375.3 | 613 | 12.95 | 5.79 |
| Transducer | dynamic INT8, encoder+joiner (decoder kept as shipped) | 49.8 | 46.6 | 214.4 | 390.5 | 614 | 12.03 | 4.90 |
| Transducer | INT8 as shipped by Scicom | 49.8 | 45.5 | 219.7 | 400.9 | 614 | 11.94 | 4.91 |

Latency is the wall-clock time to decode one whole clip, not how quickly words appear in live streaming (see [`STUDY_NOTES.md`](STUDY_NOTES.md#4-what-word-latency-means)).

Raw output: [`results.json`](results.json), [`bench_log.txt`](bench_log.txt). Background on the models: [`STUDY_NOTES.md`](STUDY_NOTES.md).

## Takeaways

- **Speed:** the shipped INT8 files run at 49.5 (CTC) and 44.1 (transducer) seconds of audio per second on Revolab, and 51.6 and 45.5 on FLEURS. Scicom's model card gives 50x and 39x for v6. The paper's 60x and 49x are for an earlier version (v3).
- **Dynamic INT8 vs FP32:** on Revolab, 1.28x faster for CTC and 1.95x (all parts) / 1.97x (encoder+joiner) for the transducer; on FLEURS, 1.52x, 1.91x and 1.83x. Treat it as roughly 1.3-1.5x for CTC and 1.8-2.0x for the transducer (see the repeatability caveat). Files are 3.4-3.6x smaller. Peak RSS only drops 13-16%: it falls by about the size of the weights saved (98-120 MB, against 108-124 MB of weights), and the other 600-675 MB is the runtime and the rest of the process.
- **INT8 costs little accuracy.** Shipped INT8 vs reconstructed FP32 adds 0.15 WER points for CTC and 0.13 for the transducer on Revolab, and 0.02 and 0.11 on FLEURS. Only the transducer's Revolab difference is clearly above noise (95% interval +0.01 to +0.27).
- **Keep the transducer decoder in float.** Quantizing the small stateless decoder raises WER from 9.31 to 10.53 on Revolab (+1.22, 95% interval +0.84 to +1.63) and from 11.83 to 12.95 on FLEURS (+1.12), and saves only 2.4 MB and at most about 4% of speed. Scicom's shipped decoder keeps its two MatMuls in float (only its embedding table is int8), and the shipped transducer scores within noise of the "encoder+joiner" row (9.44 vs 9.55 on Revolab, 11.94 vs 12.03 on FLEURS). CTC has no decoder, so this does not apply to it.

## Caveats

- \*Scicom only releases 8-bit ONNX (ORT dynamic quantization: DynamicQuantizeLinear + MatMulInteger); there is no FP32 checkpoint. FP32 here means the int8 weights folded back to float (`make_models.py`), so it is not the original training weights. "Dynamic INT8" = `onnxruntime.quantization.quantize_dynamic` (QInt8, MatMul+Gather) on that reconstructed FP32. Because the weights already sit on an int8 grid, it scores the same as the shipped file for CTC, and the INT8 accuracy cost vs true FP32 is understated. For reference, the paper's Table 7 compares 8-bit with the true FP32 weights of v3 and finds +0.2 WER for CTC and +0.1 for the transducer, close to the cost measured here.
- **Noise:** a paired bootstrap over clips gives 95% intervals of about ±0.15-0.2 WER points on the difference between two variants (about ±0.4 when one of them has the quantized decoder), so smaller differences are noise. A single model's WER is uncertain by about ±0.9 points on Revolab and ±1.0 on FLEURS.
- **Repeatability:** the transcripts are deterministic: an earlier clean run produced identical output for every clip, so WER does not change between runs. Speed does. In that earlier run, 12 of the 14 configs ran within 5% of the speeds above; the two CTC FP32 rows moved most (5.5% and 9%), which is why the CTC speed-up came out 1.39x / 1.37x there and 1.28x / 1.52x here.
- **Comparison with the paper:** both sets are scored the way the paper scores them, and the shipped files land close to the v6 numbers in the paper and model card: on Revolab, CTC 13.79 vs 14.0 and transducer 9.44 vs 9.6; on FLEURS Malay, CTC 16.31 vs 16.2 and transducer 11.94 vs 11.9. The paper's Table 4 FLEURS figures (CTC 16.9, transducer 12.2) are for v3, the first release. Two things to know about the FLEURS rule. The paper's full filler list is not published, so `bench.py` uses only the examples it gives; FLEURS is read speech with almost no fillers, so this changes nothing measurable. And 80 of the 749 references have a phrase in brackets that the speaker reads aloud, so a model that transcribes it correctly is charged for those words; keeping them would give CTC 14.65 and transducer 10.19.
- **CPU:** speed-ups depend on the CPU's int8 instructions. This one has AVX-VNNI but no AVX-512 or AMX, so server CPUs may give different ratios.

## Reproduce

Model weights, ONNX files and audio are not included in this repo; the steps below download and build them.

**Needs a Hugging Face token.** First accept the terms on the [Revolab dataset page](https://huggingface.co/datasets/Revolab/ASR-Benchmark-Public), then copy `.env.example` to `.env` and put the token in it.

```bash
uv sync
set -a; source .env; set +a

# 1. Download the shipped INT8 ONNX models from Hugging Face
uv run python dl.py

# 2. Download the two test sets into data/
mkdir -p data
curl -L -H "Authorization: Bearer $HF_TOKEN" -o data/revolab_public.parquet \
  https://huggingface.co/datasets/Revolab/ASR-Benchmark-Public/resolve/main/data/train-00000-of-00001.parquet
curl -L -o data/fleurs_malay_test.parquet \
  https://huggingface.co/datasets/knoveleng/fleurs-malay/resolve/main/data/test-00000-of-00001.parquet

# 3. Reconstruct FP32 and re-quantize to dynamic INT8 (writes models/*_fp32 and models/*_dyn)
uv run python make_models.py

# 4. Transducer with only encoder+joiner quantized (decoder kept as shipped)
mkdir -p models/Transducer_dynenc
cp models/Transducer_dyn/encoder.int8.onnx models/Transducer_dyn/joiner.int8.onnx models/Transducer/tokens.txt models/Transducer_dynenc/
cp models/Transducer/decoder.int8.onnx models/Transducer_dynenc/

# 5. Run all configs pinned to core 0; writes results.json
uv run python bench.py | tee bench_log.txt
```

Step 4 is the manual setup used for the `Transducer_dynenc` row; `make_models.py` does not build that directory.

## Files

| file | purpose |
|---|---|
| `dl.py` | download shipped models from HF |
| `make_models.py` | FP32 reconstruction + dynamic INT8 quantization |
| `bench.py` | single-core benchmark (speed, latency, RSS, WER/CER) |
| `results.json`, `bench_log.txt` | benchmark output |
| `STUDY_NOTES.md` | background: CTC vs transducer, offline vs streaming, latency |
