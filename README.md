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

Both use human references and lowercase / no-punctuation normalisation.

## Results

### Revolab (820 clips)

| model | precision | size MB | audio-s / s | p50 latency ms | p95 ms | peak RSS MB | WER % | CER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTC | FP32 (reconstructed*) | 149.7 | 36.3 | 215.8 | 579.1 | 763 | 13.64 | 5.39 |
| CTC | dynamic INT8 (ORT quantize_dynamic) | 42.1 | 50.3 | 149.1 | 437.8 | 662 | 13.79 | 5.38 |
| CTC | INT8 as shipped by Scicom | 42.1 | 50.1 | 148.4 | 442.7 | 661 | 13.79 | 5.38 |
| Transducer | FP32 (reconstructed*) | 171.2 | 23.9 | 326.2 | 878.6 | 789 | 9.31 | 4.14 |
| Transducer | dynamic INT8, all (enc+dec+joiner) | 47.4 | 45.2 | 164.9 | 482.1 | 671 | 10.53 | 5.23 |
| Transducer | dynamic INT8, encoder+joiner (decoder kept as shipped) | 49.8 | 44.8 | 167.3 | 484.9 | 674 | 9.55 | 4.30 |
| Transducer | INT8 as shipped by Scicom | 49.8 | 43.8 | 173.0 | 495.9 | 673 | 9.44 | 4.24 |

### FLEURS Malay (749 clips)

| model | precision | size MB | audio-s / s | p50 latency ms | p95 ms | peak RSS MB | WER % | CER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTC | FP32 (reconstructed*) | 149.7 | 37.9 | 266.2 | 470.3 | 700 | 14.63 | 4.38 |
| CTC | dynamic INT8 (ORT quantize_dynamic) | 42.1 | 51.8 | 193.2 | 356.6 | 604 | 14.65 | 4.40 |
| CTC | INT8 as shipped by Scicom | 42.1 | 51.8 | 193.5 | 352.3 | 603 | 14.65 | 4.40 |
| Transducer | FP32 (reconstructed*) | 171.2 | 24.2 | 418.4 | 722.1 | 726 | 10.10 | 3.19 |
| Transducer | dynamic INT8, all (enc+dec+joiner) | 47.4 | 46.6 | 214.6 | 391.7 | 612 | 11.19 | 4.11 |
| Transducer | dynamic INT8, encoder+joiner (decoder kept as shipped) | 49.8 | 45.7 | 219.6 | 395.4 | 615 | 10.30 | 3.23 |
| Transducer | INT8 as shipped by Scicom | 49.8 | 44.6 | 224.7 | 406.1 | 615 | 10.19 | 3.22 |

Latency is the wall-clock time to decode one whole clip, not how quickly words appear in live streaming (see [`STUDY_NOTES.md`](STUDY_NOTES.md#4-what-word-latency-means)).

Raw output: [`results.json`](results.json), [`bench_log.txt`](bench_log.txt). Background on the models: [`STUDY_NOTES.md`](STUDY_NOTES.md).

## Takeaways

- **Speed:** the shipped INT8 files run at 50.1 (CTC) and 43.8 (transducer) seconds of audio per second on Revolab, and 51.8 and 44.6 on FLEURS. Scicom's model card gives 50x and 39x for v6. The paper's 60x and 49x are for an earlier version (v3).
- **Dynamic INT8 vs FP32:** on Revolab, 1.39x faster for CTC and 1.89x (all parts) / 1.87x (encoder+joiner) for the transducer; on FLEURS, 1.37x, 1.93x and 1.89x. Files are 3.4-3.6x smaller. Peak RSS only drops 13-16%: it falls by about the size of the weights saved (96-118 MB), and the other 600-670 MB is the runtime and the rest of the process.
- **INT8 costs little accuracy.** Shipped INT8 vs reconstructed FP32 adds 0.14 WER points for CTC and 0.13 for the transducer on Revolab (95% intervals about 0 to +0.3), and 0.02 and 0.09 on FLEURS.
- **Keep the transducer decoder in float.** Quantizing the small stateless decoder raises Revolab WER from 9.31 to 10.53 (+1.22, 95% interval +0.84 to +1.63; FLEURS 10.10 -> 11.19) and saves only 2.4 MB and 1-2% of speed. Scicom's shipped decoder keeps its two MatMuls in float (only its embedding table is int8), and the shipped transducer scores within noise of the "encoder+joiner" row (9.44 vs 9.55). CTC has no decoder, so this does not apply to it.

## Caveats

- \*Scicom only releases 8-bit ONNX (ORT dynamic quantization: DynamicQuantizeLinear + MatMulInteger); there is no FP32 checkpoint. FP32 here means the int8 weights folded back to float (`make_models.py`), so it is not the original training weights. "Dynamic INT8" = `onnxruntime.quantization.quantize_dynamic` (QInt8, MatMul+Gather) on that reconstructed FP32. Because the weights already sit on an int8 grid, it scores the same as the shipped file for CTC, and the INT8 accuracy cost vs true FP32 is understated. For reference, the paper's Table 7 compares 8-bit with the true FP32 weights of v3 and finds +0.2 WER for CTC and +0.1 for the transducer, close to the cost measured here.
- **Noise:** a paired bootstrap over clips gives 95% intervals of about ±0.15-0.2 WER points on the difference between two variants, so smaller differences are noise. A single model's WER is uncertain by about ±0.9 points.
- **Comparison with the paper:** Revolab is scored the way the paper does it, and the shipped files land close to the v6 numbers in the paper and model card (CTC 13.79 vs 14.0, transducer 9.44 vs 9.6). FLEURS is scored differently: before scoring, the paper removes anything in brackets, words included, from both the reference and the output, while `bench.py` keeps those words (80 of the 749 FLEURS Malay references have a phrase in parentheses, which the speaker reads aloud). Re-scoring the saved FLEURS outputs the paper's way gives CTC 16.30 and transducer 11.91 for the shipped files, against 16.2 and 11.9 on the v6 model card; with `bench.py`'s scoring they are 14.65 and 10.19. The paper's Table 4 figures (CTC 16.9, transducer 12.2) are for v3, the first release.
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
