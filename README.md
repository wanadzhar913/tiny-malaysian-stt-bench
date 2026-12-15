# Tiny Malaysian STT benchmark: FP32 vs dynamic INT8 on 1 CPU core

CPU benchmark of [Scicom's tiny Malaysian speech-to-text models](https://huggingface.co/collections/Scicom-intl/tiny) (CTC and transducer, both released as INT8 ONNX under 50 MB), comparing FP32, dynamic INT8 quantization, and the INT8 files as shipped.

- Models: [Scicom-intl tiny collection](https://huggingface.co/collections/Scicom-intl/tiny) (`Scicom-intl/Tiny-Malaysian-STT-CTC`, `Scicom-intl/Tiny-Malaysian-STT-Transducer`)
- Preprint: [arXiv:2612.02114](https://arxiv.org/abs/2612.02114)

## Setup

**Hardware/software:** Intel Xeon (Sapphire Rapids, AVX-512 VNNI/AMX; 8 vCPU KVM), Python 3.13, onnxruntime 1.32 via sherpa-onnx 2.0.3.
**Pinning:** `taskset -c 0`, `num_threads=1`, `OMP_NUM_THREADS=1`, greedy decoding, one utterance at a time, 3 warm-up clips, mean of 2 timed passes.
**Data:** first 100 clips of the FLEURS Malay (`ms_my`) test split (1136.9 s of audio), human references, lowercase / no-punctuation normalisation. The Revolab benchmark (the paper's main set) is gated on HF, so it was not used.

## Results

| model | precision | size MB | audio-s / s | p50 latency ms | p95 ms | peak RSS MB | WER % | CER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTC | FP32 (reconstructed*) | 149.7 | 49.2 | 217.7 | 374.0 | 736 | 13.32 | 4.04 |
| CTC | dynamic INT8 (ORT quantize_dynamic) | 42.1 | 67.6 | 156.4 | 273.6 | 629 | 13.22 | 4.00 |
| CTC | INT8 as shipped by Scicom | 42.1 | 66.3 | 158.3 | 275.1 | 628 | 13.22 | 4.00 |
| Transducer | FP32 (reconstructed*) | 171.2 | 31.2 | 343.1 | 574.6 | 761 | 9.19 | 2.82 |
| Transducer | dynamic INT8, all (enc+dec+joiner) | 47.4 | 52.0 | 201.8 | 348.3 | 637 | 10.27 | 3.79 |
| Transducer | dynamic INT8, encoder+joiner (decoder kept as shipped) | 49.8 | 49.4 | 214.8 | 372.1 | 639 | 9.19 | 2.73 |
| Transducer | INT8 as shipped by Scicom | 49.8 | 49.2 | 217.1 | 373.7 | 639 | 9.34 | 2.91 |

Raw output: [`results.json`](results.json), [`bench_log.txt`](bench_log.txt). Full notes: [`RESULTS.md`](RESULTS.md).

## Takeaways

- **Speed claims reproduced.** Scicom's post claims CTC 60 s of audio per second and transducer 49 s/s on one core; the shipped INT8 files here run at CTC 66 s/s and transducer 49 s/s. This box is Sapphire Rapids, so INT8 VNNI helps.
- **Dynamic INT8 vs FP32:** 1.37x faster for CTC, 1.67x (all parts) / 1.58x (encoder+joiner) for the transducer, and 3.2-3.6x smaller. Peak RSS only drops ~15-20%, because runtime memory is dominated by buffers, not weights.
- **Keep the transducer decoder in float.** Quantizing the tiny stateless decoder costs about 1 WER point (9.19 -> 10.27) and buys almost nothing in size or speed. Scicom's shipped file leaves the decoder unquantized, which matches the "encoder+joiner" row. CTC is unaffected.

## Caveats

- \*Scicom only releases 8-bit ONNX (ORT dynamic quantization: DynamicQuantizeLinear + MatMulInteger); there is no FP32 checkpoint. FP32 here means the int8 weights folded back to float (`make_models.py`), so it is not the original training weights. "Dynamic INT8" = `onnxruntime.quantization.quantize_dynamic` (QInt8, MatMul+Gather) on that reconstructed FP32. Because the weights already sit on an int8 grid, it is nearly identical to the shipped file, so the INT8 accuracy cost vs true FP32 is understated.
- Only 100 clips, so WER differences under ~0.3 absolute are noise.
- FLEURS WER is not comparable with the paper's Revolab numbers (paper: v6 CTC 14.0 / transducer 9.6 on Revolab; Appendix E gives 12.4% FLEURS Malay for the v4.2 transducer, scored on the full test set).
- Model version: v6 default (root files).

## Reproduce

Model weights, ONNX files and audio are not included in this repo; the steps below download and build them.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download the shipped INT8 ONNX models from Hugging Face
python dl.py

# 2. Download the FLEURS Malay test parquet into data/
mkdir -p data
curl -L -o data/ms_my_test.parquet \
  https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/ms_my/test/0000.parquet

# 3. Reconstruct FP32 and re-quantize to dynamic INT8 (writes models/*_fp32 and models/*_dyn)
python make_models.py

# 4. Transducer with only encoder+joiner quantized (decoder kept as shipped)
mkdir -p models/Transducer_dynenc
cp models/Transducer_dyn/encoder.int8.onnx models/Transducer_dyn/joiner.int8.onnx models/Transducer/tokens.txt models/Transducer_dynenc/
cp models/Transducer/decoder.int8.onnx models/Transducer_dynenc/

# 5. Run all configs pinned to core 0; writes results.json
python bench.py
```

Step 4 is the manual setup used for the `Transducer_dynenc` row; `make_models.py` does not build that directory.

## Files

| file | purpose |
|---|---|
| `dl.py` | download shipped models from HF |
| `make_models.py` | FP32 reconstruction + dynamic INT8 quantization |
| `bench.py` | single-core benchmark (speed, latency, RSS, WER/CER) |
| `results.json`, `bench_log.txt` | benchmark output |
| `RESULTS.md` | original results notes |
