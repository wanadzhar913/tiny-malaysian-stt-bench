# Tiny Malaysian STT (Scicom-intl): FP32 vs dynamic INT8, 1 CPU core

**Box CPU:** Intel Xeon (Sapphire Rapids, family 6 model 207, AVX-512 VNNI/AMX; 8 vCPU KVM), Python 3.13, onnxruntime 1.32 via sherpa-onnx 2.0.3.
**Pinning:** `taskset -c 0`, `num_threads=1`, OMP_NUM_THREADS=1, greedy decoding, one utterance at a time, 3 warm-up clips, mean of 2 timed passes.
**Data:** first 100 clips of FLEURS Malay (`ms_my`) test split (1136.9 s of audio). Human refs, lowercase/no-punct normalisation. Revolab benchmark (the paper's main set) is HF-gated and needs a login, so it was NOT used.

| model | precision | size MB | RTF (audio-s / s) | p50 latency ms | p95 ms | peak RSS MB | WER % | CER % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTC | FP32 (reconstructed*) | 149.7 | 49.2 | 217.7 | 374.0 | 736 | 13.32 | 4.04 |
| CTC | dynamic INT8 (ORT quantize_dynamic) | 42.1 | 67.6 | 156.4 | 273.6 | 629 | 13.22 | 4.00 |
| CTC | INT8 as shipped by Scicom | 42.1 | 66.3 | 158.3 | 275.1 | 628 | 13.22 | 4.00 |
| Transducer | FP32 (reconstructed*) | 171.2 | 31.2 | 343.1 | 574.6 | 761 | 9.19 | 2.82 |
| Transducer | dynamic INT8, all (enc+dec+joiner) | 47.4 | 52.0 | 201.8 | 348.3 | 637 | 10.27 | 3.79 |
| Transducer | dynamic INT8, encoder+joiner (decoder kept as shipped) | 49.8 | 49.4 | 214.8 | 372.1 | 639 | 9.19 | 2.73 |
| Transducer | INT8 as shipped by Scicom | 49.8 | 49.2 | 217.1 | 373.7 | 639 | 9.34 | 2.91 |

## Caveats
- \*Scicom only releases 8-bit ONNX (ORT dynamic quant: DynamicQuantizeLinear + MatMulInteger). There is no FP32 checkpoint. FP32 here = int8 weights folded back to float (`make_models.py`), so it is an upper bound on the speed cost of FP32, not the original training weights. "Dynamic INT8" = `onnxruntime.quantization.quantize_dynamic` (QInt8, MatMul+Gather) on that FP32; because weights already sit on an int8 grid it is nearly identical to the shipped file, so the INT8 accuracy cost vs true FP32 is understated.
- Dynamic INT8 vs FP32 speed-up: CTC 1.37x, transducer 1.67x (all) / 1.58x (enc+joiner only). Size 3.2-3.6x smaller. Peak RSS only drops ~15-20% (runtime dominated by buffers, not weights).
- Transducer: quantizing the tiny stateless decoder hurts (WER 9.19 -> 10.27) and buys ~nothing in size/speed; keep the decoder float (what Scicom does). CTC is unaffected.
- 100 clips only, so WER differences under ~0.3 abs are noise. FLEURS WER is not comparable with the paper's Revolab numbers (paper: v6 CTC 14.0 / transducer 9.6 on Revolab, ~13.9/9.6 in the HF card; paper App. E gives 12.4% FLEURS Malay for the v4.2 transducer, scored on the full test set with brackets stripped).
- Speed vs post claims (CTC 60 s/s, transducer 49 s/s on one core): reproduced. Shipped INT8 here: CTC 66 s/s, transducer 49 s/s. Box is Sapphire Rapids so INT8 VNNI helps.
- Model version: v6 default (root files). OpenVINO skipped as requested.

Files: `dl.py` (download), `make_models.py` (FP32 reconstruction + dynamic quant), `bench.py` (benchmark), `results.json`, `bench_log.txt`.
