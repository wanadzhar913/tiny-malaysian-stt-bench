# Study notes: CTC, Transducer and streaming speech-to-text

Background for this benchmark: how the two model types turn audio into text, and how the streaming versions differ from the offline ones.

- [1. Two model types, one encoder](#1-two-model-types-one-encoder)
- [2. Offline vs streaming](#2-offline-vs-streaming)
- [3. The streaming trade-off](#3-the-streaming-trade-off)
- [4. What "word latency" means](#4-what-word-latency-means)
- [5. Glossary](#5-glossary)
- [References](#references)

## 1. Two model types, one encoder

Both models share the same **Zipformer** encoder [5]. It turns 80-dimensional filterbank features (a compact description of the sound every 10 ms) into a sequence of encoder frames. They differ in the **head**, the part that turns those frames into text.

```mermaid
flowchart LR
    A["Audio, 16 kHz"] --> B["Filterbank features<br/>80 numbers per 10 ms"]
    B --> C["Zipformer encoder<br/>(same in both models)"]
    C --> D["CTC head<br/>one output layer"]
    C --> E["Transducer head<br/>decoder + joiner"]
    D --> T["Text"]
    E --> T
```

The output units are **subword tokens** from `tokens.txt`, such as `▁nak` or `ro`. `▁` marks the start of a word. Token 0, `<blk>`, is the **blank**, which means "nothing new here".

### CTC (Connectionist Temporal Classification)

CTC [6, 7] predicts one token or blank **for each frame, independently**. When it guesses frame 5, it doesn't know what it wrote for frames 1–4. Greedy decoding takes the top guess per frame, merges repeats, then drops blanks. Letters are used below for readability; the real model uses subword tokens.

```mermaid
flowchart LR
    A["Per-frame guesses<br/>_ m m a _ k a a n"] --> B["Merge repeats<br/>_ m a _ k a n"]
    B --> C["Drop blanks<br/>makan"]
```

To output a real double letter, CTC needs a blank between the two: `s a a _ a t` → `s a _ a t` → `saat`.

- **Good:** one small layer, so it's fast and simple.
- **Weak:** no memory of its own output, so it has no built-in sense of which words go together.

### Transducer (RNN-T)

The transducer [8, 9] adds two small networks:

- **Decoder** (also called the prediction network): looks at the tokens already written. Here it's *stateless* [10]: it only sees the last **2** tokens (the ONNX file's `context_size` is 2).
- **Joiner:** combines the current encoder frame with the decoder's output and predicts the next token or blank.

```mermaid
flowchart LR
    ENC["Encoder output<br/>for frame t"] --> J["Joiner"]
    PREV["Last 2 tokens written"] --> DEC["Decoder"] --> J
    J --> Q{"Blank?"}
    Q -- yes --> NEXT["Move on to frame t+1"]
    Q -- no --> OUT["Write the token"]
    OUT --> PREV
```

In the textbook version, a non-blank token keeps you on the same frame so it can write more than one token there. Greedy decoders often cap how many tokens one frame can produce.

- **Good:** each token is predicted knowing the previous ones, so it acts like a small built-in language model. Offline benchmark WER: **9.6%** vs **14.0%** for CTC.
- **Cost:** the decoder and joiner run in a loop for every token, so it's slower. That's also why the Transducer repo ships three ONNX files.

## 2. Offline vs streaming

The model card says the encoder is **causal** and the streaming exports are **the same weights** as the root model [1]. In Zipformer/icefall-style training this is usually done by training on randomly sized chunks ("dynamic chunk training", introduced with U2 [11]). The same weights then work either with the whole clip or with a limited window.

```mermaid
flowchart TB
    subgraph OFF ["Offline: root files, OfflineRecognizer"]
        direction LR
        O1["Whole clip<br/>up to about 30 s"] --> O2["Encoder sees all of it,<br/>past and future"] --> O3["Text once, at the end"]
    end
    subgraph ON ["Streaming: streaming/*, OnlineRecognizer"]
        direction LR
        S1["Chunk 1"] --> S2["Chunk 2"] --> S3["Chunk 3 ..."]
        S1 -.-> P1["Partial text"]
        S2 -.-> P2["Partial text"]
        S3 -.-> P3["Final text"]
    end
    OFF ~~~ ON
```

Each streaming folder has a `streaming.json` that describes the window:

| folder | chunk (one step) | left context (earlier audio remembered) |
|---|---:|---:|
| `streaming/160ms/` | 8 frames = 160 ms | 128 frames = 2.56 s |
| `streaming/320ms/` | 16 frames = 320 ms | 128 frames = 2.56 s |
| `streaming/640ms/` | 32 frames = 640 ms | 128 frames = 2.56 s |

They are used through sherpa-onnx [12] in a different way from the offline models:

```mermaid
sequenceDiagram
    participant Mic
    participant Stream as OnlineStream
    participant Model as Streaming model
    participant Screen
    loop every 20 ms
        Mic->>Stream: accept_waveform(20 ms of audio)
        opt a full chunk plus look-ahead is buffered
            Stream->>Model: decode_stream()
            Model-->>Screen: get_result(), partial text that may still change
        end
    end
    Mic->>Stream: about 0.66 s of silence, then input_finished()
    Stream->>Model: decode the chunks that are left
    Model-->>Screen: final text
```

Note that the audio arrives in small pieces (20 ms, like a microphone), but the model only runs once a whole chunk has built up.

This repo benchmarks only the offline models: [`bench.py`](bench.py#L128-L131) builds an `OfflineRecognizer`, so `dl.py` is right to skip `streaming/`.

## 3. The streaming trade-off

| | CTC WER % | Transducer WER % | CTC speed | Transducer speed | CTC size MB | Transducer size MB |
|---|---:|---:|---:|---:|---:|---:|
| offline (root) | **14.0** | **9.6** | 50x | 39x | 42.1 | 49.8 |
| streaming 640 ms | 17.3 | 12.3 | 41x | 18x | 41.4 | 49.2 |
| streaming 320 ms | 19.7 | 13.8 | 28x | 12x | 41.4 | 49.2 |
| streaming 160 ms | 24.4 | 17.2 | 14x | 8x | 41.4 | 49.2 |

WER is on the Malaysian benchmark (Revolab ASR-Benchmark-Public [13]). Speed is seconds of audio processed per second on one core.

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#E69F00, #0072B2"
---
xychart-beta
    title "Benchmark WER %: CTC (orange, upper), Transducer (blue, lower)"
    x-axis ["offline", "640 ms", "320 ms", "160 ms"]
    y-axis "WER %, lower is better" 0 --> 30
    line [14.0, 17.3, 19.7, 24.4]
    line [9.6, 12.3, 13.8, 17.2]
```

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#E69F00, #0072B2"
---
xychart-beta
    title "Speed, x real time: CTC (orange, upper), Transducer (blue, lower)"
    x-axis ["offline", "640 ms", "320 ms", "160 ms"]
    y-axis "seconds of audio per second" 0 --> 55
    line [50, 41, 28, 14]
    line [39, 18, 12, 8]
```

What to take from it:

- **Streaming costs accuracy, and smaller chunks cost more.** Each step sees less audio, and no audio after the chunk beyond a short look-ahead.
- **Transducer streaming at 320 ms (13.8%) is about as accurate as CTC offline (14.0%).**
- **Smaller chunks run slower,** because the fixed cost of each step is paid more often. The transducer drops further, since its decoder/joiner loop adds cost to every step.
- **For live audio, speed matters less than it looks.** You only need to beat 1x real time, and each chunk takes 21–30 ms to process (table below).
- The files are almost the same size: it's the same network, exported differently.

## 4. What "word latency" means

**Chunk size** is a setting: how much audio the model takes per step. **Word latency** is a measured result: how long after a word is spoken it appears on screen in its **final** form. (Streaming text can still change as more audio arrives, so a word only counts once it stops changing.)

```mermaid
sequenceDiagram
    participant Speaker
    participant Buffer as Chunk buffer
    participant Model
    participant Screen
    Speaker->>Buffer: says a word
    Note over Speaker,Buffer: 1. wait for the current chunk to fill up
    Note over Buffer: 2. wait for the look-ahead, a little audio after the chunk
    Buffer->>Model: chunk plus look-ahead
    Note over Model: 3. compute, about 20 to 30 ms
    Model->>Screen: the word, final
    Note over Speaker,Screen: word latency = time from the word being spoken to it showing as final
```

Measured on 300 benchmark clips fed in 20 ms pieces, on one CPU core [1, 2]:

| chunk | CTC median | CTC 90th pct | CTC compute per chunk | Transducer median | Transducer 90th pct | Transducer compute per chunk |
|---|---:|---:|---:|---:|---:|---:|
| 160 ms | 302 ms | 341 ms | 21 ms | 329 ms | 343 ms | 22 ms |
| 320 ms | 423 ms | 503 ms | 22 ms | 425 ms | 505 ms | 24 ms |
| 640 ms | 626 ms | 826 ms | 27 ms | 630 ms | 830 ms | 30 ms |

- **Median**: half the words show up faster than this. **90th percentile**: 90% of words show up faster than this, so it describes the slow tail.
- 160 ms chunks give about 300 ms latency, not 160 ms, because the look-ahead and compute are added on top of the chunk no matter how small it is.
- Latency is almost the same for both heads. Accuracy is the main reason to pick one over the other.

### Not the same as this repo's "p50 latency"

The `p50 latency ms` column in the [README](README.md) measures something else: the wall-clock time to decode **one whole clip** with the offline model, after the clip is already in memory ([`bench.py`](bench.py#L178-L182)). The Revolab clips average about 9.2 s (7,549.1 s over 820 clips), so a p50 of ~148 ms (shipped CTC) means a typical clip is decoded in about a sixtieth of its length. That's a throughput number for batch work. It doesn't tell you how quickly a word appears during a live call.

## 5. Glossary

| term | meaning |
|---|---|
| **WER / CER** | Word / character error rate: substitutions + deletions + insertions, divided by the number of words (characters) in the reference. Lower is better. CER is used for Mandarin. |
| **x real time** | Seconds of audio processed per second of compute. 50x means 1 minute of audio takes about 1.2 s. The README's "audio-s / s" is the same thing. |
| **Token** | One unit of output, here a subword piece from `tokens.txt` (6,877 of them). `▁` marks the start of a word. |
| **Blank** | The "nothing new here" output (`<blk>`, token 0) that CTC and transducers use to skip frames. |
| **Frame** | The unit `streaming.json` counts chunks in: 20 ms each, so 8 frames = 160 ms. |
| **Causal** | Uses only past audio (plus a short look-ahead), never the rest of the clip. Needed for live audio. |
| **Chunk** | The block of audio the streaming model handles in one step (160 / 320 / 640 ms). |
| **Left context** | How much earlier audio the streaming model remembers (2.56 s here). |
| **Look-ahead** | The little bit of audio after a chunk that the model waits for before finalising it. |
| **Greedy decoding** | Take the single most likely output at each step, with no beam search or external language model. |
| **p50 / p90 / p95** | 50th (median), 90th and 95th percentiles. |

## References

1. Scicom. *Tiny Malaysian STT CTC*, model card. <https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-CTC>
2. Scicom. *Tiny Malaysian STT Transducer*, model card. <https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer>
3. Hugging Face. *Download files from the Hub: filter files to download*, `huggingface_hub` docs. <https://huggingface.co/docs/huggingface_hub/guides/download>
4. Python Software Foundation. *`fnmatch`: Unix filename pattern matching*. <https://docs.python.org/3/library/fnmatch.html>
5. Yao, Z., Guo, L., Yang, X., Kang, W., et al. (2023). *Zipformer: A faster and better encoder for automatic speech recognition*. arXiv:2310.11230. <https://arxiv.org/abs/2310.11230>
6. Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML 2006. <https://www.cs.toronto.edu/~graves/icml_2006.pdf>
7. Hannun, A. (2017). *Sequence Modeling with CTC*. Distill. <https://distill.pub/2017/ctc/>
8. Graves, A. (2012). *Sequence Transduction with Recurrent Neural Networks*. arXiv:1211.3711. <https://arxiv.org/abs/1211.3711>
9. Lugosch, L. (2020). *Sequence-to-sequence learning with Transducers*. <https://lorenlugosch.github.io/posts/2020/11/transducer/>
10. Ghodsi, M., Liu, X., Apfel, J., Cabrera, R., Weinstein, E. (2020). *RNN-Transducer with Stateless Prediction Network*. ICASSP 2020. <https://doi.org/10.1109/ICASSP40776.2020.9054419>
11. Zhang, B., Wu, D., Yao, Z., Wang, X., et al. (2020). *Unified Streaming and Non-streaming Two-pass End-to-end Model for Speech Recognition* (U2, dynamic chunk training). arXiv:2012.05481. <https://arxiv.org/abs/2012.05481>
12. k2-fsa. *sherpa-onnx*. <https://github.com/k2-fsa/sherpa-onnx>, docs: <https://k2-fsa.github.io/sherpa/onnx/index.html>
13. Revolab. *ASR-Benchmark-Public*, dataset. <https://huggingface.co/datasets/Revolab/ASR-Benchmark-Public>
14. Zolkepli, H. (2026). *Tiny Malaysian Speech-to-Text*. arXiv:2612.02114. <https://arxiv.org/abs/2612.02114>
15. Mermaid docs, for editing the diagrams above: [flowchart](https://mermaid.js.org/syntax/flowchart.html), [sequence diagram](https://mermaid.js.org/syntax/sequenceDiagram.html), [XY chart](https://mermaid.js.org/syntax/xyChart.html).
