from huggingface_hub import snapshot_download
for m in ["CTC","Transducer"]:
    snapshot_download(f"Scicom-intl/Tiny-Malaysian-STT-{m}", allow_patterns=["*.onnx","tokens.txt"], ignore_patterns=["streaming/*","v*/*"], local_dir=f"models/{m}")
