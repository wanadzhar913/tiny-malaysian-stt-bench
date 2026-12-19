from huggingface_hub import snapshot_download

# Pinned to the commits benchmarked here (root files = v6), so a later change of default
# (for example to v7) does not change what gets downloaded.
REVISIONS = {
    "CTC": "c190b4a61a36d93a25344eae25da518a419178cd",
    "Transducer": "2468e86fe1110cf9ce546ec97a5923b30db9183e",
}

for m, rev in REVISIONS.items():
    snapshot_download(
        f"Scicom-intl/Tiny-Malaysian-STT-{m}",
        revision=rev,
        allow_patterns=["*.onnx", "tokens.txt"],
        ignore_patterns=["streaming/*", "v*/*"],
        local_dir=f"models/{m}",
    )
