from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="dgural/bdd100k",
    repo_type="dataset",
    local_dir="data",
    allow_patterns="data/*.jpg"
)

print("Image download complete!")