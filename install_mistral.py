from huggingface_hub import snapshot_download
from pathlib import Path

# Windows
model_path = Path("G:\models\mistral-7B-v0.3")  # set to drive path

# Mac
# model_path = Path("/Users/username/models/mistral-7B-v0.3")  # set to your local path

snapshot_download(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    local_dir=model_path,
    local_dir_use_symlinks=False
)