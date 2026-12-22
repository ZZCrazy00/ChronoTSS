"""Copy bundled inference assets to the original research scripts' input layout."""
from pathlib import Path
from shutil import copyfile
from hashlib import sha256

root = Path(__file__).resolve().parent
for cfg in sorted((root / 'configs').glob('*/config.json')):
    species = cfg.parent.name
    weights = root / 'weights' / species
    target = root / 'results/Smart' / species
    for src, folder in [(cfg,target),(weights/'best_model.pt',target),
                        (weights/'puffin_train_channel_stats.npz',root/'data/Smart'/species/'input_data')]:
        folder.mkdir(parents=True,exist_ok=True)
        dest=folder/src.name
        if dest.exists():
            if sha256(src.read_bytes()).digest()!=sha256(dest.read_bytes()).digest():
                raise FileExistsError(f"Preserving existing file {dest}")
        else:
            copyfile(src,dest)
