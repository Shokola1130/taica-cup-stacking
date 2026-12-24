from pathlib import Path
import sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes
if len(sys.argv)!=3: raise SystemExit("Usage: filter_dataset.py RAW_DIR STRICT_DIR")
raw,strict=map(Path,sys.argv[1:])
src=LeRobotDataset("private/cup-native-train-82220", root=raw, video_backend="pyav")
assert src.meta.total_episodes==89, "This exclusion list is valid only for archived seed-82220 dataset."
assert not strict.exists()
new=delete_episodes(src,episode_indices=[7,11,47,75,79,83,88],output_dir=strict,repo_id="private/cup-native-strict82-82220")
assert new.meta.total_episodes==82 and new.meta.total_frames==48790
print(new.meta.total_episodes,new.meta.total_frames)
