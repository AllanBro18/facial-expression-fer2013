"""Download and prepare the FER2013 dataset (msambare/fer2013) into ./data/fer2013."""

import shutil
from pathlib import Path
import kagglehub


def main() -> None:
    target_dir = Path("data/fer2013")
    if (target_dir / "train").exists() and (target_dir / "test").exists():
        print(f"Dataset already exists at {target_dir.resolve()}")
        return

    print("Downloading msambare/fer2013 via kagglehub...")
    cached_path = Path(kagglehub.dataset_download("msambare/fer2013"))
    print(f"Downloaded to cache: {cached_path}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cached_path, target_dir, dirs_exist_ok=True)
    print(f"Dataset ready at {target_dir.resolve()}")


if __name__ == "__main__":
    main()
