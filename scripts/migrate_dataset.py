import os
import shutil
from pathlib import Path

def copy_dir(src, dst):
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    if not src_path.exists():
        print(f"Source not found: {src_path}")
        return
    count = 0
    for item in src_path.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_path / item.name)
            count += 1
    print(f"Copied {count} files from {src_path} to {dst_path}")

def main():
    source_root = Path(r"C:\Users\Yash\Desktop\Intership\TechGeek(Agentic AI)\Projects\Decode SIH Drone Project\Infrastructure agent Dataset")
    dest_root = Path(r"C:\Users\Yash\Desktop\Intership\TechGeek(Agentic AI)\Projects\Decode SIH Drone Project\datasets\bridges")

    print("Starting file migration...")
    copy_dir(source_root / "train" / "images", dest_root / "train" / "images")
    copy_dir(source_root / "train" / "labels", dest_root / "train" / "labels")
    copy_dir(source_root / "valid" / "images", dest_root / "val" / "images")
    copy_dir(source_root / "valid" / "labels", dest_root / "val" / "labels")
    print("Migration complete!")

if __name__ == "__main__":
    main()
