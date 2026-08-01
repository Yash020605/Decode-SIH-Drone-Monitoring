import os
import shutil
import random
from pathlib import Path

def merge_and_split(src_img_dir, src_lbl_dir, dest_img_train, dest_img_val, dest_lbl_train, dest_lbl_val, split_ratio=0.8):
    # Ensure directories exist
    for d in [dest_img_train, dest_img_val, dest_lbl_train, dest_lbl_val]:
        os.makedirs(d, exist_ok=True)

    images = [f for f in os.listdir(src_img_dir) if f.endswith('.jpg')]
    random.seed(42)
    random.shuffle(images)

    split_index = int(len(images) * split_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    def copy_files(file_list, dest_img, dest_lbl):
        for img_name in file_list:
            lbl_name = img_name.replace('.jpg', '.txt')
            
            src_img_path = os.path.join(src_img_dir, img_name)
            src_lbl_path = os.path.join(src_lbl_dir, lbl_name)
            
            # Destination paths (prefix with rdd_ to avoid naming conflicts with previous dataset)
            dest_img_path = os.path.join(dest_img, f"rdd_{img_name}")
            dest_lbl_path = os.path.join(dest_lbl, f"rdd_{lbl_name}")
            
            if os.path.exists(src_lbl_path):
                shutil.copy2(src_img_path, dest_img_path)
                shutil.copy2(src_lbl_path, dest_lbl_path)

    print(f"Copying {len(train_images)} training files...")
    copy_files(train_images, dest_img_train, dest_lbl_train)
    
    print(f"Copying {len(val_images)} validation files...")
    copy_files(val_images, dest_img_val, dest_lbl_val)
    print("Done!")

if __name__ == "__main__":
    src_images = "data/raw/road_damage/data/images"
    src_labels = "data/raw/road_damage/data/labels-YOLO"
    
    dest_images_train = "data/processed/images/train"
    dest_images_val = "data/processed/images/val"
    dest_labels_train = "data/processed/labels/train"
    dest_labels_val = "data/processed/labels/val"
    
    merge_and_split(src_images, src_labels, dest_images_train, dest_images_val, dest_labels_train, dest_labels_val)
