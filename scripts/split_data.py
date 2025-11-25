import os
import shutil
import random
from collections import defaultdict

def split_professional_dataset(base_dir='professional_labeled_images/classification', train_ratio=0.8):
    """Split the professional dataset into train/validation with proper copying"""
    
    print("🔄 Starting Professional Dataset Splitting...")
    
    # Create train/val directories
    train_dir = os.path.join(base_dir, 'train')
    val_dir = os.path.join(base_dir, 'val')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    total_train = 0
    total_val = 0
    
    # Get all pattern-trend folders
    pattern_folders = []
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and item not in ['train', 'val']:
            pattern_folders.append(item)
    
    print(f"Found {len(pattern_folders)} pattern-trend classes")
    
    # Process each pattern-trend folder
    for pattern_folder in pattern_folders:
        src_path = os.path.join(base_dir, pattern_folder)
        
        # Get all images in this folder
        images = [f for f in os.listdir(src_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if not images:
            print(f"⚠️  No images found in {pattern_folder}")
            continue
        
        print(f"📂 Processing {pattern_folder}: {len(images)} images")
        
        # Create destination folders
        train_pattern_dir = os.path.join(train_dir, pattern_folder)
        val_pattern_dir = os.path.join(val_dir, pattern_folder)
        
        os.makedirs(train_pattern_dir, exist_ok=True)
        os.makedirs(val_pattern_dir, exist_ok=True)
        
        # Shuffle and split
        random.seed(42)
        random.shuffle(images)
        
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Copy images to respective directories
        for img in train_images:
            src = os.path.join(src_path, img)
            dst = os.path.join(train_pattern_dir, img)
            shutil.copy2(src, dst)
        
        for img in val_images:
            src = os.path.join(src_path, img)
            dst = os.path.join(val_pattern_dir, img)
            shutil.copy2(src, dst)
        
        total_train += len(train_images)
        total_val += len(val_images)
        
        print(f"  ✅ {pattern_folder}: {len(train_images)} train, {len(val_images)} val")
    
    print(f"\n✅ Dataset splitting completed!")
    print(f"📊 Total: {total_train} train, {total_val} validation images")
    print(f"📁 Training data: {train_dir}")
    print(f"📁 Validation data: {val_dir}")
    
    return total_train, total_val

if __name__ == '__main__':
    split_professional_dataset()
