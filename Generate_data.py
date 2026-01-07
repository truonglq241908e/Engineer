import os
import random
import shutil
import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms
import torch

# --- CẤU HÌNH ---
INPUT_FOLDER = r"C:\Users\truon\Desktop\data_deep_learning"          # Thư mục gốc
OUTPUT_FOLDER = 'data_deep_learning_edited'  # Thư mục đầu ra
TARGET_SIZE = (227, 227)                     # Kích thước SqueezeNet
NUM_TRAIN = 700                              # Số ảnh Train 
NUM_TEST = 300                               # Số ảnh Test 


# (Xoay, lật, dịch chuyển)
geometric_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),      # Lật ngang
    transforms.RandomRotation(degrees=30),       # Xoay ngẫu nhiên +/- 30 độ
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10), # Dịch chuyển và bóp méo 
    transforms.Resize(TARGET_SIZE)               # Resize về chuẩn
])


color_transforms = transforms.Compose([
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3)
])


def add_noise(img):

    if random.random() > 0.7:
        img_np = np.array(img)
        mean = 0
        std = 15 
        noise = np.random.normal(mean, std, img_np.shape).astype('uint8')
        img_np = cv2.add(img_np, noise) if 'cv2' in globals() else np.clip(img_np + noise, 0, 255).astype('uint8')
        return Image.fromarray(img_np)
    return img

def generate_images(source_paths, save_dir, target_count):
    """Hàm sinh dữ liệu cho đến khi đủ số lượng"""
    count = 0

    if not source_paths:
        return 0

    print(f"   -> Đang sinh {target_count} ảnh vào: {save_dir}")
    
    while count < target_count:
    
        img_path = random.choice(source_paths)
        try:
            with Image.open(img_path) as img:
                img = img.convert('RGB')
                
          
         
                aug_img = geometric_transforms(img)
                
             
                aug_img = color_transforms(aug_img)
                
             
                aug_img = add_noise(aug_img)
                
              
                save_name = f"aug_{count}_{os.path.basename(img_path)}"
                save_path = os.path.join(save_dir, save_name)
                aug_img.save(save_path)
                
                count += 1
        except Exception as e:
            print(f"Lỗi xử lý ảnh {img_path}: {e}")
            
    return count

def main():
   
    if not os.path.exists(INPUT_FOLDER):
        print(f"Không tìm thấy thư mục '{INPUT_FOLDER}'")
        return


    if os.path.exists(OUTPUT_FOLDER):
        shutil.rmtree(OUTPUT_FOLDER)
    os.makedirs(OUTPUT_FOLDER)

  
    classes = [d for d in os.listdir(INPUT_FOLDER) if os.path.isdir(os.path.join(INPUT_FOLDER, d))]
    
    print(f"Tìm thấy {len(classes)} thư mục con. Bắt đầu xử lý...")

    for class_name in classes:
        print(f"\nĐang xử lý lớp: {class_name}")
        
      
        src_class_path = os.path.join(INPUT_FOLDER, class_name)
        
        dest_train_path = os.path.join(OUTPUT_FOLDER, class_name, 'train')
        dest_test_path = os.path.join(OUTPUT_FOLDER, class_name, 'test')
        
        os.makedirs(dest_train_path, exist_ok=True)
        os.makedirs(dest_test_path, exist_ok=True)
        
   
        images = [os.path.join(src_class_path, f) for f in os.listdir(src_class_path) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
      
       
        random.shuffle(images)
        split_idx = int(len(images) * 0.7)
        
        train_seeds = images[:split_idx]
        test_seeds = images[split_idx:]
        
        if len(train_seeds) == 0:
            print(f"Cảnh báo: Lớp {class_name} không có đủ ảnh!")
            continue
            
        
        generate_images(train_seeds, dest_train_path, NUM_TRAIN)
        generate_images(test_seeds, dest_test_path, NUM_TEST)

    print("\n" + "="*50)
    print(f"HOÀN TẤT! Kiểm tra thư mục '{OUTPUT_FOLDER}'")

if __name__ == "__main__":
    main()