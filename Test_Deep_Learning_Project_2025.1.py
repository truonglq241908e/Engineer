import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import sys

# --- CẤU HÌNH ---
# 1. Đường dẫn đến file model đã train xong
MODEL_PATH = 'best_model_rtx.pth'

# 2. Đường dẫn đến bức ảnh muốn kiểm tra
# Bạn thay tên file ảnh của bạn vào đây (ví dụ: 'test_ronaldo.jpg')
TEST_IMAGE_PATH = r"C:\Users\truon\Desktop\Python\data_deep_learning_edited\David Beckham\test\aug_16_David Beckham_1.jpg"

# 3. Đường dẫn đến thư mục data (Để lấy lại tên 27 lớp cho đúng thứ tự)
DATA_DIR = r"C:\Users\truon\Desktop\Python\data_deep_learning_edited"

# 4. Cấu hình hệ thống
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 27

def load_class_names(root_dir):
    """Đọc tên các thư mục con để làm nhãn (giống hệt lúc train)"""
    if not os.path.exists(root_dir):
        print(f"Lỗi: Không tìm thấy thư mục data tại {root_dir}")
        print("Bạn cần trỏ đúng đường dẫn để code biết Index 0 là ai, Index 1 là ai...")
        sys.exit()
        
    classes = [d for d in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, d))]
    print(f"--> Đã nạp danh sách {len(classes)} người từ thư mục dữ liệu.")
    return classes

def predict_image(image_path, model, class_names):
    # 1. Tiền xử lý ảnh (Phải giống hệt bước Validation lúc train)
    preprocess = transforms.Compose([
        transforms.Resize((227, 227)),      # Resize về chuẩn SqueezeNet
        transforms.ToTensor(),              # Chuyển thành Tensor
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        # Mở ảnh và convert sang RGB
        img = Image.open(image_path).convert('RGB')
        img_tensor = preprocess(img)
        
        # Tạo thêm chiều batch (Batch size = 1): [3, 227, 227] -> [1, 3, 227, 227]
        img_tensor = img_tensor.unsqueeze(0).to(DEVICE)

    except Exception as e:
        print(f"Lỗi không đọc được ảnh: {e}")
        return

    # 2. Dự đoán
    model.eval() # Chuyển sang chế độ thi (tắt Dropout)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        
        # SqueezeNet output ra (Batch, Classes, 1, 1) -> nắn lại thành (Batch, Classes)
        outputs = outputs.view(1, NUM_CLASSES)
        
        # Tính xác suất (Softmax)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # Lấy Top 3 kết quả cao nhất
        top_prob, top_idx = torch.topk(probabilities, 3)

    # 3. In kết quả đẹp mắt
    print("\n" + "="*30)
    print(f"ẢNH: {os.path.basename(image_path)}")
    print("="*30)
    
    # Kết quả số 1 (Dự đoán chính)
    winner_index = top_idx[0][0].item()
    winner_score = top_prob[0][0].item() * 100
    winner_name = class_names[winner_index]
    
    print(f"DỰ ĐOÁN: {winner_name.upper()}")
    print(f"Độ tin cậy: {winner_score:.2f}%")
    print("-" * 30)
    print("Các khả năng khác:")
    
    # In các khả năng xếp sau (để xem AI có phân vân không)
    for i in range(1, 3):
        idx = top_idx[0][i].item()
        score = top_prob[0][i].item() * 100
        name = class_names[idx]
        print(f"{i+1}. {name}: {score:.2f}%")
    print("="*30 + "\n")

def main():
    # Bước 1: Lấy danh sách tên
    class_names = load_class_names(DATA_DIR)
    
    # Bước 2: Tái tạo mạng SqueezeNet
    print("Đang tải model...")
    model = models.squeezenet1_1(weights=None) # Không cần load weights gốc nữa vì ta sẽ load weights của mình
    
    # Sửa lớp cuối y hệt lúc train
    final_conv = nn.Conv2d(512, NUM_CLASSES, kernel_size=(1,1))
    model.classifier[1] = final_conv
    
    # Load trọng số đã train (best_model_rtx.pth)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model = model.to(DEVICE)
        print("--> Tải model thành công!")
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file model '{MODEL_PATH}'. Hãy kiểm tra lại tên file.")
        return

    # Bước 3: Dự đoán
    if os.path.exists(TEST_IMAGE_PATH):
        predict_image(TEST_IMAGE_PATH, model, class_names)
    else:
        print(f"Lỗi: Không tìm thấy file ảnh tại {TEST_IMAGE_PATH}")
        # Chế độ nhập tay liên tục nếu muốn test nhiều ảnh
        while True:
            path = input("Nhập đường dẫn ảnh khác (hoặc gõ 'exit' để thoát): ").strip('"')
            if path.lower() == 'exit': break
            if os.path.exists(path):
                predict_image(path, model, class_names)
            else:
                print("Không tìm thấy file!")

if __name__ == '__main__':
    main()