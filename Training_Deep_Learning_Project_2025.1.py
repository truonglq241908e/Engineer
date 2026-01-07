import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import os
import copy
import time
import sys
import math
import matplotlib.pyplot as plt  

# --- CẤU HÌNH ---
DATA_DIR = r"C:\Users\truon\Desktop\Python\data_deep_learning_edited"
NUM_CLASSES = 27
BATCH_SIZE = 32
NUM_EPOCHS = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- DATASET ---
class MyCustomStructureDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.classes = [d for d in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, d))]
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name, split)
            if not os.path.isdir(class_dir): continue
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.samples.append((os.path.join(class_dir, img_name), self.class_to_idx[class_name]))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform: image = self.transform(image)
            return image, label
        except: return torch.zeros(3, 227, 227), label

def main():
    torch.backends.cudnn.benchmark = True 
    print(f"Thiết bị: {torch.cuda.get_device_name(0)}")

    # 1. TĂNG CƯỜNG DỮ LIỆU
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(227, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
        ]),
        'test': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(227),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: MyCustomStructureDataset(DATA_DIR, split=x, transform=data_transforms[x]) for x in ['train', 'test']}
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True, 
                      num_workers=4, pin_memory=True, persistent_workers=True)
        for x in ['train', 'test']
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
    
    # 2. SETUP MODEL
    model = models.squeezenet1_1(weights='DEFAULT')
    for i, param in enumerate(model.features.parameters()):
        if i < 8: param.requires_grad = False
        else: param.requires_grad = True
            
    final_conv = nn.Conv2d(512, NUM_CLASSES, kernel_size=(1,1))
    nn.init.normal_(final_conv.weight, mean=0.0, std=0.01)
    nn.init.zeros_(final_conv.bias)
    model.classifier[1] = final_conv
    model.classifier[0] = nn.Dropout(p=0.6)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0005, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # --- KHỞI TẠO BIẾN LƯU LỊCH SỬ ĐỂ VẼ BIỂU ĐỒ ---
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }

    # TRAINING LOOP
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    print("\n>>> BẮT ĐẦU TRAINING (CÓ VẼ BIỂU ĐỒ) <<<")
    
    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        
        for phase in ['train', 'test']:
            if phase == 'train': model.train()
            else: model.eval()

            running_loss = 0.0
            running_corrects = 0
            total_batches = len(dataloaders[phase])

            for i, (inputs, labels) in enumerate(dataloaders[phase]):
                inputs = inputs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    outputs = outputs.view(inputs.size(0), NUM_CLASSES)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                if (i + 1) % 10 == 0 or (i + 1) == total_batches:
                    sys.stdout.write(f"\r   [{phase}] {(i+1)/total_batches*100:.0f}% | Loss: {loss.item():.4f}")
                    sys.stdout.flush()

            if phase == 'train': scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            
            # --- LƯU LẠI KẾT QUẢ ĐỂ VẼ ---
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

            print(f'\n   --> {phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'best_model_rtx.pth')
                print(f"   (***) KỶ LỤC MỚI: {best_acc:.4f}")

    print(f'\nHoàn tất! Độ chính xác Test cao nhất: {best_acc:.4f}')

    # --- PHẦN VẼ BIỂU ĐỒ (VISUALIZATION) ---
    print("Đang vẽ biểu đồ báo cáo...")
    
    # 1. Vẽ biểu đồ Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_acc'], label='Train Accuracy', color='blue', linewidth=2)
    plt.plot(history['val_acc'], label='Test Accuracy', color='orange', linewidth=2)
    plt.title('BIỂU ĐỒ ĐỘ CHÍNH XÁC (ACCURACY)')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('bieu_do_accuracy.png') 
    print("- Đã lưu: bieu_do_accuracy.png")

    # 2. Vẽ biểu đồ Loss
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss', color='blue', linewidth=2)
    plt.plot(history['val_loss'], label='Test Loss', color='red', linewidth=2)
    plt.title('BIỂU ĐỒ MẤT MÁT (LOSS)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('bieu_do_loss.png') 
    print("- Đã lưu: bieu_do_loss.png")
    

if __name__ == '__main__':
    main()