from xml.parsers.expat import model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from pathlib import Path
import numpy as np
import cv2


class FaceDataset(Dataset):
    """CroppedYale人脸数据集"""

    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split

        self.image_paths = []
        self.labels = []

        subject_dirs = sorted(
            [
                d
                for d in self.root_dir.iterdir()
                if d.is_dir() and d.name.startswith("yaleB")
            ]
        )

        self.subject_to_id = {d.name: i for i, d in enumerate(subject_dirs)}

        for subject_id, subject_dir in enumerate(subject_dirs):
            # 获取所有.pgm图像，排除.info和特殊文件
            images = sorted([f for f in subject_dir.glob("*.pgm") if f.is_file()])

            # 过滤掉尺寸不符的图像（只保留192x168的图像）
            valid_images = []
            for img_path in images:
                try:
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if img is not None and img.shape == (192, 168):
                        valid_images.append(img_path)
                except:
                    continue

            images = valid_images
            n = len(images)
            if n < 7:
                continue

            # ============================================================
            # 改进：随机打乱后再划分，而不是按顺序
            # ============================================================
            indices = np.random.permutation(n)

            if split == "train":
                split_idx = int(n * 0.7)
                paths = [images[i] for i in indices[:split_idx]]
            elif split == "val":
                train_idx = int(n * 0.7)
                val_idx = int(n * 0.85)
                paths = [images[i] for i in indices[train_idx:val_idx]]
            else:  # split == "test"
                test_idx = int(n * 0.85)
                paths = [images[i] for i in indices[test_idx:]]
            for path in paths:
                self.image_paths.append(path)
                self.labels.append(subject_id)

        self.label_to_indices = {}
        for idx, label in enumerate(self.labels):
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img).unsqueeze(0)

        return img, label


class FaceFeatureExtractor(nn.Module):
    """特征提取网络"""

    def __init__(self, num_classes=None, feature_dim=128):
        super(FaceFeatureExtractor, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.feature_proj = nn.Sequential(
            nn.Linear(256, feature_dim),
            nn.BatchNorm1d(feature_dim),
        )

        self.num_classes = num_classes
        if num_classes is not None:
            self.classifier = nn.Linear(feature_dim, num_classes)
        else:
            self.classifier = None

    def forward(self, x, return_features=False):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        feat = self.feature_proj(feat)

        if return_features:
            return feat

        if self.num_classes is not None:
            logits = self.classifier(feat)
            return logits, feat
        else:
            return feat


def train_epoch_ce(model, train_loader, criterion, optimizer, device):
    """仅使用CE Loss训练"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits, _ = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(logits.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


# def validate_with_train_reference(model, val_loader, train_loader, device):
#     """
#     改进的验证函数
#     使用训练集作为参考，在特征空间中进行1-NN分类
#     """
#     model.eval()

#     # 获取训练集的所有特征和标签
#     train_features = []
#     train_labels = []

#     with torch.no_grad():
#         for images, labels in train_loader:
#             images = images.to(device)
#             features = model(images, return_features=True)
#             train_features.append(features.cpu().numpy())
#             train_labels.extend(labels.numpy())

#     train_features = np.vstack(train_features)
#     train_labels = np.array(train_labels)

#     # 获取验证集的特征和标签
#     val_features = []
#     val_labels = []

#     with torch.no_grad():
#         for images, labels in val_loader:
#             images = images.to(device)
#             features = model(images, return_features=True)
#             val_features.append(features.cpu().numpy())
#             val_labels.extend(labels.numpy())

#     val_features = np.vstack(val_features)
#     val_labels = np.array(val_labels)

#     # 对每个验证样本，在训练集中找最近邻
#     correct = 0
#     for i, val_feat in enumerate(val_features):
#         distances = np.linalg.norm(train_features - val_feat, axis=1)
#         nearest_idx = np.argmin(distances)
#         if train_labels[nearest_idx] == val_labels[i]:
#             correct += 1

#     accuracy = 100 * correct / len(val_labels)
#     return accuracy


def validate_with_classifier(model, val_loader, device):
    """直接使用分类头进行验证"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits, _ = model(images)
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return accuracy


def main():
    DATASET_ROOT = Path("DATA/CroppedYale/CroppedYale")
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 50
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FEATURE_DIM = 128

    print(f"使用设备: {DEVICE}\n")

    # 创建数据集
    train_dataset = FaceDataset(DATASET_ROOT, split="train")
    val_dataset = FaceDataset(DATASET_ROOT, split="val")
    test_dataset = FaceDataset(DATASET_ROOT, split="test")

    print(f"dataset split：")
    print(f"  train (70%): {len(train_dataset)} images")
    print(f"  val (15%):    {len(val_dataset)} images")
    print(f"  test (15%):    {len(test_dataset)} images")
    print(f"  category:         {len(train_dataset.subject_to_id)}\n")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 创建模型
    num_classes = len(train_dataset.subject_to_id)
    model = FaceFeatureExtractor(num_classes=num_classes, feature_dim=FEATURE_DIM).to(
        DEVICE
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"the number of parameters: {total_params:,}\n")

    # 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    # 训练
    best_val_acc = 0
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch_ce(
            model, train_loader, criterion, optimizer, DEVICE
        )

        # 改进的验证方式
        # val_acc = validate_with_train_reference(model, val_loader, train_loader, DEVICE)
        val_acc = validate_with_classifier(model, val_loader, DEVICE)

        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc:    {val_acc:.2f}%")

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_face_model.pth")
            print(f"  ✓ already saved best model (Val Acc: {val_acc:.2f}%)")

        if val_acc >= 95:
            print(f"\nreach 95% accuracy, stop training.")
            break

    # 测试
    print("\n===== final test =====")

    # 检查模型文件是否存在
    model_path = Path("best_face_model.pth")
    if not model_path.exists():
        print(f"警告：模型文件 {model_path} 不存在！")
        print("使用当前训练的模型进行测试...")
    else:
        model.load_state_dict(torch.load("best_face_model.pth"))
        print("already load best model for testing.")

    # # 测试：使用训练集作为参考
    # test_acc = validate_with_train_reference(model, test_loader, train_loader, DEVICE)
    # 测试：使用分类头直接预测
    test_acc = validate_with_classifier(model, test_loader, DEVICE)
    print(f"\nAccuracy of the test set: {test_acc:.2f}%")


if __name__ == "__main__":
    main()
