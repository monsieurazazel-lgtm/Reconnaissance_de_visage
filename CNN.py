from xml.parsers.expat import model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


class FaceDataset(Dataset):
    """CroppedYale人脸数据集"""

    def __init__(
        self, root_dir, split="train", transform=None, random_seed=42
    ):  # 添加seed参数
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
            images = sorted([f for f in subject_dir.glob("*.pgm") if f.is_file()])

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

            # 使用固定种子
            np.random.seed(random_seed + subject_id)  # ✅ 每个subject用不同但固定的seed
            indices = np.random.permutation(n)

            if split == "train":
                split_idx = int(n * 0.7)
                paths = [images[i] for i in indices[:split_idx]]
            elif split == "val":
                train_idx = int(n * 0.7)
                val_idx = int(n * 0.85)
                paths = [images[i] for i in indices[train_idx:val_idx]]
            else:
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

    def get_conv_features(self, x, layer_idx=0):
        """提取指定卷积层的特征图"""
        conv_layers = [m for m in self.features if isinstance(m, nn.Conv2d)]

        if layer_idx >= len(conv_layers):
            layer_idx = len(conv_layers) - 1

        for i, layer in enumerate(self.features):
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                if layer_idx == 0:
                    return x
                layer_idx -= 1

        return x


# ============================================================
# 可视化函数
# ============================================================


def plot_training_curves(
    train_losses, train_accs, val_accs, save_path="training_curves.png"
):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_losses) + 1)

    # Loss曲线
    ax1.plot(epochs, train_losses, "b-", linewidth=2, label="Train Loss")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training Loss vs Epoch", fontsize=14, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy曲线
    ax2.plot(epochs, train_accs, "b-", linewidth=2, label="Train Accuracy")
    ax2.plot(epochs, val_accs, "r-", linewidth=2, label="Val Accuracy")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Accuracy vs Epoch", fontsize=14, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✓ Training curves saved to {save_path}")
    plt.show()


def plot_confusion_matrix(
    model,
    data_loader,
    device,
    num_classes,
    class_names=None,
    save_path="confusion_matrix.png",
):
    """绘制混淆矩阵"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            logits, _ = model(images)
            _, predicted = torch.max(logits, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    # 计算每个类别的准确率
    class_accuracies = cm.diagonal() / cm.sum(axis=1)

    # 绘制混淆矩阵
    fig, ax = plt.subplots(figsize=(14, 12))

    # 使用seaborn绘制热力图
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        cmap="Blues",
        square=True,
        cbar_kws={"label": "Count"},
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix (Total Samples: {len(all_labels)})",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    # 添加统计信息
    accuracy = 100 * np.trace(cm) / np.sum(cm)
    textstr = f"Overall Accuracy: {accuracy:.2f}%\n"
    textstr += f"Mean Class Accuracy: {100*np.mean(class_accuracies):.2f}%"

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    ax.text(
        0.02,
        0.98,
        textstr,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=props,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✓ Confusion matrix saved to {save_path}")
    plt.show()

    # 打印表现最差的类别
    print("\n=== Top 5 worst performing classes ===")
    worst_indices = np.argsort(class_accuracies)[:5]
    for idx in worst_indices:
        print(
            f"  Class {idx}: {class_accuracies[idx]*100:.2f}% "
            f"({cm[idx, idx]}/{cm[idx].sum()} correct)"
        )


def visualize_conv_features(
    model, data_loader, device, layer_idx=0, num_images=3, save_path="conv_features.png"
):
    """可视化卷积层特征图"""
    model.eval()

    # 获取几张测试图像
    images_list = []
    count = 0
    for images, _ in data_loader:
        for img in images:
            images_list.append(img)
            count += 1
            if count >= num_images:
                break
        if count >= num_images:
            break

    if len(images_list) == 0:
        print("No images found!")
        return

    # 准备绘图
    conv_layers = [m for m in model.features if isinstance(m, nn.Conv2d)]
    num_filters_to_show = min(16, conv_layers[layer_idx].out_channels)

    fig = plt.figure(figsize=(18, 4 * num_images))

    for img_idx, img in enumerate(images_list):
        img_tensor = img.unsqueeze(0).to(device)

        with torch.no_grad():
            features = model.get_conv_features(img_tensor, layer_idx)

        features = features.squeeze(0).cpu().numpy()

        # 显示原图
        ax = plt.subplot(
            num_images, num_filters_to_show + 1, img_idx * (num_filters_to_show + 1) + 1
        )
        ax.imshow(img.squeeze().numpy(), cmap="gray")
        ax.set_title(f"Original Image {img_idx+1}", fontsize=10, fontweight="bold")
        ax.axis("off")

        # 显示特征图
        for filter_idx in range(num_filters_to_show):
            ax = plt.subplot(
                num_images,
                num_filters_to_show + 1,
                img_idx * (num_filters_to_show + 1) + filter_idx + 2,
            )

            feature_map = features[filter_idx]

            # 归一化到0-1
            feature_map = (feature_map - feature_map.min()) / (
                feature_map.max() - feature_map.min() + 1e-8
            )

            ax.imshow(feature_map, cmap="viridis")
            ax.set_title(f"Filter {filter_idx+1}", fontsize=8)
            ax.axis("off")

    plt.suptitle(
        f"Convolutional Layer {layer_idx+1} Feature Maps",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✓ Conv features saved to {save_path}")
    plt.show()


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

    # 用于记录训练曲线
    train_losses = []
    train_accs = []
    val_accs = []

    # 训练
    best_val_acc = 0
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch_ce(
            model, train_loader, criterion, optimizer, DEVICE
        )

        val_acc = validate_with_classifier(model, val_loader, DEVICE)

        # 记录数据
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc:    {val_acc:.2f}%")

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_face_model.pth")
            print(f"  ✓ already saved best model (Val Acc: {val_acc:.2f}%)")

        if val_acc >= 98:
            print(f"\nreach 95% accuracy, stop training.")
            break

    # ============================================================
    # 可视化1: 训练曲线
    # ============================================================
    print("\n===== Plotting training curves =====")
    plot_training_curves(train_losses, train_accs, val_accs)

    # 测试
    print("\n===== final test =====")

    model_path = Path("best_face_model.pth")
    if not model_path.exists():
        print(f"警告：模型文件 {model_path} 不存在！")
        print("使用当前训练的模型进行测试...")
    else:
        model.load_state_dict(torch.load("best_face_model.pth"))
        print("already load best model for testing.")

    test_acc = validate_with_classifier(model, test_loader, DEVICE)
    print(f"\nAccuracy of the test set: {test_acc:.2f}%")

    # ============================================================
    # 可视化2: 混淆矩阵
    # ============================================================
    print("\n===== Plotting confusion matrix =====")
    plot_confusion_matrix(model, test_loader, DEVICE, num_classes)


if __name__ == "__main__":
    main()
