import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_pil_image, crop as F_crop
import os, random, numpy as np
from sklearn.metrics import accuracy_score, f1_score

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

data_dir = "data"
batch_size = 8
num_epochs = 30
lr = 0.0005
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_train = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

crop_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

class CarPartsDataset(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)
        self.part_classes = set()
        self.ymm_classes = []
        for ymm in sorted(os.listdir(root)):
            ymm_path = os.path.join(root, ymm)
            if not os.path.isdir(ymm_path):
                continue
            self.ymm_classes.append(ymm)
            for part in os.listdir(ymm_path):
                part_path = os.path.join(ymm_path, part)
                if os.path.isdir(part_path):
                    self.part_classes.add(part)

        self.part_classes = sorted(self.part_classes)
        self.ymm_classes = sorted(self.ymm_classes)
        self.part_to_idx = {cls: i for i, cls in enumerate(self.part_classes)}
        self.ymm_to_idx = {cls: i for i, cls in enumerate(self.ymm_classes)}

        self.samples = []
        for ymm in self.ymm_classes:
            ymm_path = os.path.join(root, ymm)
            for part in os.listdir(ymm_path):
                part_path = os.path.join(ymm_path, part)
                if os.path.isdir(part_path):
                    for f in os.listdir(part_path):
                        if f.lower().endswith((".jpg", ".jpeg", ".png")):
                            self.samples.append((
                                os.path.join(part_path, f),
                                self.part_to_idx[part],
                                self.ymm_to_idx[ymm]
                            ))

    def __getitem__(self, idx):
        path, part_label, ymm_label = self.samples[idx]
        img = self.loader(path)
        if self.transform:
            img = self.transform(img)
        return img, (part_label, ymm_label)

    def __len__(self):
        return len(self.samples)

train_dataset = CarPartsDataset(f"{data_dir}/train", transform=transform_train)
val_dataset = CarPartsDataset(f"{data_dir}/val", transform=transform_val)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

num_parts = len(train_dataset.part_classes)
num_ymm = len(train_dataset.ymm_classes)

class MultiTaskNet(nn.Module):
    def __init__(self, num_parts, num_ymm):
        super().__init__()
        base = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        in_features = base.fc.in_features
        self.fc_parts = nn.Linear(in_features, num_parts)
        self.fc_ymm = nn.Linear(in_features, num_ymm)

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        return self.fc_parts(x), self.fc_ymm(x)

model = MultiTaskNet(num_parts, num_ymm).to(device)
detector = fasterrcnn_resnet50_fpn(pretrained=True)
detector.eval()
detector.to(device)

criterion_part = nn.CrossEntropyLoss()
criterion_ymm = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

for epoch in range(num_epochs):
    print(f"\n=== Epoch {epoch+1}/{num_epochs} ===")
    model.train()
    total_loss = 0
    for batch_idx, (imgs, (part_labels, ymm_labels)) in enumerate(train_loader):
        print(f"Training batch {batch_idx+1}/{len(train_loader)}")
        part_labels, ymm_labels = part_labels.to(device), ymm_labels.to(device)
        batch_crops = []

        with torch.no_grad():
            for i, img in enumerate(imgs):
                print(f"Processing image {i+1}/{len(imgs)} in batch", end="\r")
                img_tensor = img.unsqueeze(0).to(device)
                detections = detector(img_tensor)[0]
                scores = detections["scores"]
                boxes = detections["boxes"]
                keep = scores > 0.5
                if keep.sum() > 0:
                    box = boxes[keep][torch.argmax(scores[keep])]
                    xmin, ymin, xmax, ymax = map(int, box.tolist())
                    crop = F_crop(img, ymin, xmin, ymax-ymin, xmax-xmin)
                else:
                    crop = img
                batch_crops.append(crop_transform(to_pil_image(crop)))

        batch_crops = torch.stack(batch_crops).to(device)
        optimizer.zero_grad()
        part_out, ymm_out = model(batch_crops)
        loss = criterion_part(part_out, part_labels) + criterion_ymm(ymm_out, ymm_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    scheduler.step()

    print("Running validation...")
    model.eval()
    all_part_preds, all_part_labels = [], []
    all_ymm_preds, all_ymm_labels = [], []

    with torch.no_grad():
        for batch_idx, (imgs, (part_labels, ymm_labels)) in enumerate(val_loader):
            print(f"Validation batch {batch_idx+1}/{len(val_loader)}")
            part_labels, ymm_labels = part_labels.to(device), ymm_labels.to(device)
            batch_crops = []

            for i, img in enumerate(imgs):
                print(f"Processing validation image {i+1}/{len(imgs)}", end="\r")
                img_tensor = img.unsqueeze(0).to(device)
                detections = detector(img_tensor)[0]
                scores = detections["scores"]
                boxes = detections["boxes"]
                keep = scores > 0.5
                if keep.sum() > 0:
                    box = boxes[keep][torch.argmax(scores[keep])]
                    xmin, ymin, xmax, ymax = map(int, box.tolist())
                    crop = F_crop(img, ymin, xmin, ymax-ymin, xmax-xmin)
                else:
                    crop = img
                batch_crops.append(crop_transform(to_pil_image(crop)))

            batch_crops = torch.stack(batch_crops).to(device)
            part_out, ymm_out = model(batch_crops)
            all_part_preds.extend(torch.argmax(part_out, dim=1).cpu().numpy())
            all_part_labels.extend(part_labels.cpu().numpy())
            all_ymm_preds.extend(torch.argmax(ymm_out, dim=1).cpu().numpy())
            all_ymm_labels.extend(ymm_labels.cpu().numpy())

    part_acc = accuracy_score(all_part_labels, all_part_preds)
    ymm_acc = accuracy_score(all_ymm_labels, all_ymm_preds)
    part_f1 = f1_score(all_part_labels, all_part_preds, average="weighted")
    ymm_f1 = f1_score(all_ymm_labels, all_ymm_preds, average="weighted")
    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | "
          f"Part Acc: {part_acc:.4f}, F1: {part_f1:.4f} | "
          f"YMM Acc: {ymm_acc:.4f}, F1: {ymm_f1:.4f}")

torch.save({
    "model_state": model.state_dict(),
    "part_classes": train_dataset.part_classes,
    "ymm_classes": train_dataset.ymm_classes
}, "car_parts_multitask_objdet.pth")

print("✅ Multi-task model with object detection saved as car_parts_multitask_objdet.pth")
