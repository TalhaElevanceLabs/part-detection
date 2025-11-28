import torch
from torchvision import models, transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import nms
from PIL import Image
import torch.nn.functional as F
import os

# ----------------- Load Multi-Task Classification Model -----------------
checkpoint = torch.load("car_parts_multitask.pth", map_location="cpu")
part_classes = checkpoint["part_classes"]
ymm_classes = checkpoint["ymm_classes"]

class MultiTaskNet(torch.nn.Module):
    def __init__(self, num_parts, num_ymm):
        super().__init__()
        base = models.resnet50(pretrained=False)
        self.backbone = torch.nn.Sequential(*list(base.children())[:-1])
        in_features = base.fc.in_features
        self.fc_parts = torch.nn.Linear(in_features, num_parts)
        self.fc_ymm = torch.nn.Linear(in_features, num_ymm)
    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        return self.fc_parts(x), self.fc_ymm(x)

model = MultiTaskNet(len(part_classes), len(ymm_classes))
model.load_state_dict(checkpoint["model_state"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ----------------- Load Pretrained Object Detection Model -----------------
device = torch.device("cpu")
detector = fasterrcnn_resnet50_fpn(pretrained=True)
detector.eval()
detector.to(device)

# ----------------- Prediction Function -----------------
def predict(image_path, topk=3, conf_thresh=0.5):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transforms.ToTensor()(img).unsqueeze(0)

    # ---------- Object Detection ----------
    with torch.no_grad():
        detections = detector(img_tensor)[0]
        scores = detections["scores"]
        boxes = detections["boxes"]
        keep = scores > conf_thresh
        boxes = boxes[keep]
        scores = scores[keep]

        # If multiple boxes, keep the highest score
        if len(scores) > 0:
            boxes = boxes[torch.argmax(scores)].unsqueeze(0)
        else:
            # fallback to full image if nothing detected
            boxes = torch.tensor([[0,0,img.width,img.height]], dtype=torch.float32)

    # Crop the detected box
    cropped_imgs = []
    for box in boxes:
        xmin, ymin, xmax, ymax = map(int, box.tolist())
        crop = img.crop((xmin, ymin, xmax, ymax))
        crop_t = transform(crop).unsqueeze(0)
        cropped_imgs.append(crop_t)
    cropped_imgs = torch.cat(cropped_imgs, dim=0)

    # ---------- Classification ----------
    with torch.no_grad():
        part_logits, ymm_logits = model(cropped_imgs)
        part_probs = F.softmax(part_logits, dim=1)
        ymm_probs = F.softmax(ymm_logits, dim=1)

    # Get top-k predictions
    part_topk = torch.topk(part_probs, k=min(topk, len(part_classes)))
    ymm_topk = torch.topk(ymm_probs, k=min(topk, len(ymm_classes)))

    part_results = [{"part": part_classes[idx], "confidence": float(conf)} 
                    for idx, conf in zip(part_topk.indices[0], part_topk.values[0])]
    ymm_results = [{"year_make_model": ymm_classes[idx], "confidence": float(conf)} 
                   for idx, conf in zip(ymm_topk.indices[0], ymm_topk.values[0])]

    return {"part_predictions": part_results, "ymm_predictions": ymm_results}

# ----------------- Loop Over Folder -----------------
if __name__ == "__main__":
    test_folder = "test"
    for filename in os.listdir(test_folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            image_path = os.path.join(test_folder, filename)
            results = predict(image_path)
            print(f"\n===== Predictions for {filename} =====")
            print("Part Predictions:")
            for r in results["part_predictions"]:
                print(f"{r['part']} - {r['confidence']*100:.2f}%")
            print("Year-Make-Model Predictions:")
            for r in results["ymm_predictions"]:
                print(f"{r['year_make_model']} - {r['confidence']*100:.2f}%")
