from fastapi import FastAPI, UploadFile, File
import uvicorn
import torch
from torchvision import models, transforms
from PIL import Image
import io

# --------- LOAD MODEL ---------
checkpoint = torch.load("car_parts_multitask.pth", map_location="cpu")
part_classes = checkpoint["part_classes"]
ymm_classes = checkpoint["ymm_classes"]

class MultiTaskNet(torch.nn.Module):
    def __init__(self, num_parts, num_ymm):
        super().__init__()
        base = models.resnet18(pretrained=False)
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

# --------- TRANSFORM ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --------- API ---------------
app = FastAPI()

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        part_out, ymm_out = model(img_t)
        part_idx = part_out.argmax(1).item()
        ymm_idx = ymm_out.argmax(1).item()

    return {
        "part": part_classes[part_idx],
        "year_make_model": ymm_classes[ymm_idx]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
