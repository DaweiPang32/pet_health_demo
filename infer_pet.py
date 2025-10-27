import torch
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

ckpt = torch.load("pet_resnet50.pt", map_location="cpu")
classes = ckpt["classes"]

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(ckpt["model"])
model.eval()

tf = T.Compose([
    T.Resize((256,256)),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def predict(img_path, k=3):
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    topk = torch.topk(prob, k)
    return [(classes[i], float(prob[i])) for i in topk.indices]
