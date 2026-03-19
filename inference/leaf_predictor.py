import numpy as np
import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGE_SIZE = 224
CLASS_NAMES = ["leaf", "not_leaf"]

transform = A.Compose([
    A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

def predict_leaf(model, image_path, device, threshold=0.7):

    img = np.array(Image.open(image_path).convert("RGB"))
    input_tensor = transform(image=img)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(input_tensor)
        probs = torch.softmax(out, dim=1)[0]

    leaf_prob = probs[0].item() 
    is_leaf = leaf_prob >= threshold

    return is_leaf, leaf_prob, probs.cpu().numpy()
