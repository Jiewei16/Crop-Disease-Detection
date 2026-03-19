import torch
import torch.nn.functional as F
import cv2
import numpy as np

from inference.preprocess import preprocess_image
from inference.grad_cam import GradCAM, crop_using_cam

def predict_with_attention(
    model,
    idx_to_class,
    image_path,
    device,
    topk=3,
    cam_threshold=0.58
):
    # ORIGINAL PREDICTION
    img_t, raw_bgr = preprocess_image(image_path)
    img_t = img_t.to(device)

    with torch.no_grad():
        logits = model(img_t)
        probs = F.softmax(logits, dim=1)[0]

    class_idx = probs.argmax().item()

    original_preds = [
        (idx_to_class[int(i)], probs[i].item())
        for i in torch.topk(probs, topk).indices
    ]

    # GRAD-CAM
    cam_gen = GradCAM(model, model.layer4[-1])
    cam, _ = cam_gen.generate_cam(img_t, class_idx)

    # CROP
    cropped_bgr = crop_using_cam(raw_bgr, cam, cam_threshold)

    # RE-PREDICT
    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    cropped_rgb = cv2.resize(cropped_rgb, (224, 224))
    cropped_rgb = cropped_rgb.astype("float32") / 255.0

    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std  = np.array([0.229, 0.224, 0.225], np.float32)
    cropped_rgb = (cropped_rgb - mean) / std
    cropped_rgb = cropped_rgb.transpose(2, 0, 1)

    cropped_t = torch.tensor(cropped_rgb).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits2 = model(cropped_t)
        probs2 = F.softmax(logits2, dim=1)[0]

    attention_preds = [
        (idx_to_class[int(i)], probs2[i].item())
        for i in torch.topk(probs2, topk).indices
    ]

    return {
        "original": original_preds,
        "attention": attention_preds,
        "cam": cam,
        "raw_image": raw_bgr,
        "cropped_image": cropped_bgr
    }