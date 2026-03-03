import os
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
import matplotlib.pyplot as plt

model = AutoModelForImageSegmentation.from_pretrained(
    "zhengpeng7/BiRefNet_lite", trust_remote_code=True
)

torch.set_float32_matmul_precision(["high", "highest"][0])
model.to("cpu")
model.eval()
# model.half()


def extract_object(model, imagepath):
    # Data settings
    image_size = (1024, 1024)
    transform_image = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    image = Image.open(imagepath).convert("RGB")
    input_images = transform_image(image).unsqueeze(0).to("cpu")

    # Prediction
    with torch.no_grad():
        preds = model(input_images)[-1].sigmoid().cpu()
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(image.size)
    image.putalpha(mask)
    return image, mask


# print number of parameters
num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters: {num_params}")

for filename in os.listdir("./images"):
    print(filename)
    image, mask = extract_object(model, imagepath=f"./images/{filename}")
    image.save(f"./outputs/{filename}")
