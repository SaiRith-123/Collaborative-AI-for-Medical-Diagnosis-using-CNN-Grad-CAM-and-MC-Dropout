print("UTILS FILE LOADED")

import torch
from torchvision import transforms
from PIL import Image

def load_image(path):

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    image = Image.open(path).convert("L")
    image = transform(image)
    image = image.unsqueeze(0)

    return image