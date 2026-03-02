import os
import cv2
import torch

from model import MedicalCNN
from uncertainty import mc_dropout_prediction
from gradcam import generate_gradcam
from doctor_interface import doctor_review
from utils import load_image
from torchvision import transforms
from PIL import Image

# Load model
model = MedicalCNN()

# Load image
image = load_image("data/sample_image.png")

# Get AI Prediction + Uncertainty
mean_pred, uncertainty = mc_dropout_prediction(model, image)
predicted_class = mean_pred.argmax().item()

# Generate GradCAM
cam = generate_gradcam(model, image, predicted_class)

# Save heatmap
os.makedirs("outputs", exist_ok=True)

# Load original image again (for overlay)
original = cv2.imread("data/sample_image.png")
original = cv2.resize(original, (28, 28))

# Resize cam to match image size
cam_resized = cv2.resize(cam, (28, 28))
cam_resized = (cam_resized * 255).astype('uint8')

heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)

# Overlay heatmap on original image
overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

cv2.imwrite("outputs/gradcam_overlay.png", overlay)

print("GradCAM overlay saved in outputs/ folder.")

print("GradCAM saved in outputs/ folder.")

# Doctor Review
final_decision = doctor_review(mean_pred, uncertainty)

print("\nFinal Diagnosis:", final_decision)

if predicted_class == 1:
    print("AI Suggests: Potential Malignant Pattern Detected")
else:
    print("AI Suggests: Likely Benign Pattern")

from doctor_interface import calculate_disagreement
calculate_disagreement()

