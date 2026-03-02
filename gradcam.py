import torch
import torch.nn.functional as F
import cv2
import numpy as np

def generate_gradcam(model, image, target_class):
    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    handle_fw = model.conv2.register_forward_hook(forward_hook)
    handle_bw = model.conv2.register_backward_hook(backward_hook)

    output = model(image)
    model.zero_grad()
    output[0, target_class].backward()

    grad = gradients[0]
    act = activations[0]

    weights = grad.mean(dim=[2,3], keepdim=True)
    cam = (weights * act).sum(dim=1).squeeze()

    cam = F.relu(cam)
    cam = cam / cam.max()

    handle_fw.remove()
    handle_bw.remove()

    return cam.detach().numpy()