from .utils import preprocess, postprocess
from PIL import Image
import torch

def stylize(model, image_path, device='cpu'):
    image = Image.open(image_path).convert('RGB')
    input_tensor = preprocess(image, device)
    with torch.no_grad():
        output_tensor = model(input_tensor)
    output_image = postprocess(output_tensor)

    return output_image







