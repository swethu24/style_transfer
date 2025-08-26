import tensorflow as tf
from PIL import Image
import numpy as np
from tensorflow_model.utils import preprocess, postprocess

def stylize(model, content_path, style_path):
    # Step 1: Load and preprocess images
    content_image = preprocess(content_path)
    style_image = preprocess(style_path)

    # Step 2: Run inference
    outputs = model(tf.constant(content_image), tf.constant(style_image))
    stylized_image = outputs[0]

    # Step 3: Postprocess and return
    return postprocess(stylized_image)
