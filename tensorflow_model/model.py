import tensorflow_hub as hub

def load_model():
    model_url = "https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2"
    model = hub.load(model_url)
    return model
