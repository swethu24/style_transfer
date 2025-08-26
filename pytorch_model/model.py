import torch
from .transformer_net import TransformerNet

model_path = "pytorch_model/mosaic.pth"


def load_model(model_path = "pytorch_model/mosaic.pth", device='cpu'):
    model = TransformerNet()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    return model


