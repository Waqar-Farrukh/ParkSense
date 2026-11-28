import numpy as np
import torch
from torch import nn
from torchvision import models
import onnxruntime as ort


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2))

    def forward(self, x):
        return self.net(x)


def build_resnet():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def export(model, ckpt_path, out_path):
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"])
    model.eval()
    dummy = torch.randn(1, 3, 96, 96)
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(model, dummy, out_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, out_path, **kwargs)
    x = torch.randn(8, 3, 96, 96)
    a = model(x).detach().numpy()
    b = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    print(out_path, "max difference vs PyTorch:", float(np.abs(a - b).max()))


export(SmallCNN(), "models/cnn_best.pt", "models/cnn_best.onnx")
export(build_resnet(), "models/resnet18_best.pt", "models/resnet18_best.onnx")
