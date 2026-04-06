from django.shortcuts import render
import torch
from torchvision.models.video import mc3_18, MC3_18_Weights
from django.core.files.storage import FileSystemStorage
import torchvision.transforms as transforms
import torch.nn as nn
import os
import cv2  
import numpy as np


class R3D(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = mc3_18(weights=MC3_18_Weights.DEFAULT)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(features, num_classes)
        self.is_lightweight = False
        self.num_classes = num_classes

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)



checkpoint = torch.load("c3d_model.pth", map_location="cpu")
model = R3D()
model.freeze_backbone()
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to("cpu")
model.eval()


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.43216, 0.394666, 0.37645],
        std=[0.22803, 0.22145, 0.216989]
    ),
])


def extract_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        raise ValueError(f"No frames found in {video_path}")

    indices = np.linspace(0, total - 1, num_frames).astype(int)
    i = 0
    ret = True
    frame_idx = 0
    while ret and frame_idx < len(indices):
        ret, frame = cap.read()
        if i == indices[frame_idx]:
            # Convert BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            frame_idx += 1
        i += 1
    cap.release()


    frames_rgb = []
    for f in frames:
        if len(f.shape) == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB)
        frames_rgb.append(transform(f))  

    video_tensor = torch.stack(frames_rgb).permute(1, 0, 2, 3)
    video_tensor = video_tensor.unsqueeze(0)  # 1, C, T, H, W
    return video_tensor



def index(request):
    result = None
    if request.method == 'POST' and request.FILES.get('video'):
        video_file = request.FILES['video']
        fs = FileSystemStorage()
        filename = fs.save(video_file.name, video_file)
        file_path = fs.path(filename)

        try:
            # Extract frames for R3D
            video_tensor = extract_frames(file_path, num_frames=16)

            with torch.no_grad():
                outputs = model(video_tensor)
                _, predicted = torch.max(outputs, 1)
                result = int(predicted.item())
        except Exception as e:
            result = f"Error: {e}"

        os.remove(file_path)

    return render(request, 'inference/index.html', {'result': result})
