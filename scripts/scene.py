"""Scene type from a ResNet-50 pretrained on Places365."""
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
WEIGHTS_URL = "http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar"
LABELS_URL = "https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class SceneClassifier:
    def __init__(self, device=None):
        MODELS.mkdir(exist_ok=True)
        weights, labels = MODELS / "resnet50_places365.pth.tar", MODELS / "categories_places365.txt"
        if not weights.exists():
            torch.hub.download_url_to_file(WEIGHTS_URL, str(weights))
        if not labels.exists():
            torch.hub.download_url_to_file(LABELS_URL, str(labels))
        # "/a/airfield 0" -> "airfield";  "/p/parking_garage/outdoor 255" -> "parking garage (outdoor)"
        self.names = []
        for line in labels.read_text().splitlines():
            parts = line.split(" ")[0][3:].split("/")
            name = parts[0].replace("_", " ")
            self.names.append(f"{name} ({parts[1].replace('_', ' ')})" if len(parts) > 1 else name)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torchvision.models.resnet50(num_classes=365)
        state = torch.load(str(weights), map_location="cpu", weights_only=True)["state_dict"]
        self.model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, frame_bgr):
        """Returns (scene name, probability) for one BGR frame."""
        h, w = frame_bgr.shape[:2]
        s = 256 / min(h, w)
        img = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        y, x = (img.shape[0] - 224) // 2, (img.shape[1] - 224) // 2
        img = cv2.cvtColor(img[y:y + 224, x:x + 224], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        tensor = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(tensor), dim=1)[0]
        p, i = probs.max(dim=0)
        return self.names[int(i)], float(p)
