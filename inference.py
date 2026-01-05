import torch
from torchvision import transforms
from src.models import get_model
from src.dataset import ImageDataset
from src.utils import load_config

def main():
    cfg = load_config("config/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(cfg["model"]["name"], cfg["model"]["num_classes"])
    model.load_state_dict(torch.load("model/model.pt", map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((cfg["data"]["img_size"], cfg["data"]["img_size"])),
        transforms.ToTensor()
    ])

    dataset = ImageDataset(cfg["data"]["test_dir"], transform)

    with torch.no_grad():
        for img in dataset:
            img = img.unsqueeze(0).to(device)
            _ = model(img)

if __name__ == "__main__":
    main()
