import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from src.models import get_model
from src.dataset import ImageDataset
from src.utils import load_config, set_seed

def main():
    cfg = load_config("config/config.yaml")
    set_seed(cfg["train"]["seed"])

    transform = transforms.Compose([
        transforms.Resize((cfg["data"]["img_size"], cfg["data"]["img_size"])),
        transforms.ToTensor()
    ])

    dataset = ImageDataset(cfg["data"]["train_dir"], transform)
    loader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=True)

    model = get_model(cfg["model"]["name"], cfg["model"]["num_classes"])
    model.train()

    torch.save(model.state_dict(), "model/model.pt")

if __name__ == "__main__":
    main()
