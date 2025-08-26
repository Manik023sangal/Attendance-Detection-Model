import os, torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*6*6, 128), nn.ReLU(),
            nn.Linear(128, 7)
        )
    def forward(self, x): return self.fc(self.conv(x))

def main(data_root, epochs, model_out):
    transform = transforms.Compose([transforms.Grayscale(), transforms.Resize((48,48)), transforms.ToTensor()])
    dataset = datasets.ImageFolder(root=data_root, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    for e in range(epochs):
        for X, y in loader:
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        print(f"Epoch {e+1}/{epochs} loss={loss.item():.4f}")
    torch.save(model.state_dict(), model_out)
    print(f"Saved emotion model at {model_out}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--model_out', required=True)
    args = ap.parse_args()
    main(args.data_root, args.epochs, args.model_out)
