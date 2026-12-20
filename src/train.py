from pathlib import Path
import torch 
from torchvision.datasets import CIFAR100
from torchvision.transforms.functional import to_tensor
from torch.utils.data import DataLoader
import torch.nn as nn 
from AutoEncoder import AutoEncoder
import torch.nn.functional as F 

BATCH_SIZE = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 100

data_folder = Path(__file__).resolve().parent.parent / "data" 
data_folder.mkdir(parents=True, exist_ok=True)


train_data = CIFAR100(
    root=data_folder, train=True, download=True, transform=to_tensor
)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

test_data = CIFAR100(
    root=data_folder, download=True, train=False, transform=to_tensor
)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = AutoEncoder().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)


for epoch in range(EPOCHS) : 
    model.train()
    total_loss = 0.0
    for images , labels in train_loader : 
        imgs = images.to(DEVICE)
        optimizer.zero_grad()
        reconstructed = model(imgs)
        loss = F.mse_loss(reconstructed,imgs)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch + 1 }: Loss {total_loss /len(train_loader):.5f}")


saved_model_file = Path(__file__).resolve().parent  / "auto_encoder.pth"
torch.save(model.state_dict() , saved_model_file )


