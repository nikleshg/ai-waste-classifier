from model.model import get_resnet50
from model.train import train_model
from model.dataset import get_dataloaders

# Dataloaders
train_loader, val_loader, classes = get_dataloaders("data", batch_size=32)

# Model
model = get_resnet50(num_classes=len(classes))

# Train
train_model(model, train_loader, val_loader, epochs=10, lr=1e-4)