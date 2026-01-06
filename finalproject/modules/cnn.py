import os
import torch
import torch.nn as nn
from tqdm import tqdm

# Convolutional Neural Network Architecture
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_block(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# Training Pipeline 
def train_cnn(
    model,
    train_loader,
    test_loader,
    epochs,
    device,
    criterion,
    optimizer,
    save_dir="model_checkpoints",
    save_every=10,
):
    os.makedirs(save_dir, exist_ok=True)

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }

    for epoch in range(epochs):

        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]")

        for X, y in train_bar:
            X = X.to(device)
            y = y.to(device).long()

            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

            train_bar.set_postfix(loss=loss.item(), acc=100 * correct / total)

        train_loss /= len(train_loader)
        train_acc = 100 * correct / total

        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0

        test_bar = tqdm(test_loader, desc=f"Epoch {epoch+1}/{epochs} [EVAL]")

        with torch.no_grad():
            for X, y in test_bar:
                X = X.to(device)
                y = y.to(device).long()

                outputs = model(X)
                loss = criterion(outputs, y)

                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == y).sum().item()
                total += y.size(0)

                test_bar.set_postfix(loss=loss.item(), acc=100 * correct / total)

        test_loss /= len(test_loader)
        test_acc = 100 * correct / total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(
            f"\nEpoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%"
        )

        if (epoch + 1) % save_every == 0:
            checkpoint_path = os.path.join(save_dir, f"cnn_epoch_{epoch+1}.pth")

            # Save Model checkpoints
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                },
                checkpoint_path,
            )

    return model, history
