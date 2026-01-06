import torch
import torch.nn as nn
from tqdm import tqdm
import os

# Transformer Based Encoder Network
class Transformer(nn.Module):
    def __init__(
        self,
        input_dim=15,
        num_classes=6,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.1,
    ):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, 64)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_out = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.input_fc(x)
        x = self.transformer(x)
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        x = self.fc_out(x)
        return x

# Training Pipeline
def train_transformer(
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
        train_loss, correct, total = 0, 0, 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]")

        for X, y in train_bar:
            X, y = X.to(device), y.to(device).long()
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

        train_acc = 100 * correct / total
        train_loss /= len(train_loader)

        model.eval()
        test_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device).long()
                outputs = model(X)
                loss = criterion(outputs, y)
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == y).sum().item()
                total += y.size(0)
        test_acc = 100 * correct / total
        test_loss /= len(test_loader)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(
            f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%"
        )

        if (epoch + 1) % save_every == 0:
            checkpoint_path = os.path.join(save_dir, f"transformer_epoch_{epoch+1}.pth")

            # Saving Model Checkpoints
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
