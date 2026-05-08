import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
# CONFIGURATION
BATCH_SIZE    = 64
EPOCHS        = 3
LEARNING_RATE = 0.001
DATA_DIR      = "./mnist_data"          # MNIST saved here

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# (a) DOWNLOAD AND LOAD MNIST
# Normalise pixels from [0,1] to [-1,1]
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

print("[INFO] Downloading / loading MNIST …")
train_dataset = torchvision.datasets.MNIST(
    root=DATA_DIR, train=True,  download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST(
    root=DATA_DIR, train=False, download=True, transform=transform)

train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"[INFO] Training samples : {len(train_dataset):,}")
print(f"[INFO] Test samples     : {len(test_dataset):,}")

# VISUALISE ONE IMAGE PER DIGIT CLASS

def show_sample_digits(dataset):
    class_images = {}
    for img, label in dataset:
        if label not in class_images:
            class_images[label] = img
        if len(class_images) == 10:
            break

    fig, axes = plt.subplots(1, 10, figsize=(15, 2))
    fig.suptitle("MNIST Sample Images – Digits 0 to 9",
                 fontsize=13, fontweight="bold")
    for digit in range(10):
        ax = axes[digit]
        ax.imshow(class_images[digit].squeeze(), cmap="gray")
        ax.set_title(f"Digit {digit}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("mnist_samples.png", dpi=100)
    plt.show()
    print("[INFO] Sample grid saved → mnist_samples.png")

show_sample_digits(train_dataset)
# (b) CNN MODEL DEFINITION
class MNISTClassifier(nn.Module):
    """
    CNN for MNIST digit classification.
    Architecture
    ============
    Input          : (1, 28, 28) grayscale image
    Conv1 (1→16)   : 3×3 kernel, ReLU, MaxPool → (16, 14, 14)
    Conv2 (16→32)  : 3×3 kernel, ReLU, MaxPool → (32,  7,  7)
    Flatten        : 32 × 7 × 7 = 1 568 features
    FC1 (1568→128) : ReLU + Dropout(0.3)
    FC2 (128→10)   : raw logits for 10 digit classes
    """
    def __init__(self):
        super(MNISTClassifier, self).__init__()
        self.conv1   = nn.Conv2d(1,  16, kernel_size=3, padding=1)
        self.conv2   = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool    = nn.MaxPool2d(2, 2)
        self.relu    = nn.ReLU()
        self.fc1     = nn.Linear(32 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2     = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # → (16, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))   # → (32,  7,  7)
        x = x.view(x.size(0), -1)                 # flatten
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)                         # logits


model     = MNISTClassifier().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("\n[INFO] Model summary:")
print(model)
# TRAINING LOOP

def train(model, loader, criterion, optimizer, epochs):
    history = {"loss": [], "accuracy": []}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, pred     = torch.max(outputs, 1)
            correct    += (pred == labels).sum().item()
            total      += labels.size(0)

        epoch_loss = total_loss / len(loader)
        epoch_acc  = 100 * correct / total
        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_acc)
        print(f"  Epoch [{epoch}/{epochs}]  "
              f"Loss: {epoch_loss:.4f}  Accuracy: {epoch_acc:.2f}%")
    return history


print(f"\n[INFO] Training for {EPOCHS} epoch(s) …")
history = train(model, train_loader, criterion, optimizer, EPOCHS)
# EVALUATION

def evaluate(model, loader):
    model.eval()
    correct = 0
    total   = 0
    class_correct = [0] * 10
    class_total   = [0] * 10

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            _, predicted   = torch.max(model(images), 1)
            correct       += (predicted == labels).sum().item()
            total         += labels.size(0)
            for t, p in zip(labels, predicted):
                class_total[t.item()]   += 1
                class_correct[t.item()] += (t == p).item()

    return 100 * correct / total, class_correct, class_total


overall_acc, cls_correct, cls_total = evaluate(model, test_loader)

print(f"\n[RESULT] Overall Test Accuracy: {overall_acc:.2f}%\n")
print(f"{'Digit':<8}{'Correct':<10}{'Total':<10}{'Accuracy':>10}")
print("-" * 40)
for i in range(10):
    acc = 100 * cls_correct[i] / cls_total[i]
    print(f"  {i:<6}{cls_correct[i]:<10}{cls_total[i]:<10}{acc:>9.2f}%")

# PLOT TRAINING CURVES

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("MNIST CNN – Training Curves", fontsize=13, fontweight="bold")

ax1.plot(range(1, EPOCHS + 1), history["loss"], marker="o", color="steelblue")
ax1.set_title("Training Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.grid(True, linestyle="--", alpha=0.6)

ax2.plot(range(1, EPOCHS + 1), history["accuracy"], marker="s",
         color="darkorange")
ax2.set_title("Training Accuracy")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_ylim([0, 100])
ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("mnist_training_curves.png", dpi=100)
plt.show()
print("[INFO] Training curves saved → mnist_training_curves.png")

# SHOW PREDICTIONS ON SAMPLE TEST IMAGES

def show_predictions(model, dataset, n=20):
    model.eval()
    images, labels = zip(*[dataset[i] for i in range(n)])
    images_t = torch.stack(images).to(DEVICE)

    with torch.no_grad():
        _, preds = torch.max(model(images_t), 1)

    fig, axes = plt.subplots(2, 10, figsize=(18, 4))
    fig.suptitle("Test Predictions  (Green = Correct   Red = Wrong)",
                 fontsize=12, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(), cmap="gray")
        pred  = preds[i].item()
        truth = labels[i]
        ax.set_title(f"P:{pred} T:{truth}", fontsize=8,
                     color="green" if pred == truth else "red")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("mnist_predictions.png", dpi=100)
    plt.show()
    print("[INFO] Predictions grid saved → mnist_predictions.png")

show_predictions(model, test_dataset)

torch.save(model.state_dict(), "mnist_cnn.pth")
print("[INFO] Model weights saved → mnist_cnn.pth")
