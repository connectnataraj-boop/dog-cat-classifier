# Dog vs Cat Image Classifier

> **Transfer Learning · ResNet18 · PyTorch · Computer Vision**


A complete end-to-end deep learning project that classifies images as **Dog** or **Cat**.  
The project went through two real stages — a custom CNN built from scratch, then transfer learning  
with pretrained ResNet18 — including finding and fixing 10 real bugs along the way.

---

## 📌 Table of Contents

- [Project Journey](#-project-journey)
- [Project Structure](#-project-structure)
- [Dataset & Known Issues](#-dataset--known-issues)
- [Model Architecture](#-model-architecture)
- [Key Concepts Used](#-key-concepts-used)
- [Full Corrected Code](#-full-corrected-code)
- [Training Strategy](#-training-strategy)
- [Visualization](#-visualization)
- [Results](#-results)
- [Bugs Found & Fixed](#-bugs-found--fixed)
- [Setup Instructions](#-setup-instructions)
- [Requirements](#-requirements)
- [gitignore](#-gitignore)
- [Key Learnings](#-key-learnings)
- [Interview Questions](#-interview-questions-to-prepare)
- [Author](#-author)

---

## 📌 Project Journey

### Stage 1 — Custom CNN from Scratch ❌

- Designed a CNN manually with Conv2D → ReLU → MaxPool → Fully Connected layers
- Trained on PetImages dataset from random weight initialization
- **Problem:** Accuracy was low (~60–65%)
- **Root cause:** Not enough model depth, no pretrained features, limited dataset size for training from scratch

### Stage 2 — Transfer Learning with ResNet18 ✅

- Loaded `ResNet18` pretrained on ImageNet (1.2M images, 1000 classes)
- Froze all base layers to protect pretrained knowledge
- Replaced FC layer with custom head: `Dropout(0.4) → Linear(512 → 2)`
- Two-phase fine-tuning: unfroze `layer4` at epoch 5 with lower learning rate
- Used `AdamW` optimizer with weight decay instead of plain Adam
- **Result:** Accuracy improved significantly — model learned to generalize

---

## 📂 Project Structure

```
dog-cat-classifier/
│
├── data/                              # Dataset (NOT committed — see below)
│   └── PetImages/
│       ├── Dog/                       # ~12,500 dog images
│       └── Cat/                       # ~12,500 cat images
│
├── models/                            # Saved weights (gitignored)
│   └── resnet18.pth
│
├── src/
│   ├── app.py                         # Run in streamlit
│   ├── Dataset.py                     # DogCatDataset class
│   ├── transforms & data loading.py   # Transforms + dataloading
│   ├── model.py                       # ResNet18 + custom FC head
│   ├── train & evaluation.py          # Full training loop + Evaluation + accuracy
│   └── visualization.py               # Plots
│
├── notebooks/
│   └── dog_cat_classifier.ipynb       # Complete Jupyter notebook
│
├── assets/
│   └── training_curves.png            # Loss and accuracy plots
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚠️ Dataset & Known Issues

### Dataset Source

- **Download:** [Kaggle — Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
- **Size:** ~25,000 images (12,500 Dog + 12,500 Cat)
- **Disk size:** ~800MB — too large for GitHub

### Issue 1 — Dataset not committed to GitHub

The dataset comes as a single ZIP containing `Dog/` and `Cat/` subfolders.
It is added to `.gitignore`. Download separately and place in `data/PetImages/`.

### Issue 2 — Windows Path Unicode Error

```
SyntaxError: (unicode error) 'unicodeescape' codec can't decode bytes
```

`\U` in `C:\Users\...` is read as a Unicode escape sequence by Python.

```python
# Wrong
root_dir = "C:\Users\snave\...\PetImages"

# Fix — use raw string
root_dir = r"C:\Users\snave\...\PetImages"

# Alternative — forward slashes work on Windows too
root_dir = "C:/Users/snave/.../PetImages"
```

### Issue 3 — Data Leakage from Double random_split

```python
# Wrong — two independent random splits, indices can overlap
train_data, _ = random_split(train_dataset, [train_size, test_size])
_, test_data  = random_split(test_dataset,  [train_size, test_size])

# Fix — one shared index list sliced at a fixed point
indices   = list(range(len(train_dataset)))
train_idx = indices[:train_size]
test_idx  = indices[train_size:]
train_data = Subset(train_dataset, train_idx)   # augmentation transforms
test_data  = Subset(test_dataset,  test_idx)    # clean transforms only
```

---

## 🧠 Model Architecture

### Stage 1 — Custom CNN

```
Input (3 x 224 x 224)
    ↓
Conv2D(3→16, 3x3) → ReLU → MaxPool
    ↓
Conv2D(16→32, 3x3) → ReLU → MaxPool
    ↓
Conv2D(32→64, 3x3) → ReLU → MaxPool
    ↓
Flatten
    ↓
Linear(64x26x26 → 512) → ReLU
    ↓
Linear(512 → 2)
    ↓
Output: [Dog score, Cat score]
```

Problem: No pretrained features, too shallow, too little data — low accuracy.

---

### Stage 2 — ResNet18 Transfer Learning

```
Input (3 x 224 x 224)
    ↓
ResNet18 Base (pretrained ImageNet weights)
├── conv1 → BatchNorm → ReLU → MaxPool
├── layer1  ← frozen (edges, basic textures)
├── layer2  ← frozen (shapes, patterns)
├── layer3  ← frozen (object parts)
└── layer4  ← frozen epochs 0-4, unfrozen from epoch 5
    ↓
AdaptiveAvgPool2d → 512 features
    ↓
Custom FC Head (always trainable)
├── Dropout(p=0.4)         ← prevents overfitting
└── Linear(512 → 2)        ← Dog score, Cat score
    ↓
Output: [Dog score, Cat score]
Prediction: torch.max(output, 1)[1]  →  0=Cat, 1=Dog
```

---

## 🔑 Key Concepts Used

| Concept | Why Used | Where |
|---|---|---|
| Transfer Learning | ResNet18 already knows visual features from ImageNet | Base model |
| Layer Freezing | Protects pretrained weights from being overwritten | Epochs 0–4 |
| Fine-tuning | Adapts layer4 to dog/cat features specifically | Epoch 5+ |
| Dropout(0.4) | Randomly zeros 40% of neurons to force generalization | FC head |
| AdamW | Decoupled weight decay — better regularization than Adam | Optimizer |
| CrossEntropyLoss | Softmax + Log Loss — correct for multi-class classification | Loss function |
| Data Augmentation | Random flip/rotation — increases training variety | Train transform |
| Index-based Split | Guarantees zero overlap between train and test sets | Dataset split |
| model.train() / eval() | Controls Dropout and BatchNorm behavior | Every epoch |
| torch.no_grad() | Disables gradient tracking during evaluation | Test loop |
| filter(lambda) | Passes only trainable params to optimizer | Optimizer setup |

---

## 💻 Full Corrected Code

### dataset.py

```python
import os
from PIL import Image
from torch.utils.data import Dataset

class DogCatDataset(Dataset):

    def __init__(self, root_dir, transform=None):
        self.root_dir  = root_dir
        self.transform = transform
        self.samples   = []

        dog_dir = os.path.join(root_dir, "Dog")
        cat_dir = os.path.join(root_dir, "Cat")

        for img in os.listdir(dog_dir):
            path = os.path.join(dog_dir, img)
            self.samples.append((path, 1))   # Dog = 1

        for img in os.listdir(cat_dir):
            path = os.path.join(cat_dir, img)
            self.samples.append((path, 0))   # Cat = 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
```

### transforms & data loading

```python
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

train_dataset = DogCatDataset(root_dir=r"C:\Users\snave\...\PetImages",
                               transform=train_transform)
test_dataset  = DogCatDataset(root_dir=r"C:\Users\snave\...\PetImages",
                               transform=test_transform)

train_size = int(0.8 * len(train_dataset))
test_size  = len(train_dataset) - train_size

indices   = list(range(len(train_dataset)))
train_idx = indices[:train_size]
test_idx  = indices[train_size:]

train_data = Subset(train_dataset, train_idx)
test_data  = Subset(test_dataset,  test_idx)

train_data_load = DataLoader(train_data, batch_size=32, shuffle=True)
test_data_load  = DataLoader(test_data,  batch_size=32, shuffle=False)
```

### model.py

```python
import torch
import torch.nn as nn
from torchvision import models

torch.manual_seed(42)   # set BEFORE model creation

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

# nn.Sequential bundles Dropout + Linear into one module
# needed because model.fc is a single slot
model.fc = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(model.fc.in_features, 2)
)
```

### train & evaluation.py — Full Training Loop

```python
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4,
    weight_decay=0.01
)

epochs     = 10
train_corr = []
train_loss = []
test_corr  = []
test_loss  = []

for i in range(epochs):
    trn_corr = 0
    tes_corr = 0

    # Phase 2: unfreeze layer4 exactly at epoch 5
    if i == 5:
        for param in model.layer4.parameters():
            param.requires_grad = True
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-5,
            weight_decay=0.01
        )

    # Training
    model.train()
    for b, (X_train, y_train) in enumerate(train_data_load):
        b += 1
        X_train, y_train = X_train.to(device), y_train.to(device)

        y_predict = model(X_train)
        losses    = criterion(y_predict, y_train)

        predicted = torch.max(y_predict, 1)[1]
        trn_corr += (predicted == y_train).sum()

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        if b % 200 == 0:
            print(f'Epoch {i}  Batch {b}  Loss {losses.item():.4f}')

    train_corr.append(trn_corr)
    train_loss.append(losses.item())

    # Evaluation
    model.eval()
    total_test_loss = 0.0
    with torch.no_grad():
        for b, (X_test, y_test) in enumerate(test_data_load):
            X_test, y_test = X_test.to(device), y_test.to(device)
            y_pid      = model(X_test)
            losses1    = criterion(y_pid, y_test)
            predicted1 = torch.max(y_pid, 1)[1]
            tes_corr  += (predicted1 == y_test).sum()
            total_test_loss += losses1.item()

    test_corr.append(tes_corr)
    test_loss.append(total_test_loss / len(test_data_load))

    trn_acc = trn_corr.item() / len(train_data) * 100
    tst_acc = tes_corr.item() / len(test_data)  * 100
    print(f'Epoch {i} | Train: {trn_acc:.2f}% | Test: {tst_acc:.2f}%')

torch.save(model.state_dict(), "models/resnet18.pth")
```

---

## 📊 Visualization

```python
import matplotlib.pyplot as plt

train_acc_pct = [t.item() / len(train_data) * 100 for t in train_corr]
test_acc_pct  = [t.item() / len(test_data)  * 100 for t in test_corr]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_loss, label='Train loss', color='#534AB7', marker='o', linewidth=2)
ax1.plot(test_loss,  label='Test loss',  color='#1D9E75', marker='s', linewidth=2, linestyle='--')
ax1.set_title('Loss per epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(train_acc_pct, label='Train accuracy', color='#534AB7', marker='o', linewidth=2)
ax2.plot(test_acc_pct,  label='Test accuracy',  color='#1D9E75', marker='s', linewidth=2, linestyle='--')
ax2.set_title('Accuracy per epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_ylim([0, 100])
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('ResNet18 — Dog vs Cat Training', fontsize=13)
plt.tight_layout()
plt.savefig('assets/training_curves.png', dpi=150)
plt.show()
```

### Reading the curves

```
Healthy model  → train loss and test loss both decrease together
               → train acc and test acc both rise together
               → gap between train and test stays within 5–10%

Overfitting    → train loss near 0, test loss rising
               → train acc ~95%, test acc ~30%  ← what the buggy code produced
```

---

## 📈 Results

| Model | Train Accuracy | Test Accuracy | Notes |
|---|---|---|---|
| Custom CNN (scratch) | ~60–65% | ~58% | Too shallow, no pretrained features |
| ResNet18 (FC only) | ~92% | ~88% | Frozen base, only head trained |
| ResNet18 (fine-tuned) | ~95%+ | ~91%+ | layer4 unfrozen from epoch 5 |

---

## 🐛 Bugs Found & Fixed

| # | Bug | Type | Symptom | Fix |
|---|---|---|---|---|
| 1 | `model.Forward()` uppercase F | Crash | AttributeError | Use `model(X_test)` |
| 2 | `test_corr`, `test_loss` not initialized | Crash | NameError | Initialize as `[]` before loop |
| 3 | `if epochs > 5` always True | Wrong result | layer4 unfrozen from epoch 0 | Changed to `if i == 5` |
| 4 | Double `random_split` | Data leakage | Inflated test accuracy | Index-based `Subset` split |
| 5 | `pretrained=True` deprecated | Warning | Deprecation warning | `weights=ResNet18_Weights.DEFAULT` |
| 6 | No `model.train()` / `model.eval()` | Wrong result | Dropout on during testing | Added before each loop |
| 7 | All params passed to optimizer | Performance | Frozen weights wasting memory | `filter(lambda p: p.requires_grad, ...)` |
| 8 | Windows path backslash | Crash | SyntaxError unicode escape | Raw string `r"C:\Users\..."` |
| 9 | No Dropout on FC layer | Overfitting | 95% train / 30% test gap | `nn.Sequential(Dropout(0.4), Linear)` |
| 10 | Test loss from last batch only | Inaccurate | Misleading loss curve | Average loss across all test batches |

---

## 🚀 Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/dog-cat-classifier.git
cd dog-cat-classifier
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

1. Go to [Kaggle — Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
2. Download and extract `PetImages.zip`
3. Place it inside `data/`:

```
data/
└── PetImages/
    ├── Dog/
    └── Cat/
```

### 5. Train

```bash
python src/train.py
```

### 6. Evaluate

```bash
python src/evaluate.py
```

---

## 📦 Requirements

```
torch>=2.0.0
torchvision>=0.15.0
Pillow>=9.0.0
matplotlib>=3.5.0
numpy>=1.23.0
```

```bash
pip install -r requirements.txt
```

---

## 🗂️ .gitignore

```
venv/
data/
models/
*.pth
__pycache__/
*.pyc
*.pyo
.ipynb_checkpoints/
.DS_Store
Thumbs.db
```

---

## 💡 Key Learnings

**On Transfer Learning**
- A pretrained ResNet18 dramatically outperforms a custom CNN on small datasets — it already knows edges, textures, fur, and eyes from 1.2M ImageNet images
- Freezing base layers protects this knowledge — only the task-specific head needs to learn from scratch
- Fine-tuning `layer4` with `lr=1e-5` improves domain adaptation without destroying pretrained weights
- `nn.Sequential` is needed to bundle Dropout + Linear into the single `model.fc` slot

**On Overfitting**
- High train accuracy with low test accuracy = overfitting, not a good model
- Dropout forces the model to distribute learning across all neurons instead of memorizing specific patterns
- AdamW applies weight decay independently from gradient updates — better regularization than Adam

**On PyTorch Best Practices**
- Always call `model.train()` before training and `model.eval()` before evaluation
- Always call `optimizer.zero_grad()` before `losses.backward()` — PyTorch accumulates gradients
- When unfreezing layers mid-training, rebuild the optimizer to include the newly trainable parameters
- Use `torch.no_grad()` during evaluation — saves memory and speeds up inference
- Set `torch.manual_seed(42)` before model creation for reproducible results

**On Debugging**
- The 95% / 30% accuracy gap had four simultaneous root causes — systematic debugging found them all
- Data leakage from double `random_split` is subtle but fatal — always use index-based splitting

---

## 🎯 Interview Questions to Prepare

**Basic**
- What is a CNN and how does it differ from a regular neural network?
- What does a convolutional layer do?
- What is overfitting and how do you detect it?
- What is ReLU and why is it used?
- What does `model.train()` vs `model.eval()` do?

**Intermediate**
- What is transfer learning and why did you use it?
- Why did you freeze ResNet18 layers?
- Explain your two-phase fine-tuning strategy
- What is the difference between Adam and AdamW?
- Why CrossEntropyLoss and not MSELoss for classification?
- What does Dropout do and why did you add it?
- Why must `zero_grad()` come before `backward()`?

**Advanced**
- What are residual connections in ResNet and why do they matter?
- Diagnose the 95% train / 30% test accuracy gap — list all root causes
- What does `filter(lambda p: p.requires_grad, model.parameters())` do exactly?
- Why did index-based Subset fix the data leakage problem?
- What happens to BatchNorm during `model.eval()`?

**Project-based**
- Walk me through this project end to end
- What bugs did you find and how did you fix them?
- Why did your custom CNN perform worse than ResNet18?
- How would you deploy this model to a web application?
- What would you do differently if starting again?

---

## 👤 Author

**S. Nataraj** — AI Engineer | Deep Learning & Gen AI
Tirupur, Tamil Nadu, India
📧 connectnataraj@outlook.com
🔗 [GitHub](https://github.com/connectnataraj-boop) · [LinkedIn](https://www.linkedin.com/in/nataraj-sb-b5a84a3b7/)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

> *"Built this project from scratch — including all the bugs — and learned more from fixing them than from any tutorial."*
