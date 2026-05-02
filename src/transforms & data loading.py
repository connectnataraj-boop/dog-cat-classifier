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