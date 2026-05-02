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