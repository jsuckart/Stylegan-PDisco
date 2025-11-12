import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.resnet import ResNet
from torchvision.models import resnet101
from torchvision import transforms
from glob import glob
from typing import Tuple
from PIL import Image
import random
from tqdm import tqdm
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

# --------------------------------------------------------------------------------------
# 1. NETS ADAPTATION (Copying and Overriding IndividualLandmarkNet)
#    Note: This assumes the original IndividualLandmarkNet class is defined 
#          in part_detection/nets.py and is imported correctly. 
#          For a standalone script, we need the definition here.
# --------------------------------------------------------------------------------------

# --- START: IndividualLandmarkNet (Reconstructed/Assumed Minimal Definition) ---
# NOTE: To run this file, you must ensure the full definition of 
# IndividualLandmarkNet from part_detection/nets.py is copied here,
# OR you must add './part_detection' to your Python path before importing.
# We will use the import method below as it's cleaner, assuming you copy 
# the full class into your environment's path or modify sys.path before running.

from part_detection.nets import IndividualLandmarkNet 
# The actual structure is assumed to be known: output is (features, maps, scores)
# where scores has shape [Batch size, Num Classes, Num Landmarks + 1]

# --- SHADOW DISCRIMINATOR CLASS ---
class ShadowDiscNet(IndividualLandmarkNet):
    def __init__(self, init_model: ResNet, num_landmarks: int = 25) -> None:
        # Force num_classes=2 (Real/Fake) in the parent constructor
        # We need the correct dimension: 1024 + 2048 = 3072
        super().__init__(init_model, num_landmarks, num_classes=2)
        
        # Override the classification layer to ensure it outputs exactly 2 scores
        # self.fc_class_landmarks = torch.nn.Linear(3072, 2, bias=False) # This is done by super() if num_classes=2 is passed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run the original forward pass, which returns (features, maps, scores)
        all_features, maps, scores = super().forward(x)

        # Pool the classification scores across the landmarks (L+1)
        # scores has shape [Batch size, 2, Num Landmarks + 1]
        pooled_scores = scores.mean(dim=2) # Result shape: [Batch size, 2] - The logits for Real/Fake
        
        return pooled_scores


# --------------------------------------------------------------------------------------
# 2. CUSTOM DATA LOADER (Based on datasets.py)
# --------------------------------------------------------------------------------------

# Use the transformation logic copied from datasets.py (PartImageNetDataset.get_transforms)

def get_transforms(image_size: int, evaluate: bool = False):
    # This is a safe, ResNet-compatible version of the transforms
    # Note: We enforce ToTensor() and standard ImageNet normalization.
    train_transforms = transforms.Compose([
        transforms.Resize(size=image_size),
        transforms.RandomHorizontalFlip(),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Standard ResNet normalization
    ])
    test_transforms = transforms.Compose([
        transforms.Resize(size=image_size),
        transforms.CenterCrop(size=image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transforms, test_transforms


class ShadowDiscDataset(Dataset):
    def __init__(self, real_data_root: str, stylegan_run_dir: str, image_size: int = 224):
        # 1. Real Images (FFHQ Dataset)
        # We assume the real images are unzipped in the specified root directory
        self.real_files = glob(os.path.join(real_data_root, '**', '*.png'), recursive=True) 
        
        # 2. Fake Images (From StyleGAN's active run)
        run_folders = sorted(glob(os.path.join(stylegan_run_dir, '000*')))
        if not run_folders:
            raise RuntimeError("Could not find any active StyleGAN run folder to read fake images.")
            
        latest_run = run_folders[-1]
        self.fake_files = glob(os.path.join(latest_run, 'fakes', '*.png')) #StyleGAN outputs PNGs
        
        # 3. Combine samples and assign binary labels
        self.all_samples = [(f, 1.0) for f in self.real_files] + [(f, 0.0) for f in self.fake_files]
        random.shuffle(self.all_samples)
        
        self.image_size = image_size
        self.transform, _ = get_transforms(image_size, evaluate=False) 

    def __len__(self):
        return len(self.all_samples)

    def __getitem__(self, idx):
        path, label_float = self.all_samples[idx]
        
        try:
            image = Image.open(path).convert('RGB')
        except Exception as e:
            # Skip corrupted files
            print(f"Skipping corrupt file {path}")
            return self.__getitem__(random.randint(0, len(self) - 1))

        image = self.transform(image)
        target = torch.tensor(label_float, dtype=torch.float32)

        return image, target

# --------------------------------------------------------------------------------------
# 3. CUSTOM TRAINING LOOP (Bypassing Part Losses)
# --------------------------------------------------------------------------------------

def shadow_train(net: torch.nn.Module, optimizer: torch.optim, train_loader: torch.utils.data.DataLoader,
             device: torch.device, writer):
    """
    Simplified training loop using only Binary Cross-Entropy Loss.
    """
    net.train()
    pbar = tqdm(total=len(train_loader), position=0, leave=True)
    running_loss = 0.0
    
    # Use BCEWithLogitsLoss for binary classification (Real=1, Fake=0)
    loss_fn = nn.BCEWithLogitsLoss() 
    
    for i, (X, target_labels) in enumerate(train_loader):
        target_labels = target_labels.to(device)
        
        # net returns [Batch size, 2] logits (Real score and Fake score)
        logits = net(X.to(device)) 
        
        # We need the single logit for the 'Real' class. We assume index 1 is 'Real'.
        real_logits = logits[:, 1]
        
        # Loss calculation (BCE loss for the Real/Fake classification)
        loss = loss_fn(real_logits, target_labels)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.empty_cache()

        running_loss = 0.99 * running_loss + 0.01 * loss.item() if i > 0 else loss.item()
        pbar.set_description(f"Shadow Disc Loss: {running_loss:.4f}")
        pbar.update()

    pbar.close()
    # Add a separate writer for the shadow discriminator logs
    writer.add_scalar('Shadow Discriminator Loss', running_loss)
    writer.flush()
    return net

# --------------------------------------------------------------------------------------
# 4. MAIN EXECUTION LOOP
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='PDiscoNet Shadow Discriminator')
    parser.add_argument('--stylegan_outdir', required=True, help='Path to StyleGAN training-runs folder.')
    parser.add_argument('--real_data_path', required=True, help='Root path to real FFHQ dataset images (unzipped).')
    parser.add_argument('--model_name', default='shadow_disc_ffhq', help='Name for the saved model/logs.')
    parser.add_argument('--num_parts', default=25, type=int) 
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--batch_size', default=20, type=int)
    parser.add_argument('--image_size', default=224, type=int)
    
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Ensure log directory exists
    log_dir = f'pdisconet-shadow-runs/{args.model_name}'
    os.makedirs(log_dir, exist_ok=True)

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir=log_dir)
    #writer = torch.utils.tensorboard.SummaryWriter(log_dir=log_dir)

    # --- MODEL SETUP ---
    basenet = resnet101(pretrained=True)
    net = ShadowDiscNet(basenet, args.num_parts) 
    net.to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    print("Starting PDiscoNet Shadow Training (Binary Discrimination)...")
    
    # Run the shadow training in a continuous loop alongside StyleGAN
    epoch = 0
    while True: 
        print(f"\n--- Shadow Epoch {epoch} ---")
        
        # Data loader is initialized each "epoch" to capture *new* StyleGAN generated images
        # The StyleGAN output directory (training-runs) is constantly being updated.
        dataset_train = ShadowDiscDataset(args.real_data_path, args.stylegan_outdir, args.image_size)
        train_loader = DataLoader(dataset=dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=0) #4
        
        # Run one full pass over the synthesized dataset
        net = shadow_train(net, optimizer, train_loader, device, writer)
        
        # Save checkpoint
        torch.save(net.state_dict(), os.path.join(log_dir, f'shadow_epoch_{epoch}.pt'))
        
        epoch += 1

if __name__ == "__main__":
    main()