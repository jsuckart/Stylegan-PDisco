import sys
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
import torchvision.transforms.functional as visionF

# --- SYSTEM PATH FIX --- #
current_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), 'part_detection'))

from part_detection.nets import IndividualLandmarkNet
from part_detection.lib import rigid_transform, landmark_coordinates, save_maps 
from part_detection.train import conc_loss, orth_loss, equiv_loss 

# --- HYPERPARAMETERS (from main.py/train.py analysis) ---

L_CLASS = 2    # Classification weight
L_PRES = 1     # Presence loss weight
L_CONC = 1000  # Concentration loss weight
L_ORTH = 1     # Orthogonality loss weight
L_EQUIV = 1    # Equivariance loss weight


# --------------------------------------------------------------------------------------
# 1. NETWORK ADAPTATION (Modified forward to return ALL outputs)
# --------------------------------------------------------------------------------------

class ShadowDiscNet(IndividualLandmarkNet):
    def __init__(self, init_model: ResNet, num_landmarks: int = 25) -> None:
        # Force num_classes=2 (Real/Fake)
        super().__init__(init_model, num_landmarks, num_classes=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns all original outputs AND the final pooled score for convenience."""
        # Run the original forward pass, returns (all_features, maps, scores) where scores is [B, 2, L+1]
        all_features, maps, scores = super().forward(x)

        # Pool the classification scores across the landmarks (L+1)
        pooled_logits = scores.mean(dim=2) # Result shape: [Batch size, 2]

        # Return full tuple PLUS the pooled score for the new loss logic
        return all_features, maps, scores
  

# --------------------------------------------------------------------------------------
# 2. CUSTOM DATA LOADER
# --------------------------------------------------------------------------------------


def get_transforms(image_size: int, evaluate: bool = False):
    #  ResNet-compatible version of the transforms for older Pytorch version
    train_transforms = transforms.Compose([
        transforms.Resize(size=image_size),
        transforms.RandomHorizontalFlip(),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
        self.real_files = glob(os.path.join(real_data_root, '**', '*.png'), recursive=True) 
        run_folders = sorted(glob(os.path.join(stylegan_run_dir, '000*')))
        latest_run = run_folders[-1]
        self.fake_files = glob(os.path.join(latest_run, 'fakes', '*.png')) 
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
            print(f"Skipping corrupt file {path}")
            return self.__getitem__(random.randint(0, len(self) - 1))
        image = self.transform(image)
        target = torch.tensor(label_float, dtype=torch.float32)
        return image, target


# --------------------------------------------------------------------------------------
# 3. CUSTOM TRAINING LOOP (Incorporating ALL Losses)
# --------------------------------------------------------------------------------------

def shadow_train_full_loss(net: torch.nn.Module, optimizer: torch.optim, train_loader: torch.utils.data.DataLoader,
             device: torch.device, writer: SummaryWriter):
    
    net.train()
    pbar = tqdm(total=len(train_loader), position=0, leave=True)
    running_total_loss = 0.0
    
    # Use BCEWithLogitsLoss for binary classification
    loss_fn_binary = nn.BCEWithLogitsLoss() 
    
    for i, (X, target_labels) in enumerate(train_loader):
        target_labels = target_labels.to(device) # Target is 0 (Fake) or 1 (Real)
        
        # 1. Forward Pass (Get all required outputs)
        # Output is (all_features, maps, scores_unpooled, pooled_logits)
        all_features, maps, scores_unpooled = net(X.to(device)) 
        
        # 2. Binary Classification Loss (L_class)
        pooled_logits = scores_unpooled.mean(dim=2) # Shape [B, 2]
        real_logits = pooled_logits[:, 1] # Logit for the 'Real' class
        loss_class = loss_fn_binary(real_logits, target_labels) * L_CLASS
        
        # 3. Part-based Losses (L_conc, L_orth, L_equiv, L_pres)
        
        # Concentration (L_conc)
        loc_x, loc_y, grid_x, grid_y = landmark_coordinates(maps, device)
        loss_conc = conc_loss(loc_x, loc_y, grid_x, grid_y, maps) * L_CONC
        
        # Orthogonality (L_orth)
        loss_orth = orth_loss(net.num_landmarks, all_features, device) * L_ORTH

        # Equivariance (L_equiv)
        loss_equiv = equiv_loss(X, maps, net, device, net.num_landmarks) * L_EQUIV

        # Presence (L_pres) - Copied from original train.py
        loss_pres = torch.nn.functional.avg_pool2d(maps[:, :, 2:-2, 2:-2], 3, stride=1).max(-1)[0].max(-1)[0].max(0)[0].mean()
        loss_pres = (1 - loss_pres) * L_PRES

        # 4. Total Loss
        total_loss = loss_conc + loss_pres + loss_orth + loss_equiv + loss_class
        
        # Optimization
        total_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.empty_cache()

        running_total_loss = 0.99 * running_total_loss + 0.01 * total_loss.item() if i > 0 else total_loss.item()
        
        # Display feedback
        pbar.set_description(f"Total Loss: {running_total_loss:.4f} (BCE: {loss_class.item():.2f})")
        pbar.update()

    pbar.close()
    writer.add_scalar('Total Shadow Loss (w/ parts)', running_total_loss)
    writer.flush()
    return net

# --------------------------------------------------------------------------------------
# 4. MAIN EXECUTION LOOP
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='PDiscoNet Shadow Discriminator')
    parser.add_argument('--stylegan_outdir', required=True, help='Path to StyleGAN training-runs folder.')
    parser.add_argument('--real_data_path', required=True, help='Root path to real FFHQ dataset images (unzipped).')
    parser.add_argument('--model_name', default='shadow_disc_full_loss', help='Name for the saved model/logs.')
    parser.add_argument('--num_parts', default=25, type=int) 
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--batch_size', default=20, type=int)
    parser.add_argument('--image_size', default=224, type=int)
    
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Ensure log directory exists
    log_dir = f'pdisconet-shadow-runs/{args.model_name}'
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # --- MODEL SETUP ---
    basenet = resnet101(pretrained=True)
    net = ShadowDiscNet(basenet, args.num_parts) 
    net.to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    print("Starting PDiscoNet Shadow Training (Full Explainable Loss)...")
    
    epoch = 0
    while True: 
        print(f"\n--- Shadow Epoch {epoch} ---")
        
        # Data loader is initialized each "epoch" to capture *new* StyleGAN generated images
        dataset_train = ShadowDiscDataset(args.real_data_path, args.stylegan_outdir, args.image_size)
        train_loader = DataLoader(dataset=dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=0) # Used num_workers=0 to prevent Windows memory error
        
        # Run one full pass over the synthesized dataset using the full loss
        net = shadow_train_full_loss(net, optimizer, train_loader, device, writer)
        
        # Save checkpoint
        torch.save(net.state_dict(), os.path.join(log_dir, f'shadow_epoch_{epoch}.pt'))
        
        epoch += 1

if __name__ == "__main__":
    main()