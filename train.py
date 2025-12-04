"""
Fine-tune U-Net from segmentation_models package on SWIMSEG dataset.
"""

import os
import numpy as np
import cv2
from PIL import Image
import json
from pathlib import Path
import random
from tqdm import tqdm
import matplotlib.pyplot as plt

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class SWIMSEGDataset(Dataset):
    
    def __init__(self, image_paths, gt_paths, transform=None, target_size=(512, 512)):
        self.image_paths = image_paths
        self.gt_paths = gt_paths
        self.transform = transform
        self.target_size = target_size
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_bgr = cv2.imread(self.image_paths[idx])
        if img_bgr is None:
            img_rgb = np.array(Image.open(self.image_paths[idx]).convert('RGB'))
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        
        gt = np.array(Image.open(self.gt_paths[idx]).convert('L'))
        
        img_bgr = cv2.resize(img_bgr, self.target_size)
        gt = cv2.resize(gt, self.target_size, interpolation=cv2.INTER_NEAREST)
        
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        img_rgb = img_rgb.astype(np.float32) / 255.0
        gt = (gt > 127).astype(np.float32)
        
        img_rgb = np.transpose(img_rgb, (2, 0, 1))
        
        img_tensor = torch.from_numpy(img_rgb).float()
        gt_tensor = torch.from_numpy(gt).unsqueeze(0).float()
        
        if self.transform:
            img_tensor = self.transform(img_tensor)
        
        return img_tensor, gt_tensor


def load_swimseg_dataset(data_dir, train_split=0.8, target_size=(512, 512)):
    images_dir = os.path.join(data_dir, 'images')
    gt_dir = os.path.join(data_dir, 'GTmaps')
    
    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.png')])
    
    image_paths = []
    gt_paths = []
    
    for img_file in image_files:
        if '_GT' in img_file:
            continue
        
        img_path = os.path.join(images_dir, img_file)
        base_name = img_file.replace('.png', '').replace('.jpg', '')
        gt_file = f"{base_name}_GT.png"
        gt_path = os.path.join(gt_dir, gt_file)
        
        if os.path.exists(gt_path):
            image_paths.append(img_path)
            gt_paths.append(gt_path)
    
    indices = list(range(len(image_paths)))
    # random.seed(42)
    random.shuffle(indices)
    
    n_train = int(len(image_paths) * train_split)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    train_image_paths = [image_paths[i] for i in train_indices]
    train_gt_paths = [gt_paths[i] for i in train_indices]
    val_image_paths = [image_paths[i] for i in val_indices]
    val_gt_paths = [gt_paths[i] for i in val_indices]
    
    print(f"Dataset: {len(image_paths)} images")
    print(f"Train: {len(train_image_paths)}, Val: {len(val_image_paths)}")
    
    train_dataset = SWIMSEGDataset(train_image_paths, train_gt_paths, target_size=target_size)
    val_dataset = SWIMSEGDataset(val_image_paths, val_gt_paths, target_size=target_size)
    
    return train_dataset, val_dataset


def create_unet_model(encoder_name='resnet34', encoder_weights='imagenet', classes=1):
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=classes,
        activation=None,
    )
    return model


def dice_loss(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    return 1 - dice


def combined_loss(pred, target, bce_weight=0.5):
    bce = F.binary_cross_entropy_with_logits(pred, target)
    dice = dice_loss(pred, target)
    return bce_weight * bce + (1 - bce_weight) * dice


def compute_iou(pred, target, threshold=0.5):
    pred_binary = (torch.sigmoid(pred) > threshold).float()
    target_binary = target.float()
    
    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection
    
    if union == 0:
        return 1.0
    
    iou = intersection / union
    return iou.item()


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    
    for images, masks in tqdm(dataloader, desc="Training"):
        images = images.to(device)
        masks = masks.to(device)
        
        # forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Compute loss
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        iou = compute_iou(outputs, masks)
        total_iou += iou
    
    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)
    return avg_loss, avg_iou


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            iou = compute_iou(outputs, masks)
            total_iou += iou
    
    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)
    return avg_loss, avg_iou


def visualize_predictions(model, dataset, device, n_examples=6, save_path='unet_predictions.png'):
    model.eval()
    
    # Select random examples
    indices = random.sample(range(len(dataset)), min(n_examples, len(dataset)))
    
    fig, axes = plt.subplots(n_examples, 4, figsize=(16, 4*n_examples))
    if n_examples == 1:
        axes = axes.reshape(1, -1)
    
    with torch.no_grad():
        for idx, i in enumerate(indices):
            image, gt = dataset[i]
            image_batch = image.unsqueeze(0).to(device)
            
            # Predict
            output = model(image_batch)
            pred_mask = torch.sigmoid(output).cpu().squeeze()
            pred_binary = (pred_mask > 0.5).float()
            
            # Convert to numpy for visualization
            img_np = image.permute(1, 2, 0).numpy()
            gt_np = gt.squeeze().numpy()
            pred_np = pred_binary.numpy()
            
            # Create overlay
            overlay = img_np.copy()
            overlay[pred_np > 0.5] = overlay[pred_np > 0.5] * 0.7 + np.array([1, 0, 0]) * 0.3
            
            # Compute IoU
            iou = compute_iou(output.cpu(), gt.unsqueeze(0))
            
            # Plot
            axes[idx, 0].imshow(img_np)
            axes[idx, 0].set_title('Original')
            axes[idx, 0].axis('off')
            
            axes[idx, 1].imshow(gt_np, cmap='gray')
            axes[idx, 1].set_title('Ground Truth')
            axes[idx, 1].axis('off')
            
            axes[idx, 2].imshow(pred_np, cmap='gray')
            axes[idx, 2].set_title(f'Prediction (IoU: {iou:.3f})')
            axes[idx, 2].axis('off')
            
            axes[idx, 3].imshow(overlay)
            axes[idx, 3].set_title('Overlay')
            axes[idx, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to {save_path}")
    plt.close()


def main():
    # Configuration
    config = {
        'data_dir': 'swimseg',
        'batch_size': 8,
        'learning_rate': 1e-4,
        'num_epochs': 30,
        'target_size': (512, 512),
        'encoder_name': 'resnet34',
        'encoder_weights': 'imagenet',
        'train_split': 0.8,
        'save_dir': 'checkpoints',
    }
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, config['data_dir'])
    
    train_dataset, val_dataset = load_swimseg_dataset(
        data_dir, 
        train_split=config['train_split'],
        target_size=config['target_size']
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    print(f"\nCreating U-Net with {config['encoder_name']} encoder...")
    model = create_unet_model(
        encoder_name=config['encoder_name'],
        encoder_weights=config['encoder_weights'],
        classes=1
    )
    model = model.to(device)
    
    # Count parameters 
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = combined_loss
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=5, 
        min_lr=1e-7
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_iou': [],
        'val_loss': [],
        'val_iou': []
    }
    
    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)
    
    best_val_iou = 0.0
    previous_lr = config['learning_rate']
    
    print(f"\nStarting training for {config['num_epochs']} epochs...")
    print("="*60)
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        
        # Train
        train_loss, train_iou = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # Validate
        val_loss, val_iou = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        if current_lr < previous_lr:
            print(f"  → Learning rate reduced to: {current_lr:.2e}")
            previous_lr = current_lr
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        
        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        
        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            checkpoint_path = os.path.join(config['save_dir'], 'best_unet_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'config': config
            }, checkpoint_path)
            print(f"  New best model saved. Val IoU: {val_iou:.4f}")
        
        # Periodic checkpoint
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(config['save_dir'], f'unet_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'history': history
            }, checkpoint_path)
    
    print("\n" + "="*60)
    print(f"Training complete. Best validation IoU: {best_val_iou:.4f}")
    
    # Load best model for final evaluation
    checkpoint = torch.load(os.path.join(config['save_dir'], 'best_unet_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final validation
    print("\nFinal evaluation on validation set:")
    final_val_loss, final_val_iou = validate(model, val_loader, criterion, device)
    print(f"Final Val IoU: {final_val_iou:.4f}")
    
    # Visualize predictions
    print("\nGenerating visualizations...")
    visualize_predictions(model, val_dataset, device, n_examples=6, 
                         save_path='unet_swimseg_predictions.png')
    
    # Plot training history
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', marker='o')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training History - Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, history['train_iou'], 'b-', label='Train IoU', marker='o')
    axes[1].plot(epochs, history['val_iou'], 'r-', label='Val IoU', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title('Training History - IoU')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('unet_training_history.png', dpi=150)
    plt.close()
    
    # Save config and results
    results = {
        'best_val_iou': best_val_iou,
        'final_val_iou': final_val_iou,
        'config': config,
        'history': history
    }
    
    with open('unet_training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Results saved to unet_training_results.json")
    
    return model, history


if __name__ == "__main__":
    model, history = main()

