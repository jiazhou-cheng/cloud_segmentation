"""
Process sky images from Cirrus directory with U-Net model.
Read PNG/JPG files starting from 1.png, generate binary maps,
save cloud coverage percentage to CSV, and plot line plot.
"""

import os
import numpy as np
import cv2
from PIL import Image
import json
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import glob
import pandas as pd
import segmentation_models_pytorch as smp


def load_model(checkpoint_path, device):
    print(f"Loading model from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get('config', {})
    encoder_name = config.get('encoder_name', 'resnet34')
    
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded: {encoder_name} encoder")
    
    return model, config


def load_time_from_csv(csv_path):
    try:
        df = pd.read_csv(csv_path)
        if 'Time' in df.columns and len(df) > 0:
            time_str = df['Time'].dropna().iloc[0] if not df['Time'].dropna().empty else None
            if time_str:
                try:
                    return pd.to_datetime(time_str)
                except:
                    return None
    except Exception as e:
        print(f"Warning: Could not read time from {csv_path}: {e}")
    return None


def load_image_paths(data_dir, start_from=1):
    png_files = sorted(glob.glob(os.path.join(data_dir, '*.png')))
    jpg_files = sorted(glob.glob(os.path.join(data_dir, '*.jpg')))
    all_files = sorted(png_files + jpg_files)
    
    image_paths = []
    for img_path in all_files:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        try:
            if int(base_name) >= start_from:
                image_paths.append(img_path)
        except ValueError:
            continue
    
    print(f"Found {len(image_paths)} images starting from {start_from}")
    return sorted(image_paths)


def preprocess_image(img_bgr, target_size=(512, 512)):
    img_resized = cv2.resize(img_bgr, target_size)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_rgb = img_rgb.astype(np.float32) / 255.0
    img_rgb = np.transpose(img_rgb, (2, 0, 1))
    return torch.from_numpy(img_rgb).float(), img_rgb


def predict_mask(model, img_bgr, target_size=(512, 512), device='cpu', threshold=0.5):
    model.eval()
    img_tensor, img_rgb = preprocess_image(img_bgr, target_size)
    img_batch = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_batch)
        pred_mask = torch.sigmoid(output).cpu().squeeze()
        pred_binary = (pred_mask > threshold).float()
    
    return pred_mask.numpy(), pred_binary.numpy(), img_rgb


def calculate_cloud_coverage(binary_mask):
    total_pixels = binary_mask.size
    cloud_pixels = np.sum(binary_mask > 0.5)
    return (cloud_pixels / total_pixels) * 100.0


def process_images(model, image_paths, device, target_size=(512, 512), 
                   threshold=0.5, output_dir='output', save_binary=True, data_dir=None):
    os.makedirs(os.path.join(output_dir, 'binary_maps'), exist_ok=True)
    
    results = []
    for img_path in tqdm(image_paths, desc="Processing images"):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            img_pil = Image.open(img_path).convert('RGB')
            img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        
        if img_bgr is None:
            print(f"Warning: Could not load {img_path}")
            continue
        
        h_orig, w_orig = img_bgr.shape[:2]
        pred_mask, pred_binary, _ = predict_mask(model, img_bgr, target_size, device, threshold)
        pred_mask_resized = cv2.resize(pred_mask, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        pred_binary_resized = (pred_mask_resized > threshold).astype(np.float32)
        
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        image_number = int(base_name) if base_name.isdigit() else 0
        
        time_datetime = None
        if data_dir:
            csv_path = os.path.join(data_dir, f'{base_name}.csv')
            time_datetime = load_time_from_csv(csv_path)
        
        cloud_coverage = calculate_cloud_coverage(pred_binary_resized)
        
        if save_binary:
            binary_path = os.path.join(output_dir, 'binary_maps', f'{base_name}_binary.png')
            binary_uint8 = (pred_binary_resized * 255).astype(np.uint8)
            cv2.imwrite(binary_path, binary_uint8)
        
        results.append({
            'image_number': image_number,
            'image_path': img_path,
            'base_name': base_name,
            'time': time_datetime,
            'cloud_coverage_percentage': cloud_coverage,
            'binary_path': os.path.join(output_dir, 'binary_maps', f'{base_name}_binary.png') if save_binary else None
        })
    
    return results


def save_cloud_coverage_csv(results, csv_path='cloud_coverage.csv'):
    sorted_results = sorted(results, key=lambda x: x['image_number'])
    
    data = {
        'Image_Number': [r['image_number'] for r in sorted_results],
        'Image_Name': [r['base_name'] for r in sorted_results],
        'Cloud_Coverage_Percentage': [r['cloud_coverage_percentage'] for r in sorted_results]
    }
    
    times = []
    for r in sorted_results:
        if r['time'] is not None:
            times.append(r['time'].strftime('%Y-%m-%d %H:%M:%S.%f')[:-3])
        else:
            times.append('')
    data['Time'] = times
    
    df = pd.DataFrame(data)
    df = df[['Image_Number', 'Image_Name', 'Time', 'Cloud_Coverage_Percentage']]
    df.to_csv(csv_path, index=False)
    print(f"Cloud coverage data saved to {csv_path}")
    return df


def plot_cloud_coverage_line(results, save_path='cloud_coverage_line_plot.png'):
    results_with_time = [r for r in results if r['time'] is not None]
    all_coverage_percentages = [r['cloud_coverage_percentage'] for r in results if r.get('cloud_coverage_percentage') is not None]
    
    if len(results_with_time) == 0:
        print("Warning: No time information available. Plotting vs image number instead.")
        sorted_results = sorted(results, key=lambda x: x['image_number'])
        image_numbers = [r['image_number'] for r in sorted_results]
        coverage_percentages = [r['cloud_coverage_percentage'] for r in sorted_results]
        
        plt.figure(figsize=(12, 6))
        plt.plot(image_numbers, coverage_percentages, 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Image Number', fontsize=12)
        plt.ylabel('Cloud Coverage Percentage (%)', fontsize=12)
        plt.title('Cloud Coverage Percentage Over Images', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.xlim(min(image_numbers) - 1, max(image_numbers) + 1)
        plt.ylim(0, 100)
    else:
        sorted_results = sorted(results_with_time, key=lambda x: x['time'])
        times = [r['time'] for r in sorted_results]
        coverage_percentages = [r['cloud_coverage_percentage'] for r in sorted_results]
        
        plt.figure(figsize=(14, 6))
        plt.plot(times, coverage_percentages, 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Cloud Coverage Percentage (%)', fontsize=12)
        plt.title('Cloud Coverage Percentage Over Time', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.ylim(0, 100)
        plt.gcf().autofmt_xdate()
    
    if len(all_coverage_percentages) > 0:
        avg_coverage = np.mean(all_coverage_percentages)
        min_coverage = np.min(all_coverage_percentages)
        max_coverage = np.max(all_coverage_percentages)
        
        stats_text = f'Average: {avg_coverage:.2f}%\nMin: {min_coverage:.2f}%\nMax: {max_coverage:.2f}%'
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Line plot saved to {save_path}")
    plt.close()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # NOTE: Change this 
    checkpoint_paths = [
        os.path.join(script_dir, '..', 'checkpoints', 'swimseg', 'unet_epoch_20.pth'),
        os.path.join(script_dir, 'checkpoints', 'swimseg', 'unet_epoch_20.pth'),
        'checkpoints/swimseg/unet_epoch_20.pth',
        os.path.join(script_dir, '..', 'checkpoints', 'unet_combined_epoch_20.pth'),
        os.path.join(script_dir, 'checkpoints', 'unet_combined_epoch_20.pth'),
        'checkpoints/unet_combined_epoch_20.pth',
        os.path.join(script_dir, '..', 'checkpoints', 'best_unet_combined_model.pth'),
        os.path.join(script_dir, '..', 'checkpoints', 'best_unet_model.pth'),
        os.path.join(script_dir, 'checkpoints', 'best_unet_combined_model.pth'),
        os.path.join(script_dir, 'checkpoints', 'best_unet_model.pth'),
        'checkpoints/best_unet_combined_model.pth',
    ]
    
    checkpoint_path = None
    for path in checkpoint_paths:
        if os.path.exists(path):
            checkpoint_path = path
            break
    
    if checkpoint_path is None:
        print("Error: Model checkpoint not found!")
        print("Searched in:", checkpoint_paths)
        return
    
    print(f"Using checkpoint: {checkpoint_path}")
    
    # NOTE: Change this 
    data_dir = os.path.join(script_dir, '..', 'Cirrus_2025-12-02_12-30-48')
    if not os.path.exists(data_dir):
        data_dir = 'Cirrus_2025-12-02_12-30-48'
    
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found!")
        print(f"Searched in: {os.path.join(script_dir, '..', 'Cirrus_2025-12-02_12-30-48')}, {data_dir}")
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model, config = load_model(checkpoint_path, device)
    target_size = tuple(config.get('target_size', [512, 512]))
    
    image_paths = load_image_paths(data_dir, start_from=1)
    if len(image_paths) == 0:
        print("Error: No images found!")
        return
    
    print(f"\nProcessing {len(image_paths)} images...")
    results = process_images(
        model, image_paths, device, target_size,
        threshold=0.5,
        output_dir='output',
        save_binary=True,
        data_dir=data_dir
    )
    
    df = save_cloud_coverage_csv(results, csv_path='cloud_coverage.csv')
    plot_cloud_coverage_line(results, save_path='cloud_coverage_line_plot.png')
    
    summary = {
        'num_images': len(image_paths),
        'checkpoint': checkpoint_path,
        'config': config,
        'average_cloud_coverage': np.mean([r['cloud_coverage_percentage'] for r in results]),
        'min_cloud_coverage': np.min([r['cloud_coverage_percentage'] for r in results]),
        'max_cloud_coverage': np.max([r['cloud_coverage_percentage'] for r in results]),
        'results': [
            {
                'image_number': r['image_number'],
                'image': r['base_name'],
                'cloud_coverage_percentage': r['cloud_coverage_percentage']
            } for r in results
        ]
    }
    
    with open('cloud_coverage_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("\nSummary saved to cloud_coverage_summary.json")
    
    return results


if __name__ == "__main__":
    results = main()
