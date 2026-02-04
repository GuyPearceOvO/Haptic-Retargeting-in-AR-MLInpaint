"""
PSNR/SSIM Calculator for Image Quality Comparison
比較 System A 和 System B 的 Inpainting 圖像質量
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置路徑 ====================
EXPERIMENT_ROOT = Path(r"C:\Users\39241\Desktop\Experiment")

SYSTEM_A_GT = EXPERIMENT_ROOT / "SystemA" / "Perfect Image" / "GT_Background.png"
SYSTEM_A_CAPTURED = EXPERIMENT_ROOT / "SystemA" / "Captured Image"

SYSTEM_B_GT = EXPERIMENT_ROOT / "SystemB" / "Perfect Image" / "GT_Background.png"
SYSTEM_B_CAPTURED = EXPERIMENT_ROOT / "SystemB" / "Captured Image"

OUTPUT_DIR = EXPERIMENT_ROOT / "Analysis"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_image(path):
    """載入圖片並轉換為 RGB"""
    img = cv2.imread(str(path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def calculate_metrics(gt_img, test_img):
    """計算 PSNR 和 SSIM"""
    # 確保尺寸相同
    if gt_img.shape != test_img.shape:
        test_img = cv2.resize(test_img, (gt_img.shape[1], gt_img.shape[0]))
    
    # 計算 PSNR
    psnr_value = psnr(gt_img, test_img)
    
    # 計算 SSIM (multichannel for RGB)
    ssim_value = ssim(gt_img, test_img, channel_axis=2, data_range=255)
    
    return psnr_value, ssim_value


def process_system(system_name, gt_path, captured_dir):
    """處理單個系統的所有圖片"""
    print(f"\n{'='*50}")
    print(f"Processing {system_name}")
    print(f"{'='*50}")
    
    # 載入 Ground Truth
    if not gt_path.exists():
        print(f"  ERROR: GT image not found: {gt_path}")
        return None
    
    gt_img = load_image(gt_path)
    if gt_img is None:
        print(f"  ERROR: Failed to load GT image")
        return None
    
    print(f"  GT Image: {gt_path.name} ({gt_img.shape[1]}x{gt_img.shape[0]})")
    
    # 獲取所有 Captured 圖片
    if not captured_dir.exists():
        print(f"  ERROR: Captured directory not found: {captured_dir}")
        return None
    
    captured_files = sorted(captured_dir.glob("*.png"))
    if not captured_files:
        captured_files = sorted(captured_dir.glob("*.jpg"))
    
    if not captured_files:
        print(f"  ERROR: No captured images found")
        return None
    
    print(f"  Found {len(captured_files)} captured images")
    
    # 計算每張圖的 PSNR 和 SSIM
    results = []
    for i, img_path in enumerate(captured_files):
        test_img = load_image(img_path)
        if test_img is None:
            continue
        
        try:
            psnr_val, ssim_val = calculate_metrics(gt_img, test_img)
            results.append({
                'filename': img_path.name,
                'psnr': psnr_val,
                'ssim': ssim_val
            })
        except Exception as e:
            print(f"  Warning: Failed to process {img_path.name}: {e}")
    
    if not results:
        print(f"  ERROR: No valid results")
        return None
    
    df = pd.DataFrame(results)
    
    # 統計摘要
    print(f"\n  Results ({len(results)} images):")
    print(f"  PSNR: avg={df['psnr'].mean():.2f} dB, min={df['psnr'].min():.2f}, max={df['psnr'].max():.2f}")
    print(f"  SSIM: avg={df['ssim'].mean():.4f}, min={df['ssim'].min():.4f}, max={df['ssim'].max():.4f}")
    
    return df


def plot_comparison(results_a, results_b):
    """繪製對比圖"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # === PSNR 分佈對比 ===
    ax1 = axes[0, 0]
    if results_a is not None:
        ax1.hist(results_a['psnr'], bins=30, alpha=0.7, label=f"System A (avg: {results_a['psnr'].mean():.1f})", color='#2ecc71')
    if results_b is not None:
        ax1.hist(results_b['psnr'], bins=30, alpha=0.7, label=f"System B (avg: {results_b['psnr'].mean():.1f})", color='#e74c3c')
    ax1.set_xlabel('PSNR (dB)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('PSNR Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # === SSIM 分佈對比 ===
    ax2 = axes[0, 1]
    if results_a is not None:
        ax2.hist(results_a['ssim'], bins=30, alpha=0.7, label=f"System A (avg: {results_a['ssim'].mean():.3f})", color='#2ecc71')
    if results_b is not None:
        ax2.hist(results_b['ssim'], bins=30, alpha=0.7, label=f"System B (avg: {results_b['ssim'].mean():.3f})", color='#e74c3c')
    ax2.set_xlabel('SSIM')
    ax2.set_ylabel('Frequency')
    ax2.set_title('SSIM Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # === PSNR 時序圖 ===
    ax3 = axes[1, 0]
    if results_a is not None:
        ax3.plot(range(len(results_a)), results_a['psnr'], label='System A', color='#2ecc71', alpha=0.8)
    if results_b is not None:
        ax3.plot(range(len(results_b)), results_b['psnr'], label='System B', color='#e74c3c', alpha=0.8)
    ax3.set_xlabel('Frame Index')
    ax3.set_ylabel('PSNR (dB)')
    ax3.set_title('PSNR over Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # === 柱狀圖對比 ===
    ax4 = axes[1, 1]
    systems = []
    psnr_avgs = []
    ssim_avgs = []
    colors = []
    
    if results_a is not None:
        systems.append('System A')
        psnr_avgs.append(results_a['psnr'].mean())
        ssim_avgs.append(results_a['ssim'].mean() * 100)  # 轉換為百分比
        colors.append('#2ecc71')
    if results_b is not None:
        systems.append('System B')
        psnr_avgs.append(results_b['psnr'].mean())
        ssim_avgs.append(results_b['ssim'].mean() * 100)
        colors.append('#e74c3c')
    
    x = np.arange(len(systems))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, psnr_avgs, width, label='PSNR (dB)', color=[c for c in colors], alpha=0.8)
    ax4.set_ylabel('PSNR (dB)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(systems)
    ax4.set_title('Average Quality Metrics Comparison')
    
    # 添加數值標籤
    for bar, val in zip(bars1, psnr_avgs):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}', ha='center', va='bottom', fontweight='bold')
    
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / "Image_Quality_Comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    plt.close()


def save_results_csv(results_a, results_b):
    """保存詳細結果到 CSV"""
    if results_a is not None:
        path_a = OUTPUT_DIR / "SystemA_PSNR_SSIM.csv"
        results_a.to_csv(path_a, index=False)
        print(f"Saved: {path_a}")
    
    if results_b is not None:
        path_b = OUTPUT_DIR / "SystemB_PSNR_SSIM.csv"
        results_b.to_csv(path_b, index=False)
        print(f"Saved: {path_b}")
    
    # 保存摘要
    summary = []
    if results_a is not None:
        summary.append({
            'System': 'System A',
            'Num_Images': len(results_a),
            'PSNR_Mean': results_a['psnr'].mean(),
            'PSNR_Std': results_a['psnr'].std(),
            'PSNR_Min': results_a['psnr'].min(),
            'PSNR_Max': results_a['psnr'].max(),
            'SSIM_Mean': results_a['ssim'].mean(),
            'SSIM_Std': results_a['ssim'].std(),
            'SSIM_Min': results_a['ssim'].min(),
            'SSIM_Max': results_a['ssim'].max(),
        })
    if results_b is not None:
        summary.append({
            'System': 'System B',
            'Num_Images': len(results_b),
            'PSNR_Mean': results_b['psnr'].mean(),
            'PSNR_Std': results_b['psnr'].std(),
            'PSNR_Min': results_b['psnr'].min(),
            'PSNR_Max': results_b['psnr'].max(),
            'SSIM_Mean': results_b['ssim'].mean(),
            'SSIM_Std': results_b['ssim'].std(),
            'SSIM_Min': results_b['ssim'].min(),
            'SSIM_Max': results_b['ssim'].max(),
        })
    
    if summary:
        summary_df = pd.DataFrame(summary)
        summary_path = OUTPUT_DIR / "Quality_Summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved: {summary_path}")


def main():
    print("="*60)
    print("Image Quality Analysis (PSNR/SSIM)")
    print("="*60)
    
    # 處理兩個系統
    results_a = process_system("System A", SYSTEM_A_GT, SYSTEM_A_CAPTURED)
    results_b = process_system("System B", SYSTEM_B_GT, SYSTEM_B_CAPTURED)
    
    if results_a is None and results_b is None:
        print("\nNo valid data to analyze!")
        return
    
    # 繪製對比圖
    print("\nGenerating comparison charts...")
    plot_comparison(results_a, results_b)
    
    # 保存 CSV
    print("\nSaving CSV files...")
    save_results_csv(results_a, results_b)
    
    # 最終摘要
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    if results_a is not None:
        print(f"System A: PSNR={results_a['psnr'].mean():.2f} dB, SSIM={results_a['ssim'].mean():.4f}")
    if results_b is not None:
        print(f"System B: PSNR={results_b['psnr'].mean():.2f} dB, SSIM={results_b['ssim'].mean():.4f}")
    print(f"\nOutput: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
