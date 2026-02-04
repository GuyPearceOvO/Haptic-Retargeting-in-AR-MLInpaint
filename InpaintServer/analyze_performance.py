"""
Performance Analysis Script for FPS Optimization Comparison
生成 FPS 柱状图对比：System B (Origin) vs System B (TensorRT Optimized)
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ==================== 配置路径 ====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = PROJECT_ROOT / "Experiment"

# System B 原版文件
SYSTEM_B_ORIGIN_FPS = EXPERIMENT_ROOT / "SystemB" / "SystemB_FPS" / "origin" / "SystemB_FPS_Log.csv"

# System B TensorRT 优化版文件
SYSTEM_B_OPT_FPS = EXPERIMENT_ROOT / "SystemB" / "SystemB_FPS" / "Optimization" / "SystemB_FPS_Log.csv"

# 输出路径
OUTPUT_DIR = EXPERIMENT_ROOT / "Analysis" / "FPS Optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """载入所有数据文件"""
    data = {}

    # System B Origin FPS
    if SYSTEM_B_ORIGIN_FPS.exists():
        data['system_b_origin'] = pd.read_csv(SYSTEM_B_ORIGIN_FPS)
        print(f"✓ Loaded System B (Origin) FPS: {len(data['system_b_origin'])} records")
    else:
        print(f"✗ System B (Origin) FPS not found: {SYSTEM_B_ORIGIN_FPS}")

    # System B Optimized FPS
    if SYSTEM_B_OPT_FPS.exists():
        data['system_b_opt'] = pd.read_csv(SYSTEM_B_OPT_FPS)
        print(f"✓ Loaded System B (TensorRT) FPS: {len(data['system_b_opt'])} records")
    else:
        print(f"✗ System B (TensorRT) FPS not found: {SYSTEM_B_OPT_FPS}")

    return data


def plot_fps_bar_chart(data):
    """
    生成 FPS 柱状图对比（System B 原版 vs TensorRT 优化版）
    """
    # 收集数据
    systems = []
    avg_fps = []
    std_fps = []
    colors = []

    if 'system_b_origin' in data:
        df = data['system_b_origin']
        systems.append('System B\n(PyTorch Original)')
        avg_fps.append(df['FPS'].mean())
        std_fps.append(df['FPS'].std())
        colors.append('#e74c3c')  # 红色

    if 'system_b_opt' in data:
        df = data['system_b_opt']
        systems.append('System B\n(TensorRT Optimized)')
        avg_fps.append(df['FPS'].mean())
        std_fps.append(df['FPS'].std())
        colors.append('#3498db')  # 蓝色

    if len(systems) == 0:
        print("✗ No data available for chart generation")
        return

    # 创建图表
    fig, ax = plt.subplots(figsize=(8, 6))

    x = np.arange(len(systems))
    width = 0.5

    bars = ax.bar(x, avg_fps, width, color=colors, edgecolor='black', linewidth=1.5)

    # 添加误差线（标准差）
    ax.errorbar(x, avg_fps, yerr=std_fps, fmt='none', color='black', capsize=10, capthick=2, linewidth=2)

    # 在柱子上方添加数值标签
    for i, (bar, avg, std) in enumerate(zip(bars, avg_fps, std_fps)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 1,
                f'{avg:.1f} FPS',
                ha='center', va='bottom', fontsize=16, fontweight='bold')

    # 设置标签和标题
    ax.set_ylabel('FPS (Frames Per Second)', fontsize=14)
    ax.set_title('System B FPS Optimization Comparison\nPyTorch Original vs TensorRT Process Isolation',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=13)
    ax.set_ylim(0, max(avg_fps) * 1.3)

    # 添加网格线
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)

    # 添加优化提升标注
    if 'system_b_origin' in data and 'system_b_opt' in data:
        origin_fps = data['system_b_origin']['FPS'].mean()
        opt_fps = data['system_b_opt']['FPS'].mean()
        speedup = opt_fps / origin_fps

        # 在图表底部添加提升信息
        ax.text(0.5, -0.15, f'TensorRT Optimization Speedup: {speedup:.2f}x ({origin_fps:.1f} → {opt_fps:.1f} FPS)',
                transform=ax.transAxes, ha='center', fontsize=13,
                style='italic', color='#2c3e50',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#d5f5e3', edgecolor='#27ae60', linewidth=2))

    plt.tight_layout()
    output_path = OUTPUT_DIR / "FPS_Optimization_Comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: {output_path}")
    plt.close()


def plot_fps_timeline(data):
    """
    生成 FPS 时间线折线图
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    if 'system_b_origin' in data:
        df = data['system_b_origin']
        ax.plot(df['Time (s)'], df['FPS'],
                label=f'PyTorch Original (avg: {df["FPS"].mean():.1f} FPS)',
                color='#e74c3c', linewidth=1.5, alpha=0.8)

    if 'system_b_opt' in data:
        df = data['system_b_opt']
        ax.plot(df['Time (s)'], df['FPS'],
                label=f'TensorRT Optimized (avg: {df["FPS"].mean():.1f} FPS)',
                color='#3498db', linewidth=1.5, alpha=0.8)

    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('FPS', fontsize=12)
    ax.set_title('System B FPS Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    output_path = OUTPUT_DIR / "FPS_Timeline_Comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()


def print_summary(data):
    """打印统计摘要"""
    print("\n" + "="*60)
    print("FPS PERFORMANCE SUMMARY")
    print("="*60)

    if 'system_b_origin' in data:
        df = data['system_b_origin']
        print(f"\nSystem B (PyTorch Original):")
        print(f"  Average: {df['FPS'].mean():.2f} FPS")
        print(f"  Std Dev: {df['FPS'].std():.2f}")
        print(f"  Min:     {df['FPS'].min():.2f}")
        print(f"  Max:     {df['FPS'].max():.2f}")

    if 'system_b_opt' in data:
        df = data['system_b_opt']
        print(f"\nSystem B (TensorRT Optimized):")
        print(f"  Average: {df['FPS'].mean():.2f} FPS")
        print(f"  Std Dev: {df['FPS'].std():.2f}")
        print(f"  Min:     {df['FPS'].min():.2f}")
        print(f"  Max:     {df['FPS'].max():.2f}")

    # 计算优化提升
    if 'system_b_origin' in data and 'system_b_opt' in data:
        origin_fps = data['system_b_origin']['FPS'].mean()
        opt_fps = data['system_b_opt']['FPS'].mean()
        speedup = opt_fps / origin_fps
        improvement = (opt_fps - origin_fps) / origin_fps * 100

        print(f"\n" + "-"*60)
        print(f"TensorRT OPTIMIZATION RESULTS:")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Improvement: +{improvement:.1f}%")
        print(f"  FPS Gain: {origin_fps:.1f} → {opt_fps:.1f} FPS (+{opt_fps - origin_fps:.1f})")

    print("="*60)


def main():
    print("="*60)
    print("FPS Optimization Analysis")
    print("System B: PyTorch Original vs TensorRT Optimized")
    print("="*60 + "\n")

    # 载入数据
    data = load_data()

    if not data:
        print("No data files found!")
        return

    # 生成图表
    print("\nGenerating charts...")
    plot_fps_bar_chart(data)
    plot_fps_timeline(data)

    # 打印统计摘要
    print_summary(data)

    print(f"\n✓ All charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
