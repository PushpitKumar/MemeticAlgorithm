#!/usr/bin/env python3
"""
Convergence visualization for TTP results
Plots profit vs time convergence curves (like HPI format)
"""

import os
import glob
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


class ConvergenceVisualizer:
    """Visualize convergence history from .f files"""
    
    @staticmethod
    def load_convergence_file(filepath: str) -> tuple:
        """Load convergence data from .f file (time, profit pairs)"""
        times = []
        profits = []
        
        try:
            with open(filepath, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            time_val = float(parts[0])
                            profit_val = float(parts[1])
                            times.append(time_val)
                            profits.append(profit_val)
                        except ValueError:
                            continue
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None, None
        
        return np.array(times), np.array(profits)
    
    @staticmethod
    def load_all_convergence_files(results_dir: str = 'results') -> dict:
        """Load all .f convergence files from directory"""
        convergence_data = {}
        
        f_files = glob.glob(os.path.join(results_dir, '*.f'))
        
        for f_file in sorted(f_files):
            instance_name = os.path.splitext(os.path.basename(f_file))[0]
            times, profits = ConvergenceVisualizer.load_convergence_file(f_file)
            
            if times is not None and profits is not None:
                convergence_data[instance_name] = {
                    'times': times,
                    'profits': profits
                }
                print(f"✓ Loaded: {instance_name} ({len(times)} points)")
            else:
                print(f"✗ Failed to load: {instance_name}")
        
        return convergence_data
    
    @staticmethod
    def plot_convergence_curve(convergence_data: dict, output_file: str = 'convergence.png'):
        """Plot convergence curves for all instances"""
        if not convergence_data:
            print("No convergence data to plot!")
            return
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Colors for different instances
        colors = plt.cm.tab10(np.linspace(0, 1, len(convergence_data)))
        
        for i, (instance_name, data) in enumerate(convergence_data.items()):
            times = data['times']
            profits = data['profits']
            
            ax.plot(times, profits, marker='o', markersize=4, linewidth=2,
                   label=instance_name, color=colors[i], alpha=0.8)
        
        ax.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Profit (Objective Value)', fontsize=13, fontweight='bold')
        ax.set_title('Algorithm Convergence: Profit vs Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=1.5, label='Break-even')
        ax.legend(fontsize=10, loc='best')
        
        # Format axes
        ax.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"\n✓ Plot saved: {output_file}")
        plt.close()
    
    @staticmethod
    def plot_convergence_comparison(convergence_data: dict, output_file: str = 'convergence_comparison.png'):
        """Plot convergence comparison for each instance separately"""
        if not convergence_data:
            print("No convergence data to plot!")
            return
        
        n_instances = len(convergence_data)
        n_cols = min(3, n_instances)
        n_rows = (n_instances + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4*n_rows))
        
        if n_instances == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (instance_name, data) in enumerate(convergence_data.items()):
            ax = axes[idx]
            times = data['times']
            profits = data['profits']
            
            # Plot convergence curve
            ax.plot(times, profits, 'o-', linewidth=2, markersize=5, color='steelblue')
            ax.fill_between(times, profits, alpha=0.2, color='steelblue')
            
            # Add final value annotation
            final_profit = profits[-1]
            final_time = times[-1]
            ax.annotate(f'Final: {final_profit:.0f}', 
                       xy=(final_time, final_profit),
                       xytext=(-30, -20), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            
            ax.set_xlabel('Time (seconds)', fontweight='bold', fontsize=11)
            ax.set_ylabel('Profit', fontweight='bold', fontsize=11)
            ax.set_title(f'{instance_name}', fontweight='bold', fontsize=12)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
        # Hide unused subplots
        for idx in range(len(convergence_data), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Comparison plot saved: {output_file}")
        plt.close()
    
    @staticmethod
    def plot_profit_vs_time_scatter(convergence_data: dict, output_file: str = 'profit_vs_time.png'):
        """Plot final profit vs final time for all instances"""
        if not convergence_data:
            print("No convergence data to plot!")
            return
        
        instance_names = []
        final_times = []
        final_profits = []
        
        for instance_name, data in convergence_data.items():
            instance_names.append(instance_name)
            final_times.append(data['times'][-1])
            final_profits.append(data['profits'][-1])
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Scatter plot
        scatter = ax.scatter(final_times, final_profits, s=200, alpha=0.6, 
                           edgecolors='black', linewidth=1.5, color='steelblue')
        
        # Add labels
        for i, instance_name in enumerate(instance_names):
            ax.annotate(instance_name, 
                       (final_times[i], final_profits[i]),
                       fontsize=10,
                       alpha=0.8,
                       xytext=(8, 8),
                       textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.4))
        
        ax.set_xlabel('Final Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Final Profit', fontsize=13, fontweight='bold')
        ax.set_title('Final Results: Profit vs Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Break-even')
        ax.legend(fontsize=11)
        
        ax.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Scatter plot saved: {output_file}")
        plt.close()
    
    @staticmethod
    def print_convergence_summary(convergence_data: dict):
        """Print summary statistics"""
        print(f"\n{'='*70}")
        print(f"CONVERGENCE SUMMARY")
        print(f"{'='*70}\n")
        
        for instance_name, data in convergence_data.items():
            times = data['times']
            profits = data['profits']
            
            print(f"{instance_name}:")
            print(f"  Generations: {len(times)}")
            print(f"  Final time: {times[-1]:.2f}s")
            print(f"  Initial profit: {profits[0]:.2f}")
            print(f"  Final profit: {profits[-1]:.2f}")
            print(f"  Improvement: {profits[-1] - profits[0]:.2f}")
            
            # Find best profit
            best_idx = np.argmax(profits)
            print(f"  Best profit: {profits[best_idx]:.2f} at {times[best_idx]:.2f}s")
            print()


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize TTP convergence')
    
    parser.add_argument(
        '--results-dir',
        default='results',
        help='Directory containing .f convergence files'
    )
    
    parser.add_argument(
        '--output-dir',
        default='plots',
        help='Directory to save plots'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(exist_ok=True)
    
    # Load convergence data
    print(f"Loading convergence data from '{args.results_dir}'...\n")
    visualizer = ConvergenceVisualizer()
    convergence_data = visualizer.load_all_convergence_files(args.results_dir)
    
    if not convergence_data:
        print("✗ No convergence files found!")
        return
    
    print(f"\n✓ Loaded {len(convergence_data)} convergence file(s)\n")
    
    # Generate visualizations
    visualizer.plot_convergence_curve(
        convergence_data,
        os.path.join(args.output_dir, 'convergence.png')
    )
    
    visualizer.plot_convergence_comparison(
        convergence_data,
        os.path.join(args.output_dir, 'convergence_comparison.png')
    )
    
    visualizer.plot_profit_vs_time_scatter(
        convergence_data,
        os.path.join(args.output_dir, 'profit_vs_time.png')
    )
    
    # Print summary
    visualizer.print_convergence_summary(convergence_data)
    
    print(f"✓ All visualizations complete!")


if __name__ == '__main__':
    main()