#!/usr/bin/env python3
"""
Visualization script for TTP Memetic Algorithm results
Plots profit vs computational time and Pareto fronts
"""

import json
import os
import glob
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


class ResultsVisualizer:
    """Visualize TTP algorithm results"""
    
    @staticmethod
    def load_results(results_dir: str = 'results', pattern: str = '*.json') -> dict:
        """Load all result JSON files from directory (excludes batch summaries)"""
        results = {}
        
        json_files = glob.glob(os.path.join(results_dir, pattern))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    
                    # Skip batch summary files (they have 'results' as a list, not metrics)
                    if 'results' in data and isinstance(data.get('results'), list):
                        print(f"Skipping batch summary: {os.path.basename(json_file)}")
                        continue
                    
                    # Only load files with 'metrics' (actual solution results)
                    if 'metrics' not in data:
                        print(f"Skipping invalid file: {os.path.basename(json_file)}")
                        continue
                    
                    instance_name = data.get('instance', os.path.basename(json_file))
                    results[instance_name] = data
            except Exception as e:
                print(f"Warning: Could not load {json_file}: {e}")
        
        return results
    
    @staticmethod
    def compute_pareto_front(solutions: list) -> list:
        """
        Compute Pareto front from solutions
        For each solution: (travel_time, total_value)
        Non-dominated solutions: minimize travel_time, maximize total_value
        """
        if not solutions:
            return []
        
        pareto = []
        
        for i, sol_i in enumerate(solutions):
            dominated = False
            
            for j, sol_j in enumerate(solutions):
                if i == j:
                    continue
                
                # sol_j dominates sol_i if:
                # - sol_j.time <= sol_i.time AND sol_j.value >= sol_i.value
                # - AND at least one is strictly better
                time_better_or_equal = sol_j['time'] <= sol_i['time']
                value_better_or_equal = sol_j['value'] >= sol_i['value']
                
                time_strictly_better = sol_j['time'] < sol_i['time']
                value_strictly_better = sol_j['value'] > sol_i['value']
                
                if time_better_or_equal and value_better_or_equal:
                    if time_strictly_better or value_strictly_better:
                        dominated = True
                        break
            
            if not dominated:
                pareto.append(sol_i)
        
        # Sort by time for plotting
        pareto.sort(key=lambda x: x['time'])
        return pareto
    
    @staticmethod
    def plot_profit_vs_time(results: dict, output_file: str = 'profit_vs_time.png'):
        """
        Plot negative profit vs computational time (travel time)
        Similar to GECCO19 benchmark visualization
        """
        if not results:
            print("No results to plot!")
            return
        
        # Extract data
        times = []
        profits = []
        instance_names = []
        
        for instance_name, data in results.items():
            metrics = data.get('metrics', {})
            
            profit = metrics.get('profit', 0)
            travel_time = metrics.get('travel_time', 0)
            
            times.append(travel_time)
            profits.append(profit)
            instance_names.append(instance_name)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Scatter plot
        scatter = ax.scatter(times, profits, s=150, alpha=0.6, 
                           edgecolors='black', linewidth=1.5, color='steelblue')
        
        # Add labels for each point
        for i, instance_name in enumerate(instance_names):
            ax.annotate(instance_name, 
                       (times[i], profits[i]),
                       fontsize=10,
                       alpha=0.8,
                       xytext=(8, 8),
                       textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.4))
        
        # Labels and formatting
        ax.set_xlabel('Travel Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Profit (Objective Value)', fontsize=13, fontweight='bold')
        ax.set_title('TTP Memetic Algorithm: Profit vs Travel Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Break-even')
        ax.legend(fontsize=11)
        
        # Format axes
        ax.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved: {output_file}")
        plt.close()
    
    @staticmethod
    def plot_pareto_front(results: dict, output_file: str = 'pareto_front.png'):
        """
        Plot Pareto front: Travel Time vs Total Value
        Maximize value while minimizing travel time
        """
        if not results:
            print("No results to plot!")
            return
        
        # Prepare solutions for Pareto analysis
        solutions = []
        instance_labels = []
        
        for instance_name, data in results.items():
            metrics = data.get('metrics', {})
            
            travel_time = metrics.get('travel_time', 0)
            total_value = metrics.get('total_value', 0)
            
            solutions.append({
                'time': travel_time,
                'value': total_value,
                'instance': instance_name
            })
            instance_labels.append(instance_name)
        
        # Compute Pareto front
        pareto = ResultsVisualizer.compute_pareto_front(solutions)
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot 1: All solutions
        times_all = [s['time'] for s in solutions]
        values_all = [s['value'] for s in solutions]
        
        ax1.scatter(times_all, values_all, s=150, alpha=0.5, 
                   edgecolors='black', linewidth=1.5, color='lightcoral', label='All solutions')
        
        # Highlight Pareto points
        if pareto:
            pareto_times = [p['time'] for p in pareto]
            pareto_values = [p['value'] for p in pareto]
            
            ax1.scatter(pareto_times, pareto_values, s=200, alpha=0.8, 
                       edgecolors='darkred', linewidth=2.5, color='red', 
                       marker='s', label='Pareto Front', zorder=5)
            
            # Connect Pareto points
            ax1.plot(pareto_times, pareto_values, 'r--', alpha=0.5, linewidth=2, zorder=3)
        
        # Add labels
        for i, sol in enumerate(solutions):
            ax1.annotate(sol['instance'], 
                        (sol['time'], sol['value']),
                        fontsize=9,
                        alpha=0.8,
                        xytext=(5, 5),
                        textcoords='offset points')
        
        ax1.set_xlabel('Travel Time (seconds)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Total Value Collected', fontsize=12, fontweight='bold')
        ax1.set_title('Pareto Front: Time vs Value (All Solutions)', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(fontsize=11)
        ax1.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
        # Plot 2: Pareto front analysis
        if pareto:
            pareto_times = [p['time'] for p in pareto]
            pareto_values = [p['value'] for p in pareto]
            
            ax2.plot(pareto_times, pareto_values, 'ro-', linewidth=2.5, 
                    markersize=10, label='Pareto Front', zorder=5)
            ax2.scatter(pareto_times, pareto_values, s=200, alpha=0.7, 
                       edgecolors='darkred', linewidth=2, color='red', zorder=6)
            
            # Add annotations with instance names
            for p in pareto:
                ax2.annotate(p['instance'], 
                           (p['time'], p['value']),
                           fontsize=10,
                           alpha=0.8,
                           xytext=(8, 8),
                           textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.4))
            
            # Calculate improvement metrics with zero-division protection
            improvement_metrics = []
            for i in range(len(pareto) - 1):
                prev_time = pareto_times[i] if pareto_times[i] > 0 else 1e-10
                prev_value = pareto_values[i] if pareto_values[i] > 0 else 1e-10
                
                time_increase = (pareto_times[i+1] - pareto_times[i]) / prev_time * 100
                value_increase = (pareto_values[i+1] - pareto_values[i]) / prev_value * 100
                improvement_metrics.append({
                    'from': pareto[i]['instance'],
                    'to': pareto[i+1]['instance'],
                    'time_increase': time_increase,
                    'value_increase': value_increase
                })
            
            ax2.set_xlabel('Travel Time (seconds)', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Total Value Collected', fontsize=12, fontweight='bold')
            ax2.set_title('Pareto Front (Non-Dominated Solutions)', fontsize=13, fontweight='bold')
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.legend(fontsize=11)
            ax2.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
            
            # Print Pareto improvement information
            print(f"\n{'='*60}")
            print(f"PARETO FRONT ANALYSIS")
            print(f"{'='*60}")
            print(f"Total solutions: {len(solutions)}")
            print(f"Pareto front size: {len(pareto)}")
            print(f"\nPareto solutions (sorted by time):")
            print(f"{'-'*60}")
            for p in pareto:
                print(f"  {p['instance']:20s}: Time={p['time']:12.2f}s, Value={p['value']:10.2f}")
            
            if improvement_metrics:
                print(f"\n{'-'*60}")
                print(f"Trade-offs along Pareto front:")
                print(f"{'-'*60}")
                for metric in improvement_metrics:
                    print(f"  {metric['from']} → {metric['to']}")
                    print(f"    Time increase: {metric['time_increase']:+.2f}%")
                    print(f"    Value increase: {metric['value_increase']:+.2f}%")
        else:
            ax2.text(0.5, 0.5, 'Only 1 solution\n(No Pareto frontier)', 
                    ha='center', va='center', fontsize=14, transform=ax2.transAxes)
            ax2.set_xlabel('Travel Time (seconds)', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Total Value Collected', fontsize=12, fontweight='bold')
            ax2.set_title('Pareto Front (Non-Dominated Solutions)', fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved: {output_file}")
        plt.close()
    
    @staticmethod
    def plot_solution_quality(results: dict, output_file: str = 'solution_quality.png'):
        """
        Plot solution metrics: value, weight, time
        """
        if not results:
            print("No results to plot!")
            return
        
        instance_names = []
        values = []
        weights = []
        times = []
        profits = []
        
        for instance_name, data in results.items():
            metrics = data.get('metrics', {})
            
            instance_names.append(instance_name)
            values.append(metrics.get('total_value', 0))
            weights.append(metrics.get('total_weight', 0))
            times.append(metrics.get('travel_time', 0))
            profits.append(metrics.get('profit', 0))
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Value
        axes[0, 0].bar(instance_names, values, color='green', alpha=0.7, edgecolor='black', linewidth=1.5)
        axes[0, 0].set_ylabel('Total Value Collected', fontweight='bold', fontsize=11)
        axes[0, 0].set_title('Item Value', fontweight='bold', fontsize=12)
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # Weight
        axes[0, 1].bar(instance_names, weights, color='orange', alpha=0.7, edgecolor='black', linewidth=1.5)
        axes[0, 1].set_ylabel('Total Weight Used', fontweight='bold', fontsize=11)
        axes[0, 1].set_title('Knapsack Weight', fontweight='bold', fontsize=12)
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Travel Time
        axes[1, 0].bar(instance_names, times, color='blue', alpha=0.7, edgecolor='black', linewidth=1.5)
        axes[1, 0].set_ylabel('Travel Time (seconds)', fontweight='bold', fontsize=11)
        axes[1, 0].set_title('Tour Time Cost', fontweight='bold', fontsize=12)
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Profit
        axes[1, 1].bar(instance_names, profits, color='red', alpha=0.7, edgecolor='black', linewidth=1.5)
        axes[1, 1].set_ylabel('Profit (Objective)', fontweight='bold', fontsize=11)
        axes[1, 1].set_title('Final Profit', fontweight='bold', fontsize=12)
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1.5)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved: {output_file}")
        plt.close()
    
    @staticmethod
    def generate_summary_report(results: dict, output_file: str = 'results_summary.txt'):
        """Generate text summary of all results"""
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("TTP MEMETIC ALGORITHM - RESULTS SUMMARY\n")
            f.write("="*70 + "\n\n")
            f.write(f"Total results: {len(results)}\n\n")
            
            for instance_name, data in results.items():
                f.write(f"\nInstance: {instance_name}\n")
                f.write("-" * 50 + "\n")
                
                metrics = data.get('metrics', {})
                params = data.get('parameters', {})
                
                f.write(f"  Profit:              {metrics.get('profit', 'N/A'):.2f}\n")
                f.write(f"  Total Value:         {metrics.get('total_value', 'N/A'):.2f}\n")
                f.write(f"  Total Weight:        {metrics.get('total_weight', 'N/A'):.2f}\n")
                f.write(f"  Capacity:            {metrics.get('capacity', 'N/A'):.2f}\n")
                f.write(f"  Travel Time:         {metrics.get('travel_time', 'N/A'):.2f}s\n")
                f.write(f"  Items Picked:        {metrics.get('items_picked', 'N/A')}\n")
                f.write(f"\n  Algorithm Parameters:\n")
                f.write(f"    Population Size:   {params.get('population_size', 'N/A')}\n")
                f.write(f"    Max Generations:   {params.get('max_generations', 'N/A')}\n")
                f.write(f"    LS Probability:    {params.get('ls_probability', 'N/A')}\n")
                f.write(f"    Random Seed:       {params.get('seed', 'N/A')}\n")
        
        print(f"✓ Summary report saved: {output_file}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize TTP results')
    
    parser.add_argument(
        '--results-dir',
        default='results',
        help='Directory containing result JSON files'
    )
    
    parser.add_argument(
        '--plot-type',
        choices=['profit-vs-time', 'pareto', 'quality', 'all'],
        default='all',
        help='Type of plot to generate'
    )
    
    parser.add_argument(
        '--output-dir',
        default='plots',
        help='Directory to save plots'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(exist_ok=True)
    
    # Load results
    print(f"Loading results from '{args.results_dir}'...\n")
    visualizer = ResultsVisualizer()
    results = visualizer.load_results(args.results_dir)
    
    if not results:
        print("✗ No valid results found!")
        return
    
    print(f"✓ Loaded {len(results)} result file(s)\n")
    
    # Generate plots
    if args.plot_type in ['profit-vs-time', 'all']:
        visualizer.plot_profit_vs_time(
            results,
            os.path.join(args.output_dir, 'profit_vs_time.png')
        )
    
    if args.plot_type in ['pareto', 'all']:
        visualizer.plot_pareto_front(
            results,
            os.path.join(args.output_dir, 'pareto_front.png')
        )
    
    if args.plot_type in ['quality', 'all']:
        visualizer.plot_solution_quality(
            results,
            os.path.join(args.output_dir, 'solution_quality.png')
        )
    
    # Generate summary
    visualizer.generate_summary_report(
        results,
        os.path.join(args.output_dir, 'results_summary.txt')
    )
    
    print(f"\n✓ All visualizations complete!")


if __name__ == '__main__':
    main()