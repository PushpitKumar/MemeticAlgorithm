#!/usr/bin/env python3
"""
Script Runner for Memetic Algorithm on TTP Instances
Loads GECCO19 TTP instances and runs the MA solver
Saves results in GECCO19 format to results/ folder
Captures convergence history (profit vs time per generation)
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import time

# Import the memetic algorithm module
from ma_ttp import (
    TTPInstance, TTPSolution, TTPEvaluator, 
    MemeticAlgorithm, GeneticOperators, LocalSearch
)


class TTPInstanceLoader:
    """Load TTP instances from GECCO19 format files"""
    
    @staticmethod
    def load_instance(filepath: str) -> TTPInstance:
        """
        Load a TTP instance from .ttp file (GECCO19 format)
        
        File format:
            PROBLEM NAME: ...
            KNAPSACK DATA TYPE: ...
            DIMENSION: n_cities
            NUMBER OF ITEMS: n_items
            CAPACITY OF KNAPSACK: capacity
            MIN SPEED: min_speed
            MAX SPEED: max_speed
            RENTING RATIO: rent_ratio
            [Followed by node coordinates and item data]
        """
        instance_dict = {
            'n_cities': None,
            'n_items': None,
            'capacity': None,
            'min_speed': None,
            'max_speed': None,
            'rent_ratio': None,
            'cities': [],
            'items': [],
            'problem_name': None
        }
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Parse header
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            i += 1
            
            if not line or line.startswith('#'):
                continue
            
            if line.startswith('PROBLEM NAME'):
                instance_dict['problem_name'] = line.split(':')[1].strip()
            elif line.startswith('DIMENSION'):
                instance_dict['n_cities'] = int(line.split(':')[1].strip())
            elif line.startswith('NUMBER OF ITEMS'):
                instance_dict['n_items'] = int(line.split(':')[1].strip())
            elif line.startswith('CAPACITY'):
                instance_dict['capacity'] = float(line.split(':')[1].strip())
            elif line.startswith('MIN SPEED'):
                instance_dict['min_speed'] = float(line.split(':')[1].strip())
            elif line.startswith('MAX SPEED'):
                instance_dict['max_speed'] = float(line.split(':')[1].strip())
            elif line.startswith('RENTING RATIO') or line.startswith('REND RATIO'):
                instance_dict['rent_ratio'] = float(line.split(':')[1].strip())
            elif 'NODE_COORD_SECTION' in line or 'NODE COORD SECTION' in line:
                break
        
        # Parse city coordinates
        cities = []
        while i < len(lines):
            line = lines[i].strip()
            i += 1
            
            if not line or line.startswith('#'):
                continue
            if 'ITEMS' in line.upper() and 'SECTION' in line.upper():
                break
            
            parts = line.split()
            if len(parts) >= 3:
                try:
                    city_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    cities.append([x, y])
                except ValueError:
                    continue
        
        if not cities:
            raise ValueError(f"No city coordinates found in {filepath}. "
                           f"Expected {instance_dict['n_cities']} cities.")
        
        instance_dict['cities'] = np.array(cities)
        
        # Parse items
        items = []
        while i < len(lines):
            line = lines[i].strip()
            i += 1
            
            if not line or line.startswith('#'):
                continue
            if line.startswith('EOF'):
                break
            
            parts = line.split()
            if len(parts) >= 4:
                try:
                    item_id = int(parts[0])
                    value = float(parts[1])
                    weight = float(parts[2])
                    city = int(parts[3]) - 1  # Convert to 0-indexed
                    items.append({
                        'value': value,
                        'weight': weight,
                        'city': city
                    })
                except ValueError:
                    continue
        
        if not items:
            raise ValueError(f"No items found in {filepath}. "
                           f"Expected {instance_dict['n_items']} items.")
        
        instance_dict['items'] = items
        
        # Compute distance matrix
        n_cities = len(cities)
        distance_matrix = np.zeros((n_cities, n_cities))
        for i in range(n_cities):
            for j in range(n_cities):
                dist = np.linalg.norm(
                    instance_dict['cities'][i] - instance_dict['cities'][j]
                )
                distance_matrix[i, j] = dist
        
        instance_dict['distance_matrix'] = distance_matrix
        
        # Update n_cities and n_items from actual parsed data
        instance_dict['n_cities'] = len(cities)
        instance_dict['n_items'] = len(items)
        
        # Remove problem_name (not a TTPInstance field)
        problem_name = instance_dict.pop('problem_name')
        
        return TTPInstance(**instance_dict)
    
    @staticmethod
    def list_instances(instances_dir: str = 'instances') -> List[str]:
        """List all .ttp files in instances directory"""
        if not os.path.exists(instances_dir):
            return []
        
        files = [
            f for f in os.listdir(instances_dir) 
            if f.endswith('.ttp')
        ]
        return sorted(files)


class ResultsWriter:
    """Write results in GECCO19 format"""
    
    @staticmethod
    def ensure_results_dir(results_dir: str = 'results') -> str:
        """Create results directory if it doesn't exist"""
        Path(results_dir).mkdir(exist_ok=True)
        return results_dir
    
    @staticmethod
    def write_solution(
        instance_name: str,
        solution: TTPSolution,
        instance: TTPInstance,
        algorithm_params: Dict,
        convergence_history: List[tuple],
        results_dir: str = 'results',
        timestamp: str = None
    ):
        """
        Write solution in GECCO19 format
        Saves:
        - {instance_name}.json: Detailed metrics + full solution
        - {instance_name}.f: Convergence history (HPI format)
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        results_dir = ResultsWriter.ensure_results_dir(results_dir)
        
        # Prepare solution vector
        sol_data = {
            'instance': instance_name,
            'timestamp': timestamp,
            'algorithm': 'memetic_algorithm',
            'parameters': algorithm_params,
            'metrics': {
                'profit': float(solution.profit),
                'travel_time': float(solution.travel_time),
                'total_value': float(solution.total_value),
                'total_weight': float(solution.total_weight),
                'capacity': float(instance.capacity),
                'items_picked': int(np.sum(solution.packing_plan >= 0))
            },
            'solution': {
                'tour': solution.tour.tolist(),
                'packing_plan': solution.packing_plan.tolist()
            }
        }
        
        # Write JSON results
        json_filename = os.path.join(results_dir, f"{instance_name}.json")
        with open(json_filename, 'w') as f:
            json.dump(sol_data, f, indent=2)
        
        # Write convergence history in HPI format (profit, time per line)
        conv_filename = os.path.join(results_dir, f"{instance_name}.f")
        with open(conv_filename, 'w') as f:
            for profit, elapsed_time in convergence_history:
                f.write(f"{elapsed_time} {profit}\n")
        
        return json_filename, conv_filename
    
    @staticmethod
    def write_solution_vector(
        instance_name: str,
        solution: TTPSolution,
        instance: TTPInstance,
        results_dir: str = 'results'
    ):
        """Write solution tour and packing plan"""
        
        results_dir = ResultsWriter.ensure_results_dir(results_dir)
        
        sol_filename = os.path.join(results_dir, f"{instance_name}.sol")
        with open(sol_filename, 'w') as f:
            f.write(f"# Instance: {instance_name}\n")
            f.write(f"# Profit: {solution.profit:.2f}\n")
            f.write(f"# Travel time: {solution.travel_time:.2f}\n")
            f.write(f"# Total value: {solution.total_value:.2f}\n")
            f.write(f"# Total weight: {solution.total_weight:.2f}\n")
            f.write(f"# Items picked: {np.sum(solution.packing_plan >= 0)}\n")
            f.write("TOUR:\n")
            for city_id in solution.tour:
                f.write(f"{city_id + 1}\n")  # 1-indexed for output
            f.write("PACKING PLAN:\n")
            for item_idx, city_id in enumerate(solution.packing_plan):
                if city_id >= 0:
                    f.write(f"{item_idx + 1} {city_id + 1}\n")
        
        return sol_filename


class MAExperiment:
    """Run memetic algorithm experiments on TTP instances"""
    
    def __init__(
        self,
        instances_dir: str = 'instances',
        results_dir: str = 'results',
        population_size: int = 100,
        ls_probability: float = 0.2,
        max_generations: int = 80,
        seed: int = 42,
        verbose: bool = True
    ):
        """Initialize experiment"""
        self.instances_dir = instances_dir
        self.results_dir = results_dir
        self.pop_size = population_size
        self.ls_prob = ls_probability
        self.max_gen = max_generations
        self.seed = seed
        self.verbose = verbose
        
        # Ensure results directory exists
        ResultsWriter.ensure_results_dir(results_dir)
    
    def run_single_instance(self, instance_filepath: str) -> Dict:
        """Run MA on a single instance"""
        
        instance_name = os.path.splitext(os.path.basename(instance_filepath))[0]
        
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Running: {instance_name}")
            print(f"{'='*70}")
        
        try:
            # Load instance
            loader = TTPInstanceLoader()
            instance = loader.load_instance(instance_filepath)
            
            if self.verbose:
                print(f"Loaded: {instance.n_cities} cities, {instance.n_items} items")
                print(f"Capacity: {instance.capacity}")
                print(f"Speed range: {instance.min_speed} - {instance.max_speed}")
                print(f"Rent ratio: {instance.rent_ratio}")
            
            # Create and run MA with convergence tracking
            start_time = time.time()
            
            ma = MemeticAlgorithm(
                instance,
                population_size=self.pop_size,
                ls_probability=self.ls_prob,
                seed=self.seed
            )
            
            best_solution = ma.optimize(
                max_generations=self.max_gen,
                verbose=self.verbose
            )
            
            elapsed_time = time.time() - start_time
            
            # Build convergence history (profit, elapsed_time)
            convergence_history = []
            total_elapsed = 0
            
            # Estimate time per generation
            time_per_gen = elapsed_time / self.max_gen if self.max_gen > 0 else 0
            
            for gen in range(len(ma.history['best_profit'])):
                profit = ma.history['best_profit'][gen]
                gen_time = (gen + 1) * time_per_gen
                convergence_history.append((profit, gen_time))
            
            # Write results
            algorithm_params = {
                'population_size': self.pop_size,
                'ls_probability': self.ls_prob,
                'max_generations': self.max_gen,
                'seed': self.seed
            }
            
            json_file, conv_file = ResultsWriter.write_solution(
                instance_name,
                best_solution,
                instance,
                algorithm_params,
                convergence_history,
                results_dir=self.results_dir
            )
            
            sol_file = ResultsWriter.write_solution_vector(
                instance_name,
                best_solution,
                instance,
                results_dir=self.results_dir
            )
            
            if self.verbose:
                print(f"\nResults saved:")
                print(f"  JSON: {json_file}")
                print(f"  Convergence: {conv_file}")
                print(f"  Solution: {sol_file}")
                print(f"Elapsed time: {elapsed_time:.2f}s")
            
            return {
                'instance': instance_name,
                'success': True,
                'profit': float(best_solution.profit),
                'travel_time': float(best_solution.travel_time),
                'total_value': float(best_solution.total_value),
                'total_weight': float(best_solution.total_weight),
                'time_elapsed': elapsed_time,
                'json_file': json_file,
                'conv_file': conv_file,
                'sol_file': sol_file
            }
        
        except Exception as e:
            if self.verbose:
                print(f"ERROR: {str(e)}")
                import traceback
                traceback.print_exc()
            
            return {
                'instance': instance_name,
                'success': False,
                'error': str(e)
            }
    
    def run_batch(self, instance_list: List[str] = None):
        """Run MA on multiple instances"""
        
        if instance_list is None:
            loader = TTPInstanceLoader()
            instance_files = loader.list_instances(self.instances_dir)
            instance_list = [os.path.join(self.instances_dir, f) for f in instance_files]
        
        if not instance_list:
            print(f"No instances found in {self.instances_dir}")
            return []
        
        results = []
        
        print(f"\n{'='*70}")
        print(f"BATCH EXPERIMENT: {len(instance_list)} instances")
        print(f"{'='*70}")
        print(f"Parameters: pop_size={self.pop_size}, ls_prob={self.ls_prob}, " +
              f"max_gen={self.max_gen}")
        
        for i, instance_file in enumerate(instance_list, 1):
            print(f"\n[{i}/{len(instance_list)}] Processing {os.path.basename(instance_file)}")
            result = self.run_single_instance(instance_file)
            results.append(result)
        
        # Summary
        successful = [r for r in results if r['success']]
        
        print(f"\n{'='*70}")
        print(f"BATCH SUMMARY")
        print(f"{'='*70}")
        print(f"Total: {len(results)} instances")
        print(f"Successful: {len(successful)}")
        print(f"Failed: {len(results) - len(successful)}")
        
        if successful:
            profits = [r['profit'] for r in successful]
            times = [r['time_elapsed'] for r in successful]
            
            print(f"\nProfit statistics:")
            print(f"  Best:    {max(profits):.2f}")
            print(f"  Average: {np.mean(profits):.2f}")
            print(f"  Worst:   {min(profits):.2f}")
            
            print(f"\nTime statistics:")
            print(f"  Total:   {sum(times):.2f}s")
            print(f"  Average: {np.mean(times):.2f}s")
            print(f"  Per run: {np.mean(times):.2f}s")
        
        # Save batch summary
        summary_file = os.path.join(
            self.results_dir,
            f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(summary_file, 'w') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'total_instances': len(results),
                'successful': len(successful),
                'parameters': {
                    'population_size': self.pop_size,
                    'ls_probability': self.ls_prob,
                    'max_generations': self.max_gen,
                    'seed': self.seed
                },
                'results': results
            }, f, indent=2)
        
        print(f"\nBatch summary saved: {summary_file}")
        print(f"{'='*70}\n")
        
        return results


def main():
    """Main entry point"""
    
    parser = argparse.ArgumentParser(
        description='Memetic Algorithm Runner for TTP'
    )
    
    parser.add_argument(
        '--mode',
        choices=['single', 'batch'],
        default='batch',
        help='Run on single instance or batch of instances'
    )
    
    parser.add_argument(
        '--instance',
        type=str,
        help='Path to specific .ttp instance file (for single mode)'
    )
    
    parser.add_argument(
        '--instances-dir',
        default='instances',
        help='Directory containing .ttp files'
    )
    
    parser.add_argument(
        '--results-dir',
        default='results',
        help='Directory to save results'
    )
    
    parser.add_argument(
        '--pop-size',
        type=int,
        default=100,
        help='Population size'
    )
    
    parser.add_argument(
        '--ls-prob',
        type=float,
        default=0.2,
        help='Local search probability'
    )
    
    parser.add_argument(
        '--max-gen',
        type=int,
        default=100,
        help='Maximum generations'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    # Create experiment runner
    experiment = MAExperiment(
        instances_dir=args.instances_dir,
        results_dir=args.results_dir,
        population_size=args.pop_size,
        ls_probability=args.ls_prob,
        max_generations=args.max_gen,
        seed=args.seed,
        verbose=args.verbose
    )
    
    # Run experiment
    if args.mode == 'single':
        if not args.instance:
            print("ERROR: --instance required for single mode")
            sys.exit(1)
        
        if not os.path.exists(args.instance):
            print(f"ERROR: Instance file not found: {args.instance}")
            sys.exit(1)
        
        experiment.run_single_instance(args.instance)
    
    else:  # batch mode
        experiment.run_batch()


if __name__ == '__main__':
    main()