# Memetic Algorithm for Travelling Thief Problem (TTP)
# Based on: Mei, Li, Yao (2016) - "On Investigation of Interdependence Between Sub-Problems"
# Implementation with enhancements for GECCO 2019 bi-objective competition

import numpy as np
from typing import Tuple, List, Dict
import random
from dataclasses import dataclass

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class TTPInstance:
    """Represents a TTP problem instance"""
    n_cities: int
    n_items: int
    capacity: float
    min_speed: float
    max_speed: float
    rent_ratio: float
    cities: np.ndarray
    items: List[Dict]
    distance_matrix: np.ndarray

@dataclass
class TTPSolution:
    """Represents a TTP solution"""
    tour: np.ndarray
    packing_plan: np.ndarray
    profit: float = None
    travel_time: float = None
    total_value: float = None
    total_weight: float = None

# ============================================================================
# EVALUATOR - Single Objective (Paper Implementation)
# ============================================================================

class TTPEvaluator:
    """Evaluates TTP solutions - O(nm) complexity per evaluation"""
    
    def __init__(self, instance: TTPInstance):
        self.instance = instance
        self.eval_cache = {}
    
    def evaluate(self, tour: np.ndarray, packing_plan: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Returns: (profit, travel_time, total_value, total_weight)
        
        Algorithm from paper (Algo 4):
        1. Track current weight as we traverse tour
        2. At each city, pick items that were assigned there
        3. Update speed based on current weight
        4. Accumulate travel time
        5. Calculate profit = total_value - rental_cost
        """
        n = self.instance.n_cities
        m = self.instance.n_items
        
        # Sum up picked items
        total_value = 0.0
        total_weight = 0.0
        
        for item_idx in range(m):
            if packing_plan[item_idx] >= 0:
                total_value += self.instance.items[item_idx]['value']
                total_weight += self.instance.items[item_idx]['weight']
        
        # Check capacity constraint
        if total_weight > self.instance.capacity:
            return -float('inf'), float('inf'), total_value, total_weight
        
        # Calculate travel time with weight-dependent speed
        travel_time = 0.0
        current_weight = 0.0
        
        for i in range(n):
            next_i = (i + 1) % n
            current_city = tour[i]
            next_city = tour[next_i]
            
            # Pick up items at current city
            for item_idx in range(m):
                if packing_plan[item_idx] == current_city:
                    current_weight += self.instance.items[item_idx]['weight']
            
            # Speed formula (Eq. 1 in paper)
            speed = self.instance.max_speed - \
                    (self.instance.max_speed - self.instance.min_speed) * \
                    (current_weight / self.instance.capacity)
            
            # Add travel time
            distance = self.instance.distance_matrix[current_city, next_city]
            travel_time += distance / speed
        
        # Profit calculation
        rental_cost = self.instance.rent_ratio * travel_time
        profit = total_value - rental_cost
        
        return profit, travel_time, total_value, total_weight

# ============================================================================
# GENETIC OPERATORS (From Paper Section 3.1-3.2)
# ============================================================================

class GeneticOperators:
    """TSP and KP genetic operators as described in paper"""
    
    @staticmethod
    def ordered_crossover(parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """
        Ordered Crossover (OX) for TSP
        From paper: preserves relative city order
        Complexity: O(n)
        """
        n = len(parent1)
        p = np.random.randint(0, n-1)
        q = np.random.randint(p+1, n)
        
        child = np.full(n, -1, dtype=int)
        child[p:q] = parent1[p:q]
        
        pointer = 0
        for i in range(n):
            if child[i] == -1:
                while parent2[pointer] in child:
                    pointer += 1
                child[i] = parent2[pointer]
                pointer += 1
        
        return child
    
    @staticmethod
    def one_point_crossover(parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """
        One-Point Crossover (OPX) for KP/packing
        From paper: simple cut and paste
        Complexity: O(m)
        """
        m = len(parent1)
        p = np.random.randint(1, m)
        child = np.concatenate([parent1[:p], parent2[p:]])
        return child
    
    @staticmethod
    def two_opt_move(tour: np.ndarray, i: int, j: int) -> np.ndarray:
        """Reverse segment between positions i+1 and j"""
        new_tour = tour.copy()
        new_tour[i+1:j+1] = tour[i+1:j+1][::-1]
        return new_tour
    
    @staticmethod
    def flip_move(packing: np.ndarray, item_idx: int, new_city: int) -> np.ndarray:
        """Change which city item is picked from"""
        new_packing = packing.copy()
        new_packing[item_idx] = new_city
        return new_packing

# ============================================================================
# LOCAL SEARCH HEURISTICS (From Paper Section 3.1-3.2)
# ============================================================================

class LocalSearch:
    """Local search procedures (2-opt, Flip, Exchange)"""
    
    @staticmethod
    def two_opt(tour: np.ndarray, distance_matrix: np.ndarray, 
                evaluator, packing_plan: np.ndarray, 
                max_iterations: int = 100) -> Tuple[np.ndarray, bool]:
        """
        2-opt local search for tour (Algo 2 in paper)
        
        Neighborhood: O(n^2) - all possible edge reversals
        For large n, sample random edges instead
        """
        n = len(tour)
        best_tour = tour.copy()
        best_profit, _, _, _ = evaluator.evaluate(best_tour, packing_plan)
        improved = False
        
        iteration = 0
        while iteration < max_iterations:
            iteration += 1
            found_improvement = False
            
            # For large instances, sample edges
            if n > 100:
                # Random sampling
                for _ in range(min(n, 50)):
                    i = np.random.randint(0, n-2)
                    j = np.random.randint(i+2, n)
                    new_tour = GeneticOperators.two_opt_move(best_tour, i, j)
                    new_profit, _, _, _ = evaluator.evaluate(new_tour, packing_plan)
                    
                    if new_profit > best_profit:
                        best_tour = new_tour
                        best_profit = new_profit
                        found_improvement = True
                        improved = True
                        break
            else:
                # Exhaustive search for small instances
                for i in range(n-1):
                    for j in range(i+2, n):
                        new_tour = GeneticOperators.two_opt_move(best_tour, i, j)
                        new_profit, _, _, _ = evaluator.evaluate(new_tour, packing_plan)
                        
                        if new_profit > best_profit:
                            best_tour = new_tour
                            best_profit = new_profit
                            found_improvement = True
                            improved = True
                            break
                    if found_improvement:
                        break
            
            if not found_improvement:
                break
        
        return best_tour, improved
    
    @staticmethod
    def flip(packing_plan: np.ndarray, instance: TTPInstance, 
             evaluator, tour: np.ndarray, 
             max_iterations: int = 50) -> Tuple[np.ndarray, bool]:
        """
        Flip local search for packing (Algo 3 in paper)
        Moves items to different cities or removes them
        """
        m = instance.n_items
        best_plan = packing_plan.copy()
        best_profit, _, _, _ = evaluator.evaluate(tour, best_plan)
        improved = False
        
        iteration = 0
        while iteration < max_iterations:
            iteration += 1
            found_improvement = False
            
            if m > 100:
                # Sample items randomly
                for _ in range(min(m, 50)):
                    item_idx = np.random.randint(0, m)
                    # Try random city or not picking
                    candidates = list(range(instance.n_cities)) + [-1]
                    new_city = random.choice(candidates)
                    
                    new_plan = GeneticOperators.flip_move(best_plan, item_idx, new_city)
                    new_profit, _, _, _ = evaluator.evaluate(tour, new_plan)
                    
                    if new_profit > best_profit:
                        best_plan = new_plan
                        best_profit = new_profit
                        found_improvement = True
                        improved = True
                        break
            else:
                # Exhaustive for small instances
                for item_idx in range(m):
                    candidates = list(range(instance.n_cities)) + [-1]
                    for new_city in candidates:
                        new_plan = GeneticOperators.flip_move(best_plan, item_idx, new_city)
                        new_profit, _, _, _ = evaluator.evaluate(tour, new_plan)
                        
                        if new_profit > best_profit:
                            best_plan = new_plan
                            best_profit = new_profit
                            found_improvement = True
                            improved = True
                            break
                    if found_improvement:
                        break
            
            if not found_improvement:
                break
        
        return best_plan, improved

# ============================================================================
# MEMETIC ALGORITHM (Paper Algorithm 5-6)
# ============================================================================

class MemeticAlgorithm:
    """
    Memetic Algorithm for TTP as described in Mei, Li, Yao (2016)
    
    Key innovation: Solves TTP as a whole rather than decomposing into TSP+KP
    This respects the non-linear interdependence shown in Equations (11)-(15)
    """
    
    def __init__(self, instance: TTPInstance, population_size: int = 30, 
                 ls_probability: float = 0.2, seed: int = None):
        """
        Initialize Memetic Algorithm
        
        Args:
            instance: TTP problem instance
            population_size: N in Algorithm 5
            ls_probability: P_ls in Algorithm 5
            seed: for reproducibility
        """
        self.instance = instance
        self.pop_size = population_size
        self.ls_prob = ls_probability
        self.evaluator = TTPEvaluator(instance)
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.population: List[TTPSolution] = []
        self.best_solution: TTPSolution = None
        self.generation = 0
        
        # Tracking
        self.history = {
            'best_profit': [],
            'avg_profit': [],
            'generation': []
        }
    
    def initialize_population(self):
        """
        Random initialization (Line 2 of Algorithm 5)
        """
        self.population = []
        
        for _ in range(self.pop_size):
            # Random tour
            tour = np.random.permutation(self.instance.n_cities)
            
            # Random packing: greedy approach based on value/weight ratio
            packing_plan = np.full(self.instance.n_items, -1, dtype=int)
            
            # Sort items by value/weight ratio
            item_scores = []
            for i in range(self.instance.n_items):
                ratio = self.instance.items[i]['value'] / \
                       (self.instance.items[i]['weight'] + 1e-6)
                item_scores.append((i, ratio))
            
            item_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Pack greedily
            current_weight = 0.0
            for item_idx, _ in item_scores:
                item = self.instance.items[item_idx]
                if current_weight + item['weight'] <= self.instance.capacity:
                    packing_plan[item_idx] = item['city']
                    current_weight += item['weight']
            
            profit, travel_time, total_value, total_weight = \
                self.evaluator.evaluate(tour, packing_plan)
            
            solution = TTPSolution(
                tour=tour,
                packing_plan=packing_plan,
                profit=profit,
                travel_time=travel_time,
                total_value=total_value,
                total_weight=total_weight
            )
            
            self.population.append(solution)
        
        # Sort by fitness
        self.population.sort(key=lambda s: s.profit, reverse=True)
        self.best_solution = self.population[0]
    
    def selection(self) -> Tuple[TTPSolution, TTPSolution]:
        """Tournament selection with tournament size 2"""
        idx1 = np.random.randint(0, self.pop_size)
        idx2 = np.random.randint(0, self.pop_size)
        p1 = self.population[min(idx1, idx2)]
        
        idx1 = np.random.randint(0, self.pop_size)
        idx2 = np.random.randint(0, self.pop_size)
        p2 = self.population[min(idx1, idx2)]
        
        return p1, p2
    
    def crossover(self, parent1: TTPSolution, parent2: TTPSolution) -> TTPSolution:
        """
        Crossover: Apply OX to tour and OPX to packing (Algo 6, lines 6-7)
        """
        tour = GeneticOperators.ordered_crossover(parent1.tour, parent2.tour)
        packing = GeneticOperators.one_point_crossover(parent1.packing_plan, 
                                                       parent2.packing_plan)
        
        profit, travel_time, total_value, total_weight = \
            self.evaluator.evaluate(tour, packing)
        
        return TTPSolution(
            tour=tour,
            packing_plan=packing,
            profit=profit,
            travel_time=travel_time,
            total_value=total_value,
            total_weight=total_weight
        )
    
    def local_search(self, solution: TTPSolution) -> TTPSolution:
        """
        Local search: 2-opt on tour + Flip on packing (Algo 6, lines 14-21)
        Uses union of all neighborhoods for exploration
        """
        tour = solution.tour.copy()
        packing = solution.packing_plan.copy()
        
        # Apply 2-opt to tour
        tour, _ = LocalSearch.two_opt(
            tour, self.instance.distance_matrix, self.evaluator, packing, max_iterations=20
        )
        
        # Apply Flip to packing
        packing, _ = LocalSearch.flip(
            packing, self.instance, self.evaluator, tour, max_iterations=20
        )
        
        profit, travel_time, total_value, total_weight = \
            self.evaluator.evaluate(tour, packing)
        
        return TTPSolution(
            tour=tour,
            packing_plan=packing,
            profit=profit,
            travel_time=travel_time,
            total_value=total_value,
            total_weight=total_weight
        )
    
    def step(self):
        """
        One generation of MA (Algorithm 6)
        """
        offspring = []
        
        # Generate N_off offspring
        for _ in range(self.pop_size):
            # Selection
            parent1, parent2 = self.selection()
            
            # Crossover
            child = self.crossover(parent1, parent2)
            
            # Local search with probability P_ls
            if np.random.random() < self.ls_prob:
                child = self.local_search(child)
            
            offspring.append(child)
        
        # Combine and select best N individuals
        combined = self.population + offspring
        combined.sort(key=lambda s: s.profit, reverse=True)
        self.population = combined[:self.pop_size]
        
        # Update best
        if self.population[0].profit > self.best_solution.profit:
            self.best_solution = self.population[0]
        
        # Track history
        self.generation += 1
        self.history['generation'].append(self.generation)
        self.history['best_profit'].append(self.best_solution.profit)
        
        avg_profit = np.mean([sol.profit for sol in self.population])
        self.history['avg_profit'].append(avg_profit)
        
        return self.best_solution
    
    def optimize(self, max_generations: int = 100, verbose: bool = True):
        """
        Run optimization loop (Algorithm 5, lines 4-10)
        """
        self.initialize_population()
        
        if verbose:
            print("\n" + "="*70)
            print("MEMETIC ALGORITHM FOR TTP")
            print("="*70)
            print(f"Instance: {self.instance.n_cities} cities, {self.instance.n_items} items")
            print(f"Parameters: pop_size={self.pop_size}, ls_prob={self.ls_prob}")
            print(f"Capacity: {self.instance.capacity} (utility: 1={self.instance.max_speed}/2={self.instance.min_speed})")
            print("="*70)
            print(f"Initial best profit: {self.best_solution.profit:.2f}")
        
        for gen in range(max_generations):
            best = self.step()
            
            if verbose and (gen + 1) % 10 == 0:
                avg = np.mean([sol.profit for sol in self.population])
                print(f"Generation {gen+1:3d}: Best = {best.profit:12.2f}, " + 
                      f"Avg = {avg:12.2f}, Range = {best.profit - self.population[-1].profit:.2f}")
        
        if verbose:
            print("="*70)
            print(f"Final best profit: {self.best_solution.profit:.2f}")
            print(f"Solution quality: value={self.best_solution.total_value:.2f}, " + 
                  f"weight={self.best_solution.total_weight:.2f}/{self.instance.capacity}, " +
                  f"time={self.best_solution.travel_time:.2f}")
            print("="*70)
        
        return self.best_solution

# ============================================================================
# HELPER FUNCTIONS FOR COMPETITION
# ============================================================================

def create_synthetic_instance(n_cities: int = 20, n_items: int = 30, 
                             capacity_ratio: float = 0.5, seed: int = 42) -> TTPInstance:
    """Create synthetic TTP benchmark instance"""
    np.random.seed(seed)
    
    # Random city coordinates
    cities = np.random.uniform(0, 1000, (n_cities, 2))
    
    # Euclidean distance matrix
    distance_matrix = np.zeros((n_cities, n_cities))
    for i in range(n_cities):
        for j in range(n_cities):
            distance_matrix[i, j] = np.linalg.norm(cities[i] - cities[j])
    
    # Random items
    items = []
    total_weight = 0
    for _ in range(n_items):
        weight = np.random.randint(1, 20)
        value = np.random.randint(10, 200)
        city = np.random.randint(0, n_cities)
        items.append({'weight': weight, 'value': value, 'city': city})
        total_weight += weight
    
    capacity = int(total_weight * capacity_ratio)
    
    return TTPInstance(
        n_cities=n_cities,
        n_items=n_items,
        capacity=capacity,
        min_speed=1.0,
        max_speed=2.0,
        rent_ratio=0.1,
        cities=cities,
        items=items,
        distance_matrix=distance_matrix
    )

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Create test instance
    instance = create_synthetic_instance(n_cities=20, n_items=30, seed=42)
    
    # Run MA
    ma = MemeticAlgorithm(instance, population_size=20, ls_probability=0.2, seed=42)
    best = ma.optimize(max_generations=50, verbose=True)
    
    print("\nBest Solution Found:")
    print(f"  Profit: {best.profit:.2f}")
    print(f"  Value: {best.total_value:.2f}")
    print(f"  Weight: {best.total_weight:.2f}/{instance.capacity}")
    print(f"  Travel time: {best.travel_time:.2f}")
    print(f"  Items picked: {np.sum(best.packing_plan >= 0)}/{instance.n_items}")