"""
Memetic Algorithm for the Travelling Thief Problem (TTP)
Implementation based on methodology from Mei et al. (2014) and Laszczyk & Myszkowski (2019)
"""

import numpy as np
import random
import time
from typing import List, Tuple
import copy

# DATA STRUCTURES

class TTPInstance:
    """Represents a TTP problem instance"""
    
    def __init__(self):
        self.name = ""
        self.num_of_cities = 0
        self.num_of_items = 0
        self.knapsack_capacity = 0
        self.min_speed = 0.0
        self.max_speed = 0.0
        self.rental_rate = 0.0
        
        # City coordinates (n x 2 array)
        self.city_coordinates = None
        
        # Distance matrix (n x n)
        self.distance_matrix = None
        
        # Items: list of (profit, weight, city_index) tuples
        self.items = []

    def compute_distance_matrix(self):
        """Precompute CEIL_2D distances between all cities (GECCO format)."""
        n = self.num_of_cities
        self.distance_matrix = np.zeros((n, n), dtype=float)

        for i in range(n):
            xi, yi = self.city_coordinates[i]
            for j in range(i + 1, n):
                xj, yj = self.city_coordinates[j]
                dx = xi - xj
                dy = yi - yj
                dist = np.sqrt(dx * dx + dy * dy)
                dist = int(np.ceil(dist))     # CEIL_2D
                self.distance_matrix[i, j] = dist
                self.distance_matrix[j, i] = dist


class Solution:
    """Represents a TTP solution (tour + packing)"""
    
    def __init__(self, tour: List[int], packing: List[int]):
        self.tour = tour  # List of city indices
        self.packing = packing  # Binary list of item selections
        self.fitness = None
        self.total_profit = 0
        self.total_time = 0
        self.total_weight = 0
        
    def copy(self):
        """Create a deep copy of this solution"""
        new_solution = Solution(self.tour.copy(), self.packing.copy())
        new_solution.fitness = self.fitness
        new_solution.total_profit = self.total_profit
        new_solution.total_time = self.total_time
        new_solution.total_weight = self.total_weight
        return new_solution


# FITNESS EVALUATION

def evaluate_fitness(solution: Solution, instance: TTPInstance) -> float:
    """
    Evaluate the TTP objective function for a solution.
    
    Fitness = Total_Profit - Rental_Rate * Travel_Time
    
    Critical: Weight accumulation must be tracked segment-by-segment!
    """
    tour = solution.tour
    packing = solution.packing
    n = len(tour)
    
    # Calculate total profit and weight
    total_profit = 0
    total_weight = 0
    
    for item_index, is_selected in enumerate(packing):
        if is_selected == 1:
            profit, weight, city = instance.items[item_index]
            total_profit += profit
            total_weight += weight
    
    # Check feasibility
    if total_weight > instance.knapsack_capacity:
        # Infeasible solution - large penalty
        solution.fitness = -1e12
        solution.total_profit = 0
        solution.total_time = 0
        solution.total_weight = total_weight
        return solution.fitness
    
    # Calculate accumulated weight at each city
    # weight_at_city[i] = total weight of items picked at cities visited up to position i
    weight_at_city = [0] * n # To track or accumulate a value for each city
    # if n = 5, weight_at_city = [0,0,0,0,0]
    
    for item_index, is_selected in enumerate(packing):
        if is_selected == 1:
            profit, weight, item_city = instance.items[item_index]
            
            # Find position in tour where this city is visited
            for pos, city in enumerate(tour):
                if city == item_city:
                    # Accumulate weight from this position onward
                    for k in range(pos, n):
                        weight_at_city[k] += weight
                    break
    
    # Calculate travel time considering weight
    total_time = 0.0
    
    for i in range(n):
        current_city = tour[i]
        next_city = tour[(i + 1) % n]
        distance = instance.distance_matrix[current_city][next_city]
        
        # Velocity depends on accumulated weight at current position
        current_weight = weight_at_city[i]
        if current_weight < 0:
            current_weight = 0
        elif current_weight > instance.knapsack_capacity:
            current_weight = instance.knapsack_capacity

        velocity = instance.max_speed - (current_weight / instance.knapsack_capacity) * \
                   (instance.max_speed - instance.min_speed)

        if velocity < instance.min_speed:
            velocity = instance.min_speed
        
        # Add segment time
        total_time += distance / velocity
    
    # Calculate fitness
    fitness = total_profit - instance.rental_rate * total_time
    
    # Store in solution
    solution.fitness = fitness
    solution.total_profit = total_profit
    solution.total_time = total_time
    solution.total_weight = total_weight
    
    return fitness


# INITIALIZATION

def random_feasible_packing(instance: TTPInstance, p: float = 0.1) -> List[int]:
    packing = [0] * instance.num_of_items
    current_weight = 0
    for item_index, (profit, weight, city) in enumerate(instance.items):
        if random.random() < p and current_weight + weight <= instance.knapsack_capacity:
            packing[item_index] = 1
            current_weight += weight
    return packing


def initialize_random(instance: TTPInstance) -> Solution:
    """Create a random solution with fixed start city 0."""
    cities = list(range(instance.num_of_cities))
    # keep 0 at front
    tour = [0] + random.sample(cities[1:], len(cities) - 1)

    packing = random_feasible_packing(instance, p=0.1)

    solution = Solution(tour, packing)
    evaluate_fitness(solution, instance)
    return solution


def initialize_greedy(instance: TTPInstance) -> Solution:
    """Create a greedy solution using nearest neighbor + greedy packing"""
    
    # Greedy tour: nearest neighbor heuristic
    tour = [0]  # Start from city 0
    unvisited = set(range(1, instance.num_of_cities))
    
    while unvisited:
        current = tour[-1]
        # Find nearest unvisited city
        nearest = min(unvisited, 
                     key=lambda city: instance.distance_matrix[current][city])
        tour.append(nearest)
        unvisited.remove(nearest)
    
    # Greedy packing: sort by profit/weight ratio
    item_ratios = []
    for index, (profit, weight, city) in enumerate(instance.items):
        if weight > 0:
            ratio = profit / weight
            item_ratios.append((index, ratio))
    
    item_ratios.sort(key=lambda x: x[1], reverse=True)
    
    # Greedily add items
    packing = [0] * instance.num_of_items
    current_weight = 0
    
    for item_index, ratio in item_ratios:
        profit, weight, city = instance.items[item_index]
        if current_weight + weight <= instance.knapsack_capacity:
            packing[item_index] = 1
            current_weight += weight
    
    solution = Solution(tour, packing)
    evaluate_fitness(solution, instance)
    
    return solution


# GENETIC OPERATORS

def order_crossover(parent1_tour: List[int], parent2_tour: List[int]) -> List[int]:
    """
    Order Crossover (OX) for TSP tours.
    Preserves subsequences from both parents.
    """
    n = len(parent1_tour)
    
    # Select two random crossover points
    i, j = sorted(random.sample(range(n), 2))
    
    # Initialize offspring with segment from parent1
    offspring = [-1] * n
    offspring[i:j] = parent1_tour[i:j]
    
    # Fill remaining positions from parent2
    ptr = j
    for city in parent2_tour[j:] + parent2_tour[:j]:
        if city not in offspring:
            offspring[ptr] = city
            ptr = (ptr + 1) % n
            if ptr == i:
                break
    
    return offspring


def uniform_crossover(parent1_pack: List[int], parent2_pack: List[int]) -> List[int]:
    """
    Uniform crossover for packing.
    Each item inherited randomly from either parent.
    """
    offspring = []
    for i in range(len(parent1_pack)):
        if random.random() < 0.5:
            offspring.append(parent1_pack[i])
        else:
            offspring.append(parent2_pack[i])
    
    return offspring


def swap_mutation(tour: List[int], mutation_rate: float) -> List[int]:
    """
    Swap mutation for tours.
    Exchange positions of random city pairs.
    """
    tour = tour.copy()
    n = len(tour)
    num_swaps = max(1, int(n * mutation_rate))
    
    for _ in range(num_swaps):
        i, j = random.sample(range(n), 2)
        tour[i], tour[j] = tour[j], tour[i]
    
    return tour


def bitflip_mutation(packing: List[int], mutation_rate: float) -> List[int]:
    """
    Bitflip mutation for packing.
    Toggle item inclusion with given probability.
    """
    packing = packing.copy()
    
    for i in range(len(packing)):
        if random.random() < mutation_rate:
            packing[i] = 1 - packing[i]
    
    return packing


def tournament_select(population: List[Solution], tournament_size: int = 2) -> Solution:
    """
    Tournament selection.
    Select best individual from random tournament.
    """
    tournament = random.sample(population, tournament_size)
    return max(tournament, key=lambda sol: sol.fitness if sol.fitness is not None else -1e12)

def repair_tour_start_at_zero(tour: List[int]) -> List[int]:
    """Ensure city 0 is at position 0 in the tour."""
    tour = tour.copy()
    idx0 = tour.index(0)
    if idx0 != 0:
        # rotate tour so that 0 is first
        tour = tour[idx0:] + tour[:idx0]
    return tour


# LOCAL SEARCH OPERATORS

def two_opt_local_search(solution: Solution, instance: TTPInstance, 
                        max_iterations: int = 50) -> Solution:
    """
    2-OPT local search for tour improvement.
    Reverses tour segments to reduce distance.
    """
    solution = solution.copy()
    n = len(solution.tour)
    
    improved = True
    iterations = 0
    
    while improved and iterations < max_iterations:
        improved = False
        best_fitness = solution.fitness
        
        for i in range(n - 1):
            for j in range(i + 2, n):
                # Reverse segment [i+1, j]
                new_tour = solution.tour[:i+1] + solution.tour[i+1:j+1][::-1] + solution.tour[j+1:]
                new_tour = repair_tour_start_at_zero(new_tour)
                new_solution = Solution(new_tour, solution.packing.copy())
                new_fitness = evaluate_fitness(new_solution, instance)
                
                if new_fitness > best_fitness:
                    solution = new_solution
                    best_fitness = new_fitness
                    improved = True
                    break
            
            if improved:
                break
        
        iterations += 1
    
    return solution


def bitflip_local_search(solution: Solution, instance: TTPInstance, 
                         max_iterations: int = 50) -> Solution:
    """
    Bitflip local search for packing improvement.
    Toggle items to improve objective.
    """
    solution = solution.copy()
    m = len(solution.packing)
    
    improved = True
    iterations = 0
    
    while improved and iterations < max_iterations:
        improved = False
        best_fitness = solution.fitness
        
        for item_index in range(m):
            # Try toggling this item
            new_packing = solution.packing.copy()
            new_packing[item_index] = 1 - new_packing[item_index]
            
            new_solution = Solution(solution.tour.copy(), new_packing)
            new_fitness = evaluate_fitness(new_solution, instance)
            
            # Only accept if feasible and better
            if new_solution.total_weight <= instance.knapsack_capacity:
                if new_fitness > best_fitness:
                    solution = new_solution
                    best_fitness = new_fitness
                    improved = True
        
        iterations += 1
    
    return solution


# MEMETIC ALGORITHM

def memetic_algorithm(instance: TTPInstance, 
                     population_size: int = 100,
                     max_generations: int = 500,
                     time_budget: float = 600.0,
                     tour_mutation_rate: float = 0.05,
                     packing_mutation_rate: float = 0.05,
                     local_search_rate: float = 0.5,
                     two_opt_iterations: int = 50,
                     bitflip_iterations: int = 50) -> Solution:
    """
    Main memetic algorithm for TTP.
    
    Returns the best solution found within time budget.
    """
    
    print(f"Starting Memetic Algorithm...")
    print(f"Instance: {instance.num_of_cities} cities, {instance.num_of_items} items")
    print(f"Population: {population_size}, Time budget: {time_budget}s\n")
    
    start_time = time.time()
    
    # Initialize population
    print("Initializing population...")
    population = []
    
    # Mix of greedy and random initialization
    for i in range(population_size):
        if i < population_size // 4:  # 25% greedy
            sol = initialize_greedy(instance)
        else:  # 75% random
            sol = initialize_random(instance)
        population.append(sol)
    
    # Track best solution
    best_solution = max(population, key=lambda s: s.fitness)
    print(f"Initial best fitness: {best_solution.fitness:.2f}")
    print(f"  Profit: {best_solution.total_profit:.2f}, Time: {best_solution.total_time:.2f}\n")
    
    generation = 0
    
    # Main evolution loop
    while (time.time() - start_time) < time_budget and generation < max_generations:
        
        offspring_population = []
        
        # Create offspring
        for _ in range(population_size):
            # Parent selection
            parent1 = tournament_select(population, tournament_size=2)
            parent2 = tournament_select(population, tournament_size=2)
            
            # Crossover
            child_tour = order_crossover(parent1.tour, parent2.tour)
            child_packing = uniform_crossover(parent1.packing, parent2.packing)
            
            # Mutation
            child_tour = swap_mutation(child_tour, tour_mutation_rate)
            child_tour = repair_tour_start_at_zero(child_tour)
            child_packing = bitflip_mutation(child_packing, packing_mutation_rate)
            
            child = Solution(child_tour, child_packing)
            evaluate_fitness(child, instance)
            
            # Local search (probabilistic)
            if random.random() < local_search_rate:
                if random.random() < 0.7:  # 70% 2-OPT
                    child = two_opt_local_search(child, instance, two_opt_iterations)
                else:  # 30% bitflip
                    child = bitflip_local_search(child, instance, bitflip_iterations)
            
            offspring_population.append(child)
        
        # Elitist selection
        combined = population + offspring_population
        combined.sort(key=lambda s: s.fitness, reverse=True)
        population = combined[:population_size]

        
        # Update best solution
        current_best = population[0]
        if current_best.fitness > best_solution.fitness:
            best_solution = current_best.copy()
            print(f"Gen {generation}: New best fitness: {best_solution.fitness:.2f}")
            print(f"  Profit: {best_solution.total_profit:.2f}, Time: {best_solution.total_time:.2f}")
        
        print(f"Gen {generation+1} complete!")
        generation += 1
        
        # Progress report every 10 generations
        if generation % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Gen {generation}: Best={best_solution.fitness:.2f}, "
                  f"Avg={np.mean([s.fitness for s in population]):.2f}, "
                  f"Time={elapsed:.1f}s")
    
    elapsed_time = time.time() - start_time
    print(f"\nFinished after {generation} generations in {elapsed_time:.2f}s")
    print(f"Final best fitness: {best_solution.fitness:.2f}")
    print(f"  Profit: {best_solution.total_profit:.2f}")
    print(f"  Travel time: {best_solution.total_time:.2f}")
    print(f"  Weight used: {best_solution.total_weight}/{instance.knapsack_capacity}")
    
    return best_solution


# PART 7: FILE I/O FOR TTP INSTANCES

def read_ttp_instance(filename: str) -> TTPInstance:
    """
    Reads a TTP instance file in standard format.
    
    Format expected:
    - PROBLEM NAME: <name>
    - KNAPSACK DATA TYPE: ...
    - DIMENSION: <num_cities>
    - NUMBER OF ITEMS: <num_items>
    - CAPACITY OF KNAPSACK: <capacity>
    - MIN SPEED: <min_speed>
    - MAX SPEED: <max_speed>
    - RENTING RATIO: <rental_rate>
    - NODE_COORD_SECTION (cities)
    - EDGE_WEIGHT_TYPE: CEIL_2D
    - ITEMS SECTION (items)
    """
    
    instance = TTPInstance()
    
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    # Parse header
    for line in lines:
        line = line.strip()
        
        if line.startswith('PROBLEM NAME'):
            instance.name = line.split(':')[1].strip()
        elif line.startswith('DIMENSION'):
            instance.num_of_cities = int(line.split(':')[1].strip())
        elif line.startswith('NUMBER OF ITEMS'):
            instance.num_of_items = int(line.split(':')[1].strip())
        elif line.startswith('CAPACITY OF KNAPSACK'):
            instance.knapsack_capacity = int(line.split(':')[1].strip())
        elif line.startswith('MIN SPEED'):
            instance.min_speed = float(line.split(':')[1].strip())
        elif line.startswith('MAX SPEED'):
            instance.max_speed = float(line.split(':')[1].strip())
        elif line.startswith('RENTING RATIO'):
            instance.rental_rate = float(line.split(':')[1].strip())
        elif line.startswith('EDGE_WEIGHT_TYPE'):
            continue
        elif line.startswith('NODE_COORD_SECTION'):
            break
    
    # Parse city coordinates
    city_coordinates = []
    items = []
    reading_cities = False
    reading_items = False
    
    for line in lines:
        line = line.strip()
        
        if line.startswith('NODE_COORD_SECTION'):
            reading_cities = True
            continue
        elif line.startswith('ITEMS SECTION'):
            reading_cities = False
            reading_items = True
            continue
        
        if reading_cities and line and not line.startswith('ITEMS'):
            parts = line.split()
            if len(parts) >= 3:
                city_index = int(parts[0]) - 1  # Convert to 0-indexed
                x = float(parts[1])
                y = float(parts[2])
                city_coordinates.append([x, y])
        
        elif reading_items and line:
            parts = line.split()
            if len(parts) >= 4:
                item_index = int(parts[0]) - 1  # 0-indexed
                profit = int(parts[1])
                weight = int(parts[2])
                city = int(parts[3]) - 1  # 0-indexed
                items.append((profit, weight, city))
    
    instance.city_coordinates = np.array(city_coordinates)
    instance.items = items
    instance.compute_distance_matrix()
    
    return instance


def write_solution(solution: Solution, instance: TTPInstance, 
                   output_prefix: str):
    """
    Write solution to files in GECCO competition format.
    
    Creates two files:
    - <prefix>.x : Tour and packing plan (one city per line)
    - <prefix>.f : Fitness value and runtime
    """
    
    # Write tour file
    with open(f"{output_prefix}.x", 'w') as f:
        for city in solution.tour:
            f.write(f"{city+1}\n")
    
    # Write fitness file
    with open(f"{output_prefix}.f", 'w') as f:
        f.write(f"{solution.fitness}\n")


# EXAMPLE USAGE

# if __name__ == "__main__":
    # Example: Create a small test instance
    #print("Creating test instance...")
    
    #instance = TTPInstance()
    #instance.name = "test_instance"
    #instance.num_of_cities = 5
    #instance.num_of_items = 10
    #instance.knapsack_capacity = 50
    #instance.min_speed = 0.1
    #instance.max_speed = 1.0
    #instance.rental_rate = 0.5
    
    # Random city coordinates
    #np.random.seed(42)
    #instance.city_coordinates = np.random.rand(5, 2) * 100
    #instance.compute_distance_matrix()
    
    # Random items
    #instance.items = []
    #for i in range(10):
        #profit = random.randint(10, 50)
        #weight = random.randint(5, 15)
        #city = random.randint(0, 4)
        #instance.items.append((profit, weight, city))
    
    # Run algorithm
    #best_solution = memetic_algorithm(
    #    instance,
    #    population_size=50,
    #    max_generations=100,
    #    time_budget=30.0,  # 30 seconds for testing
    #    local_search_rate=0.5
    #)
    
    #print("\nBest solution found:")
    #print(f"Tour: {best_solution.tour}")
    #print(f"Packing: {best_solution.packing}")
    #print(f"Fitness: {best_solution.fitness:.2f}")
    
    # To use with actual TTP files:
    # instance = read_ttp_instance("path/to/instance.ttp")
    # solution = memetic_algorithm(instance)
    # write_solution(solution, instance, "output")