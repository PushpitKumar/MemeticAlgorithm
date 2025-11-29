from memetic_algorithm_ttp_copy import read_ttp_instance, memetic_algorithm, write_solution

def main():
    instance_name = input("Enter instance name: ")
    instance_path = "instances/" + instance_name
    instance = read_ttp_instance(instance_path)

    solution = memetic_algorithm(
        instance,
        population_size=100,
        max_generations=100,
        time_budget=6000000000000000.0
    )

    output_file_prefix = "results/" + "G4_" + instance_name 
    write_solution(solution, instance, output_file_prefix)

    print("Best fitness:", solution.fitness)

if __name__ == "__main__":
    main()