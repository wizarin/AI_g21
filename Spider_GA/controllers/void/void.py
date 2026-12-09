import json
import csv
import random
import numpy as np
from datetime import datetime
import os
from controller import Supervisor
# set supervisor to true

# ========================= GA SETTINGS =========================
GA_settings = {
    "state": random.randint(1,1000),    # creates a random seed value for the GA to use
    "pop_size": 100,                     # population size
    "joint_limits": {
        "hip_joint": (-157, 157),
        "thigh_joint": (-157, 157),
        "knee_joint": (-200, 100)
    },
    "generations": 100,                  # the maximum number of generations
    "tournament_size": 4,               # the number of individuals in a tournament
    "crossover_rate": 0.8,                # the probability that the crossover occurs
    "mutation_rate": 0.01,               # the probability a gene will mutate
    "sigma_start": 0.08,                # the strength of the mutation in the beginning
    "sigma_end": 0.02,                  # the strength of the mutation at the end
    "elites": 3,                        # the number of elite individuals carried to the next generation
    "patience": 100,                     # the maximum generations allowed without improving
    "target_fitness": None,             # the optimal fitness for an individual before the simulation stops
    "individual_length": 300,           # the length of an individual
    "evaluation_size": 300,             # the amount of genes used in the fitness evaluation
    "vector_interval": 5,               # the interval between each vector
    "f_height": 1,                     # the weight of the spider's height in terms of the fitness
    "f_survival": 0,                    # weight applied to how much of the gait is completed before failure
    "f_forward": 10,                     # the weight of the spider's forward movement in terms of fitness
    "f_sideways": 5,                  # the weight of the spider's sideways movement in terms of the fitness (negatively applied)
    "z_drop": 0.15,                     # the minimum allowed height of the body
    "height_gate": 0.0                  # if the spider's body goes below this height then the forward movement is worth less
}

random.seed(GA_settings["state"]) # the random seed the GA simulation is run at

# ========================= ROBOT / LEGS =========================

robot = Supervisor() # controller for physics objects 
timestep = int(robot.getBasicTimeStep()) # duration of each simulation step in ms
robot.simulationSetMode(Supervisor.SIMULATION_MODE_FAST)  # sets the simulation to a faster running speed

leg_order = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"] # names and order of the legs
joints = ["hip_joint", "thigh_joint", "knee_joint"] # joint names, same for all legs

# Default standing position vector in radians
standing_pos = [0.0, -1.0, 0.5, 0.0, -1.0, 0.5, 0.0, -1.0, 0.5, 0.0, -1.0, 0.5,
                0.0, 1.0, -0.5, 0.0, 1.0, -0.5, 0.0, 1.0, -0.5, 0.0, 1.0, -0.5] 

# Retreives gps from robot to use in simulation and enables it with the timestep so that it updates with each step
gps = robot.getDevice("gps")  
gps.enable(timestep)


# Pairs each leg_joint pair with the motor object it refers to
motors = {}
for leg in leg_order:
    for jt in joints:
        motor = robot.getDevice(f"{leg}_{jt}")
        # Raises an error if leg_joint pair cannot be found
        if motor is None:
            print(f"WARNING: motor {leg}_{jt} not found")
            continue
        motor.setVelocity(1.5) # set max velocity for the motor to 1.5
        motors[f"{leg}_{jt}"] = motor

# Advances the simulation by n timesteps and exits if it equals -1
def step(n=1):
    for _ in range(n):
        if robot.step(timestep) == -1:
            raise SystemExit

# Takes the list of vectors from the GA and applies each value to a leg in the corresponding order
def apply_vector(vector):
    i = 0
    for motor in motors.values():
        motor.setPosition(vector[i])
        i += 1

# Put all of the joints back to the starting position
def set_standing():
    i = 0
    for motor in motors.values():
        motor.setPosition(standing_pos[i])
        i += 1

set_standing() # Sets to standing position
step(int(3000 / timestep)) # steps for 3 seconds so robot can settle
standing_height = gps.getValues()[2] # Fetches z coordinate and prints below
print(f"Standing height Z = {standing_height:.4f} m")

body = robot.getSelf()
trans_f = body.getField("translation")
rot_f = body.getField("rotation")
start_t = list(trans_f.getSFVec3f())
start_r = list(rot_f.getSFRotation())

def reset_to_standing():
    body.resetPhysics() # removes any momentum from the spider so that it does not interfere with the spiders movement.   
    new_position = [start_t[0], start_t[1], start_t[2] + 0.05]
    trans_f.setSFVec3f(new_position)
    rot_f.setSFRotation(start_r)
    body.resetPhysics() # clean reset just incase
    set_standing()
    step(int(1500 / timestep)) 

# ========================= ENCODING =========================


def pop_gen():
    pop = []
    for _ in range(GA_settings["pop_size"]):
        individual = []                                  # 300 vectors
        for _ in range(GA_settings["individual_length"]):
            vector = []                                  # 24 genes
            for leg in leg_order:
                if leg[0] == "L":
                    vector.append(random.uniform(-157, 157) / 100)   # hip
                    vector.append(random.uniform(-125, -50) / 100)   # thigh
                    vector.append(random.uniform(-50, 50) / 100)   # knee
                else:
                    vector.append(random.randint(-157, 157) / 100)   # hip
                    vector.append(random.randint(50, 125) / 100)   # thigh
                    vector.append(random.randint(-50, 50) / 100)   # knee
            individual.append(vector)
        pop.append(individual)
    return pop

def decode(individual):
    return individual


# ========================= FITNESS ========================= # 
def evaluate(individual):
    fitness = evaluate_gait(individual)
    return fitness

def evaluate_gait(individual):
    reset_to_standing()                                             # same starting conditions
    start = gps.getValues()                                             # gets the spider x,y,z for reference
    z_values = []                                                   # stores the height throughout the simulation
    completed_vectors = 0                                           # tracks how many vectors it went through before termination (survival score)
    for vector in individual:                                       # each 24 angle pose in the individual
        apply_vector(vector)                                        # set the 24 angles
        for _ in range(GA_settings["vector_interval"]):             # allows the spider time to move to the pose
            step()                                                  
            z_values.append(gps.getValues()[2])                     # appends the z height
        completed_vectors = completed_vectors + 1                                                 # breaks if it is
    end = gps.getValues()                                           # checks the end position

    total_steps = len(individual) * GA_settings["vector_interval"]  # how many simulation steps has passed for the individual
    while len(z_values) < total_steps:
        z_values.append(z_values[-1])                               # if the simulation ended early, it pads it with the last z_values
    height_total = 0
    for z in z_values:                                              # loops through recorded heights
        height_total += min(max(z, 0.0), standing_height)           # limits each height value so that its between 0 and the standing height
    height = (height_total / total_steps / standing_height) if standing_height > 0 else 0.0  # this produces a value between 0 and 1. 1 being standing height and 0 being on the floor
    survival = completed_vectors / len(individual)                  # measures how many poses out of the full 300 was completed
    forward = end[0] - start[0]                                     # measures the x distance travelling
    sideways = abs(end[1] - start[1])                                  # measures the y movement
    gate = max(0.0, (height - GA_settings["height_gate"]) / (1.0 - GA_settings["height_gate"]))
    return (GA_settings["f_height"] * height 
            + GA_settings["f_survival"] * survival
            + GA_settings["f_forward"] * forward * gate 
            - GA_settings["f_sideways"] * sideways)
    
# ========================= GENETIC OPERATORS =========================
def tournament_select(pop, fits):
    contestants = random.sample(range(len(pop)), GA_settings["tournament_size"])
    best = contestants[0]
    for i in contestants[1:]:
        if fits[i] > fits[best]:
            best = i
    return pop[best]

def leg_crossover(parent1, parent2):
    child1 = [row[:] for row in parent1]        # this copies parent1's vectors straight onto child1 creating a new list in the process
    child2 = [row[:] for row in parent2]        # this copies parent2's vectors straight onto child2 creating a new list in the process
    for vector_idx in range(len(parent1)):      # goes through the individual's length
        for leg in range(len(leg_order)):       # goes through each leg one by one
            if random.random() < GA_settings["crossover_rate"]:     # this decides the probability of a crossover
                start = leg * len(joints)       # finds where the legs starts (L1 = 0, L2 = 3 etc) (L1 = (hip = 0, thigh = 1, knee = 2))
                for joint in range(len(joints)):    # loops through the joints on each leg
                    child1[vector_idx][start + joint] = parent2[vector_idx][start + joint]
                    child2[vector_idx][start + joint] = parent1[vector_idx][start + joint]
    return child1, child2    

def mutate(individual, sigma_frac):
    for vector in range(GA_settings["individual_length"]):              # loops through the 300 vectors
        for joint in range(24):                                         # loops through all the joints
            if random.random() < GA_settings["mutation_rate"]:          
                joint_name = joints[joint % 3]                     # finds where the joints starts (L1 = 0, L2 = 3 etc) (L1 = (hip = 0, thigh = 1, knee = 2))    
                low = GA_settings["joint_limits"][joint_name][0] / 100  # gets the joints lower limit
                high = GA_settings["joint_limits"][joint_name][1] / 100 # gets the joints upper limit
                sigma = sigma_frac * (high - low)
                new_angle = individual[vector][joint] + random.gauss(0, sigma)
                individual[vector][joint] = min(max(new_angle, low), high)
    return individual

# ========================= EVOLUTION LOOP =========================

# Create a timestamped filename for this run and store generation logs
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
pop_log_filename = f"ga_populations_{run_timestamp}.txt"
best_pop_log_filename = f"best_ga_populations_{run_timestamp}.txt"
avg_pop_log_filename = f"avg_ga_populations_{run_timestamp}.txt"
gen_logs = []

# Create and score the first batch of random candidates.
print("Evaluating generation 0...")
population = pop_gen()                # generates the initial population
fitnesses = []                                  # creates the list of fitnesses
for individual in population:                   
    fitnesses.append(evaluate(individual))      # adds the fitness of the individual to the list

# Keep track of the strongest candidate so far and prepare the progress history.
best_idx = 0                                    
for i in range(1, GA_settings["pop_size"]):     # loops through the individuals in the population
    if fitnesses[i] > fitnesses[best_idx]:      # checks if current individuals fitness is better than the best individual
        best_idx = i                            # updates the best individual
best_individual = population[best_idx]          # records the best individual
best_fitness = fitnesses[best_idx]              # records the best fitness score
history = []
stale = 0                                       # starts no improvement counter

# Record generation 0 data for the run text file
gen0_avg = sum(fitnesses) / GA_settings["pop_size"]
gen_logs.append({
    "gen": 0,
    "best_fit": best_fitness,
    "best_ind": list(best_individual),
    "avg_fit": gen0_avg,
    "individuals": [(fitnesses[i], list(population[i])) for i in range(GA_settings["pop_size"])]
})

for generation in range(1, GA_settings["generations"] + 1):
    # Gradually reduce mutation size so later generations make smaller changes.
    #sigma = GA_settings["sigma_start"] + (GA_settings["sigma_end"] - GA_settings["sigma_start"]) * generation / GA_settings["generations"]
    sigma = GA_settings["sigma_start"]
    order = []
    
    for i in range(GA_settings["pop_size"]):
        order.append(i)
        
    for a in range(1, GA_settings["pop_size"]):
        current = order[a]
        b = a - 1
        
        while b >= 0 and fitnesses[order[b]] < fitnesses[current]:
            order[b + 1] = order[b]
            b -= 1
        order[b + 1] = current

    # Copy the top candidates unchanged into the next generation.
    new_population = []
    new_fitness = []

    # Carry over the elites unchanged into the next generation.
    for k in range(GA_settings["elites"]):
        new_population.append(population[order[k]])
        new_fitness.append(fitnesses[order[k]])

    # Fill the remaining tournament slots with selected, crossed-over, and mutated offspring.
    while len(new_population) < GA_settings["pop_size"]:
        parent1 = tournament_select(population, fitnesses)
        parent2 = tournament_select(population, fitnesses)
        
        if random.random() < GA_settings["crossover_rate"]:
            child1, child2 = leg_crossover(parent1, parent2)
        else:
            child1, child2 = list(parent1), list(parent2)
        mutated1 = mutate(child1, sigma)
        mutated2 = mutate(child2, sigma)
        
        if len(new_population) < GA_settings["pop_size"]:
            new_population.append(mutated1)
            new_fitness.append(evaluate(mutated1))
            
        if len(new_population) < GA_settings["pop_size"]:
            new_population.append(mutated2)
            new_fitness.append(evaluate(mutated2))

    # Replace the old population and measure how this generation performed.
    population = new_population
    fitnesses = new_fitness
    gen_best = fitnesses[0]
    gen_best_idx = 0
    worst = fitnesses[0]
    total = 0

    # Record the best, average, and worst fitness for this generation.
    for i in range(GA_settings["pop_size"]):
        score = fitnesses[i]
        total = total + score
        if score > gen_best:
            gen_best = score
            gen_best_idx = i
        if score < worst:
            worst = score
    avg = total / GA_settings["pop_size"]
    history.append((generation, gen_best, avg, worst))

    # Record this generation's best, average, and all individuals for the run text file
    gen_logs.append({
        "gen": generation,
        "best_fit": gen_best,
        "best_ind": list(population[gen_best_idx]),
        "avg_fit": avg,
        "individuals": [(fitnesses[i], list(population[i])) for i in range(GA_settings["pop_size"])]
    })

    # Save any new overall best and track how long progress has stalled.
    if gen_best > best_fitness:
        best_fitness = gen_best
        best_individual = population[gen_best_idx]
        stale = 0
    else:
        stale += 1

    # Show the generation's results and stop if either stopping condition of fitness or non-improvements over time is met.
    print(f"Gen {generation:3d}: best={gen_best:.3f} avg={avg:.3f} "
          f"worst={worst:.3f} overall={best_fitness:.3f}")

    if stale >= GA_settings["patience"]:
        print("Early stop: no improvement.")
        break
    if GA_settings["target_fitness"] is not None and best_fitness >= GA_settings["target_fitness"]:
        print("Target fitness reached.")
        break

print(f"Evolution finished. Best fitness = {best_fitness:.4f}")


# Write best of each population at the top, averages below all bests, and all individuals below them
os.makedirs("outputs", exist_ok=True)

# Write best of each population to a file
best_pop_log_path = os.path.join("outputs", best_pop_log_filename)
with open(best_pop_log_path, "w") as f:
    f.write("========================================\n")
    f.write("BEST OF EACH POPULATION\n")
    f.write("========================================\n")
    for entry in gen_logs:
        f.write(f"Gen {entry['gen']}: best_fitness={entry['best_fit']:.6f}\n")
print(f"Saved best population log to {best_pop_log_path}")

# Write average of each population to a file
avg_pop_log_path = os.path.join("outputs", avg_pop_log_filename)
with open(avg_pop_log_path, "w") as f:
    f.write("\n========================================\n")
    f.write("AVERAGE OF EACH POPULATION\n")
    f.write("========================================\n")
    for entry in gen_logs:
        f.write(f"Gen {entry['gen']}: avg_fitness={entry['avg_fit']:.6f}\n")
print(f"Saved average population log to {avg_pop_log_path}")

# Write all individuals to a file, 

pop_log_path = os.path.join("outputs", pop_log_filename)
with open(pop_log_path, "w") as f:
    f.write("\n========================================\n")
    f.write("ALL INDIVIDUALS OF EACH POPULATION\n")
    f.write("========================================\n")
    for entry in gen_logs:
        f.write(f"\n--- Generation {entry['gen']} ---\n")
        for idx, (ind_fit, ind_genes) in enumerate(entry["individuals"]):
            f.write(f"Individual {idx}: fitness={ind_fit:.6f} | genes={ind_genes}\n")
print(f"Saved population log to {pop_log_path}")


# ========================= OUTPUTS =========================
best_gait = decode(best_individual)
with open("best_gait.csv", "w", newline="") as f:
    writer = csv.writer(f)
    for row in best_gait:
        writer.writerow(row)
with open("best_chromosome.json", "w") as f:
    data = {"genes": best_individual, "fitness": best_fitness, "order": leg_order}
    json.dump(data, f)
with open("fitness_history.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["gen", "best", "avg", "worst"])
    for row in history:
        writer.writerow(row)

# redo
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    generations_list = []
    best_fit = []
    average_fit = []
    worst_fit = []
    for row in history:
        generations_list.append(row[0])
        best_fit.append(row[1])
        average_fit.append(row[2])
        worst_fit.append(row[3])

    plt.plot(generations_list, best_fit, label="best")
    plt.plot(generations_list, average_fit, label="average")
    plt.plot(generations_list, worst_fit, label="worst")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True)
    plt.title("GA fitness progression")
    plt.savefig("fitness_plot.png", dpi=150)
    print("Saved fitness_plot.png")
except ImportError:
    print("matplotlib not available in Webots Python - plot fitness_history.csv separately")






