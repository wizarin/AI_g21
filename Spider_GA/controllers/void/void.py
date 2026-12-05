import math
import json
import csv
import random
import time
import numpy as np
from controller import Supervisor

# ========================= GA SETTINGS (all tunable) =========================
state = random.randint(1,1000) # creates a random number for the simulation seed
pop_size = 30 # population size
generations = 10 # number of generations
tournament_size = 3 # number of participants in a tournament
crossover_rate = 0.9 # the rate at which a gene is crossed over during breeding
mutation_rate = 0.08 # the probability a gene is mutated
sigma_start = 0.15 # the percentage it's mutated by the start
sigma_end = 0.03 # the percentage it's mutated by the end
elites = 2 # the number of elite individual carried over to the next generation
patience = 30 # the number of generation without improvement
target_fitness = None # the target fitness value
n_vectors = 300 # length of the individual
evaluation_vectors = 300 # the number of vectors used when evaluating an individual's fitness
vector_steps = 5 # the interval between vectors

# fitness weights
f_height = 10 # the multiplier attached to the height according to the fitness function
f_survival = 5 # the multiplier attached to the survival according to the fitness function (the survival is how long the individual stays within the parameters)
f_forward = 1 # the multiplier attached to the forward movement according to the fitness function
f_drift = 0.5 # the multiplier attached to the sideway movement according to the fitness function, this is negatively applied
z_drop = 0.15 # the multiplier attached to the height decrease according to the fitness function, this is negatively applied
height_gate = 0.7 # the percentage below ideal height which is acceptable

random.seed(state) # the random seed the GA simuulation is run at

# ========================= ROBOT / LEGS =========================
# This section defines the legs and joints of the spider, and sets up a Webots python controller, which enables it to be control the spider's movement and read values such as height and joint limits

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

# Real joint limits come from the Webots motors, so the GA never requests an angle the motor would reject ("too big requested position" warnings).

# Finds the min and max limits for each Webots motor and reduces it by 0.02 to avoid going out of range before adding it to limits
limit_margin = 0.02
limits = {}
for name, motor in motors.items():
    min_pos = motor.getMinPosition()
    max_pos = motor.getMaxPosition()
    # If no limits can be found it is set to -1.57 and 1.57
    if min_pos == 0 and max_pos == 0:
        min_pos = -1.57
        max_pos = 1.57
    limits[name] = (min_pos + limit_margin, max_pos - limit_margin)

# Advances the simulation by n timesteps and exits if it equals -1
def step(n=1):
    for _ in range(n):
        if robot.step(timestep) == -1:
            raise SystemExit

# Takes the list of vectors from the GA and applies each value to a leg in the corresponding order
def apply_vector(vec):
    i = 0
    for motor in motors.values():
        motor.setPosition(vec[i])
        i += 1

# Sets the motors to their standing position values
def set_standing():
    i = 0
    for motor in motors.values():
        motor.setPosition(standing_pos[i])
        i += 1

set_standing() # Sets to standing position
step(int(3000 / timestep)) # steps for 3 seconds so robot can settle
standing_height = gps.getValues()[2] # Fetches z coordinate and prints below
print(f"Standing height Z = {standing_height:.4f} m")

# Retrieves the top level node of the spider robot and assigns its translation and rotation to start_t and start_r
body = robot.getSelf()
trans_f = body.getField("translation")
rot_f = body.getField("rotation")
start_t = list(trans_f.getSFVec3f())
start_r = list(rot_f.getSFRotation())

# This resets the spider to a standing position. The spider is spawned at its original translation with its original rotation but 5cm higher so that it doesn't fall through the floor. 
def reset_to_standing():
    body.resetPhysics() # removes any forces or momentum from the spider so that it does not interfere with the spiders movement.   
    new_position = [start_t[0], start_t[1], start_t[2] + 0.05]
    trans_f.setSFVec3f(new_position)
    rot_f.setSFRotation(start_r)
    body.resetPhysics()
    set_standing()
    step(int(1500 / timestep)) 

# ========================= ENCODING =========================
# This section defines how the genetic algorithm represents each gait, generates candidate chromosomes within joint limits, and converts them into poses for the robot.

# Each joint has a center angle, a swing size, and a timing in the cycle. The final gene says how many times the gait repeats.
n_genes = 8 * 3 * 3 + 1
cycle_idx = n_genes - 1
amp_max = 0.8

# Keep the joint limits in one place so they're used consistently.
def joint_bounds(leg_i, joint_i):
    return limits[(leg_i, joint_i)]

# Return the allowed range for a gene based on what it represents.
def gene_bounds(i):
    if i == cycle_idx:
        return 1.0, 8.0
    leg_i = i // 9
    joint_i = (i // 3) % 3
    p = i % 3
    if p == 0:
        bounds = joint_bounds(leg_i, joint_i)
        return bounds
    elif p == 1:
        minimum_value = 0.0
        maximum_value = amp_max
        return minimum_value, maximum_value
    else:
        minimum_value = 0.0
        maximum_value = 2 * math.pi
        return minimum_value, maximum_value

# Start near the standing pose, with a little randomness so candidates differ.
# Keep each angle within its limits, and vary the swing, timing, and cycle count.
def random_individual():
    genes = []
    for leg_index in range(len(leg_order)):
        leg_name = leg_order[leg_index]
        for joint_index in range(3):
            lower_limit, upper_limit = joint_bounds(leg_index, joint_index)
            standing_angle = standing_pos[leg_name[0]][joint_index]
            random_offset = random.gauss(0, 0.15)
            starting_position = standing_angle + random_offset
            if starting_position < lower_limit:
                starting_position = lower_limit
            elif starting_position > upper_limit:
                starting_position = upper_limit
            amplitude = random.uniform(0.0, 0.5)
            phase = random.uniform(0.0, 2 * math.pi)
            genes.append(starting_position)
            genes.append(amplitude)
            genes.append(phase)
    cycle_length = random.randint(2, 6)
    genes.append(float(cycle_length))
    return genes

# Convert the chromosome into n poses, keeping joint angles within their limits.
def decode(g, n=n_vectors):
    """Chromosome -> n x 24 gait (radians, brief order)."""
    cycles = round(g[cycle_idx])
    gait = []
    for k in range(n):
        current_vector = []
        for leg_index in range(8):
            for joint_index in range(3):
                base_index = (leg_index * 3 + joint_index) * 3
                offset = g[base_index]
                amplitude = g[base_index + 1]
                phase = g[base_index + 2]
                angle = offset + (amplitude * math.sin((2 * math.pi * cycles * k / n_vectors) + phase))
                lower_limit, upper_limit = joint_bounds(leg_index, joint_index)
                if angle < lower_limit:
                    angle = lower_limit
                elif angle > upper_limit:
                    angle = upper_limit
                current_vector.append(angle)
        gait.append(current_vector)
    return gait

# ========================= FITNESS ========================= # 
# the fitness function evaluates how effective an individual is. individuals are rewards for staying stable, surviving longer, moving forwards and minimising sideways drift            #

# this function decodes a chromosome into a sequence and passes it to the fitness evaluation, the score is returned to the GA for selection and breeding                        #
def evaluate(g):
    gait = decode(g, evaluation_vectors)
    fitness = evaluate_gait(gait)
    return fitness

# this function simulates the individual and record's the performance. the parameters encourage efficient and balanced walking behaviour
def evaluate_gait(gait):
    reset_to_standing()
    start = gps.getValues()
    z_values = []
    completed_vectors = 0
    for vector in gait:
        apply_vector(vector)
        for _ in range(vector_steps):
            step()
            z_values.append(gps.getValues()[2])
        completed_vectors = completed_vectors + 1
        if z_values[-1] < z_drop:
            break
    end = gps.getValues()

    total_steps = len(gait) * vector_steps
    while len(z_values) < total_steps:
        z_values.append(z_values[-1])
    height_total = 0
    for z in z_values:
        height_total += min(max(z, 0.0), standing_height)
    height = height_total / total_steps / standing_height
    survival = completed_vectors / len(gait)
    forward = end[0] - start[0]
    drift = abs(end[1] - start[1])
    gate = max(0.0, (height - height_gate) / (1.0 - height_gate))
    return (f_height * height + f_survival * survival
            + f_forward * forward * gate - f_drift * drift)
    
# ========================= GENETIC OPERATORS =========================
# the genetic operators are in charge of creating the next generation
# tournament selection chooses the fittest parents, crossover combines traits. mutations make sure the generation keeps improving

# this function selects a parent by randomly selecting a small group of individuals, it return the individual with the highest fitness
# this maintain diversity in the generation whilst making sure the strongest individual's genes proceed
def tournament_select(pop, fits):
    contestants = random.sample(range(len(pop)), tournament_size)
    best = contestants[0]
    for i in contestants[1:]:
        if fits[i] > fits[best]:
            best = i
    return pop[best]

# this function swaps the leg movements between parents creating 2 new offsprings
# this preserves strong movements and combines them with other strong movements, creating 2 new offsprings
def leg_uniform_crossover(p1, p2):
    c1, c2 = list(p1), list(p2)
    for leg in range(8):
        if random.random() < 0.5:
            start = leg * 9
            for j in range(start, start + 9):
                c1[j] = p2[j]
                c2[j] = p1[j]
    if random.random() < 0.5:
        c1[cycle_idx] = p2[cycle_idx]
        c2[cycle_idx] = p1[cycle_idx]
    return c1, c2

# this function applies mutations to random genes to introduce variation
# the mutation strength is contrlled by sigma_frac and all values are restricted to remain within valid joint limits
def mutate(g, sigma_frac):
    g = list(g)
    for i in range(n_genes):
        if random.random() < mutation_rate:
            low, high = gene_bounds(i)
            sigma = sigma_frac * (high - low)
            g[i] = g[i] + random.gauss(0, sigma)
            if i % 3 == 2 and i != cycle_idx:
                g[i] = g[i] % (2 * math.pi)
            else:
                if g[i] < low:
                    g[i] = low
                elif g[i] > high:
                    g[i] = high
    return g

# ========================= EVOLUTION LOOP =========================
# This section evaluates each population, carries the strongest individuals forward, and creates new generations through selection, crossover, and mutation until a stopping condition is met.

# Create and score the first batch of random candidates.
print("Evaluating generation 0...")
population = []
for _ in range(pop_size):
    population.append(random_individual())
fitnesses = []
for ind in population:
    fitnesses.append(evaluate(ind))

# Keep track of the strongest candidate so far and prepare the progress history.
best_idx = 0
for i in range(1, pop_size):
    if fitnesses[i] > fitnesses[best_idx]:
        best_idx = i
best_g = population[best_idx]
best_f = fitnesses[best_idx]
history = []
stale = 0

for gen in range(1, generations + 1):
    # Gradually reduce mutation size so later generations make smaller changes.
    sigma = sigma_start + (sigma_end - sigma_start) * gen / generations

    # Rank candidates from best to worst so the 2 elites can be carried forward.
    order = []
    
    for i in range(pop_size):
        order.append(i)
        
    for a in range(1, pop_size):
        cur = order[a]
        b = a - 1
        
        while b >= 0 and fitnesses[order[b]] < fitnesses[cur]:
            order[b + 1] = order[b]
            b -= 1
        order[b + 1] = cur

    # Copy the top candidates unchanged into the next generation.
    new_pop = []
    new_fit = []

    # Carry over the elites unchanged into the next generation.
    for k in range(elites):
        new_pop.append(population[order[k]])
        new_fit.append(fitnesses[order[k]])

    # Fill the remaining tournament slots with selected, crossed-over, and mutated offspring.
    while len(new_pop) < pop_size:
        p1 = tournament_select(population, fitnesses)
        p2 = tournament_select(population, fitnesses)
        
        if random.random() < crossover_rate:
            c1, c2 = leg_uniform_crossover(p1, p2)
        else:
            c1, c2 = list(p1), list(p2)
        m1 = mutate(c1, sigma)
        m2 = mutate(c2, sigma)
        
        if len(new_pop) < pop_size:
            new_pop.append(m1)
            new_fit.append(evaluate(m1))
            
        if len(new_pop) < pop_size:
            new_pop.append(m2)
            new_fit.append(evaluate(m2))

    # Replace the old population and measure how this generation performed.
    population = new_pop
    fitnesses = new_fit
    gb = fitnesses[0]
    gb_idx = 0
    worst = fitnesses[0]
    total = 0

    # Record the best, average, and worst fitness for this generation.
    for i in range(pop_size):
        f = fitnesses[i]
        total = total + f
        if f > gb:
            gb = f
            gb_idx = i
        if f < worst:
            worst = f
    avg = total / pop_size
    history.append((gen, gb, avg, worst))

    # Save any new overall best and track how long progress has stalled.
    if gb > best_f:
        best_f = gb
        best_g = population[gb_idx]
        stale = 0
    else:
        stale += 1

    # Show the generation's results and stop if either stopping condition of fitness or non-improvements over time is met.
    print(f"Gen {gen:3d}: best={gb:.3f} avg={avg:.3f} "
          f"worst={worst:.3f} overall={best_f:.3f}")

    if stale >= patience:
        print("Early stop: no improvement.")
        break
    if target_fitness is not None and best_f >= target_fitness:
        print("Target fitness reached.")
        break

print(f"Evolution finished. Best fitness = {best_f:.4f}")

# ========================= OUTPUTS =========================
best_gait = decode(best_g, n_vectors)
with open("best_gait.csv", "w", newline="") as f:
    writer = csv.writer(f)
    for row in best_gait:
        writer.writerow(row)
with open("best_chromosome.json", "w") as f:
    data = {"genes": best_g, "fitness": best_f, "order": leg_order}
    json.dump(data, f)
with open("fitness_history.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["gen", "best", "avg", "worst"])
    for row in history:
        writer.writerow(row)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    generations_list = []
    best_fitness = []
    average_fitness = []
    worst_fitness = []
    for row in history:
        generations_list.append(row[0])
        best_fitness.append(row[1])
        average_fitness.append(row[2])
        worst_fitness.append(row[3])

    plt.plot(generations_list, best_fitness, label="best")
    plt.plot(generations_list, average_fitness, label="average")
    plt.plot(generations_list, worst_fitness, label="worst")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True)
    plt.title("GA fitness progression")
    plt.savefig("fitness_plot.png", dpi=150)
    print("Saved fitness_plot.png")
except ImportError:
    print("matplotlib not available in Webots Python - plot fitness_history.csv separately")
