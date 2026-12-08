import math
import json
import csv
import random
import time
from datetime import datetime
import numpy as np
import os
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
np.random.seed(state) # the random seed the NN simulation is run at

# ========================= NN SETTINGS (Part 2, all tunable) =========================
# (LEARNING STYLE, ADAM + XAVIER ETC)
# (WHY THAT NUMBER OF HIDDEN LAYERS)
nn_hidden = [64, 64] # the hidden layer sizes
nn_learning = 0.005 # Adam optimised learning rate
nn_epochs = 1000 # the number of epochs
nn_batch = 32 # the number of sample per training batch
nn_samples = 240 # phases sampled over one stride
nn_top_k = 5 # number of top distinct GA individuals to train on
nn_valid_fraction = 0.2 # the percentage of data saved for validation
nn_gradient = True # a check of numerical gradient according to the backpropagation
nn_compare_pytorch = True # compare against PyTorch
nn_test = True # comapre GA and NN fitnesses in simulation

# ========================= ROBOT / LEGS =========================
# This section defines the legs and joints of the spider, and sets up a Webots python controller, which enables it to be control the spider's movement and read values such as height and joint limits


robot = Supervisor() # creates a controller which can control the physics 
timestep = int(robot.getBasicTimeStep()) # gets the simularion step duration
robot.simulationSetMode(Supervisor.SIMULATION_MODE_FAST)  # sets the simulation to a faster running speed

leg_order = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"] # defines the order of the legss
joints = ["hip_joint", "thigh_joint", "knee_joint"] # defines the joints which pair with each leg e.g. L1 hip, L2 thigh, L3 knee, L2 hip, etc 

standing_pos = {"R": [0.0, 1.0, -0.5], "L": [0.0, -1.0, 0.5]} # sets the default standing position (in radians) for all legs

# Retreives gps from robot to use in simulation and enables it with the timestep so that it updates with each step
gps = robot.getDevice("gps")  
gps.enable(timestep)


# Cycles through each leg and pairs it with a joint. It then gets stored in motors with a max velocity of 1.5.
# It raises an error if leg and joint pair cannot be found 
motors = {}
for leg in leg_order:
    for jt in joints:
        motor = robot.getDevice(f"{leg}_{jt}")
        if motor is None:
            print(f"WARNING: motor {leg}_{jt} not found")
            continue
        motor.setVelocity(1.5)
        motors[f"{leg}_{jt}"] = motor

# Real joint limits come from the Webots motors, so the GA never requests an angle the motor would reject ("too big requested position" warnings).

# Finds the min and max limits for each Webots motor and reduces it by 0.02 to avoid going out of range before adding it to limits
# If no limits can be found it is set to -1.57 and 1.57
limit_margin = 0.02
limits = {}
for leg_index in range(len(leg_order)):
    leg_name = leg_order[leg_index]
    
    for joint_index in range(len(joints)):
        joint_name = joints[joint_index]        
        motor_name = leg_name + "_" + joint_name
        motor = motors[motor_name]        
        min_pos = motor.getMinPosition()
        max_pos = motor.getMaxPosition()
        
        if min_pos == 0 and max_pos == 0:
            min_pos = -1.57
            max_pos = 1.57
            
        limits[(leg_index, joint_index)] = (min_pos + limit_margin, max_pos - limit_margin)

# Converts the limits into a human-readable format and outputs them. Values rounded to 2dp
output_limits = {}
for key, value in limits.items():
    leg_name = leg_order[key[0]]
    joint_name = joints[key[1]]    
    joint_label = leg_name + "_" + joint_name    
    rounded_values = (round(value[0], 2), round(value[1], 2))
    output_limits[joint_label] = rounded_values
print("Joint limits:", output_limits)


# Advances the simulation by n timesteps and exits if it equals -1
def step(n=1):
    for _ in range(n):
        if robot.step(timestep) == -1:
            raise SystemExit

# Takes the list of vectors from the GA and applies each value to a leg in the corresponding order
def apply_vector(vec):
    vector_index = 0

    for leg in leg_order:
        for joint in joints:
            motor_name = leg + "_" + joint
            motor = motors[motor_name]
            position = vec[vector_index]
            motor.setPosition(position)
            vector_index = vector_index + 1

# Cycles through the legs and assigns them values for the standing position
def set_standing():
    for leg in leg_order:
        leg_positions = standing_pos[leg[0]]
        for index in range(len(joints)):
            joint_name = joints[index]
            angle = leg_positions[index]
            motor_name = leg + "_" + joint_name
            motor = motors[motor_name]
            motor.setPosition(angle)

set_standing() # Sets to standing position
step(int(3000 / timestep)) # steps for 3 seconds so robot can settle
standing_height = gps.getValues()[2] # Fetches z coordinate and prints below
print(f"Standing height Z = {standing_height:.4f} m")

# Retrieves the top level node of the spider robot and assigns its translation and rotation to start_t and start_r
body = robot.getSelf() #FromDef("SPIDER_ROOT")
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

# Create a timestamped filename for this run and store generation logs
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
pop_log_filename = f"ga_populations_{run_timestamp}.txt"
gen_logs = []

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

# Record generation 0 data for the run text file
gen0_avg = sum(fitnesses) / pop_size
gen_logs.append({
    "gen": 0,
    "best_fit": best_f,
    "best_ind": list(best_g),
    "avg_fit": gen0_avg,
    "individuals": [(fitnesses[i], list(population[i])) for i in range(pop_size)]
})

# Archive of top-K distinct (fitness, chromosome) pairs across evolution
top_archive = []

def update_archive(archive, pop, fits, k):
    for g, f in zip(pop, fits):
        # Avoid near-duplicate chromosomes in the archive
        is_dup = any(np.max(np.abs(np.array(g) - np.array(existing_g))) < 1e-3
                     for _, existing_g in archive)
        if not is_dup:
            archive.append((f, list(g)))
    archive.sort(key=lambda item: item[0], reverse=True)
    del archive[k:]

update_archive(top_archive, population, fitnesses, nn_top_k)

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

    # Record this generation's best, average, and all individuals for the run text file
    gen_logs.append({
        "gen": gen,
        "best_fit": gb,
        "best_ind": list(population[gb_idx]),
        "avg_fit": avg,
        "individuals": [(fitnesses[i], list(population[i])) for i in range(pop_size)]
    })

    # Save any new overall best and track how long progress has stalled.
    if gb > best_f:
        best_f = gb
        best_g = population[gb_idx]
        update_archive(top_archive, population, fitnesses, nn_top_k)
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

# Write best of each population at the top, averages below all bests, and all individuals below them
os.makedirs("outputs", exist_ok=True)
pop_log_path = os.path.join("outputs", pop_log_filename)
with open(pop_log_path, "w") as f:
    f.write("========================================\n")
    f.write("BEST OF EACH POPULATION\n")
    f.write("========================================\n")
    for entry in gen_logs:
        f.write(f"Gen {entry['gen']}: best_fitness={entry['best_fit']:.6f}\n")

    f.write("\n========================================\n")
    f.write("AVERAGE OF EACH POPULATION\n")
    f.write("========================================\n")
    for entry in gen_logs:
        f.write(f"Gen {entry['gen']}: avg_fitness={entry['avg_fit']:.6f}\n")

    f.write("\n========================================\n")
    f.write("ALL INDIVIDUALS OF EACH POPULATION\n")
    f.write("========================================\n")
    for entry in gen_logs:
        f.write(f"\n--- Generation {entry['gen']} ---\n")
        for idx, (ind_fit, ind_genes) in enumerate(entry["individuals"]):
            f.write(f"Individual {idx}: fitness={ind_fit:.6f} | genes={ind_genes}\n")
print(f"Saved population log to {pop_log_path}")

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

# ========================= PART 2: NEURAL NETWORK =========================
print("\n===== PART 2: Neural Network =====")

# ---- Data (Multi-Gait Fitness-Conditioned) ---------------------------------
def gait_at_phase(g, phi):
    vector = []
    for leg_i in range(8):
        for joint_i in range(3):
            gene_base = (leg_i * 3 + joint_i) * 3
            angle = g[gene_base] + g[gene_base + 1] * math.sin(2 * math.pi * phi + g[gene_base + 2])
            low, high = joint_bounds(leg_i, joint_i)
            angle = min(max(angle, low), high)
            vector.append(angle)
    return vector

def phase_features(phi, target_cond):
    phi = np.asarray(phi, dtype=float).flatten()
    cond = np.full_like(phi, float(target_cond)) if np.ndim(target_cond) == 0 else np.asarray(target_cond, dtype=float).flatten()
    n = len(phi)
    out = np.zeros((n, 5))
    for i in range(n):
        p = phi[i] * 2 * np.pi
        out[i, 0] = np.sin(p)
        out[i, 1] = np.cos(p)
        out[i, 2] = np.sin(2 * p)
        out[i, 3] = np.cos(2 * p)
        out[i, 4] = cond[i]  # Normalized target fitness in [0, 1]
    return out

n_in = 5
n_out = 24

# Normalize archive fitness scores to [0, 1]
f_scores = [item[0] for item in top_archive]
f_min, f_max = min(f_scores), max(f_scores)
f_span = (f_max - f_min) if (f_max - f_min) > 1e-8 else 1.0

x_list, y_list, phi_list = [], [], []
for f_val, g_cand in top_archive:
    cond_val = (f_val - f_min) / f_span
    g_phis = np.linspace(0, 1, nn_samples, endpoint=False)
    x_list.append(phase_features(g_phis, cond_val))
    for p in g_phis:
        y_list.append(gait_at_phase(g_cand, p))
        phi_list.append(p)

x_all = np.vstack(x_list)
y_all = np.array(y_list)
phis = np.array(phi_list)

# Shuffle all (gait, phase) pairs before splitting into train / validation
perm = np.random.permutation(len(x_all))
x_all = x_all[perm]
y_all = y_all[perm]
phis = phis[perm]

n_val = int(nn_valid_fraction * len(x_all))
x_val, y_val = x_all[:n_val], y_all[:n_val]
x_tr, y_tr = x_all[n_val:], y_all[n_val:]

y_mean = y_tr.mean(axis=0)
y_std = np.maximum(y_tr.std(axis=0), 0.05)
yn_tr = (y_tr - y_mean) / y_std
yn_val = (y_val - y_mean) / y_std

print(f"Data: {len(x_tr)} train / {len(x_val)} val samples across {len(top_archive)} top GA gaits")

# ---- Network  -------------------------------------------------
class MLP:
    def __init__(self, sizes, state=0):
        rng = np.random.RandomState(state)

        self.W = []
        self.b = []
        for k in range(len(sizes) - 1):
            i = sizes[k]
            o = sizes[k + 1]
            self.W.append(rng.randn(i, o) * np.sqrt(1.0 / i))
        for k in range(1, len(sizes)):
            self.b.append(np.zeros((1, sizes[k])))

        self.m = []
        self.v = []
        for p in self.W + self.b:
            self.m.append(np.zeros_like(p))
            self.v.append(np.zeros_like(p))
        self.t = 0

    def forward(self, X):
        acts = [X]
        for i in range(len(self.W)):
            z = acts[-1] @ self.W[i] + self.b[i]
            if i == len(self.W) - 1:
                acts.append(z)
            else:
                acts.append(np.tanh(z))
        return acts

    def predict(self, X):
        return self.forward(X)[-1]

    def loss(self, X, Y):
        return float(np.mean((self.predict(X) - Y) ** 2))

    def backward(self, acts, Y):
        n, k = Y.shape
        delta = 2.0 * (acts[-1] - Y) / (n * k)
        gW = [None] * len(self.W)
        gb = [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1.0 - acts[i] ** 2)
        return gW + gb

    def adam_step(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for k in range(len(params)):
            p = params[k]
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)

def gradient_check(net, X, Y, n_checks=8, h=1e-5):
    acts = net.forward(X)
    grads = net.backward(acts, Y)
    params = net.W + net.b
    worst = 0.0
    rng = np.random.RandomState(1)

    for _ in range(n_checks):
        k = rng.randint(len(params))
        idx_list = []
        for s in params[k].shape:
            idx_list.append(rng.randint(s))
        idx = tuple(idx_list)
        old = params[k][idx]
        params[k][idx] = old + h
        lp = net.loss(X, Y)
        params[k][idx] = old - h
        lm = net.loss(X, Y)
        params[k][idx] = old
        num = (lp - lm) / (2 * h)
        ana = grads[k][idx]
        bottom = abs(num) + abs(ana)
        if bottom < 1e-8:
            bottom = 1e-8
        err = abs(num - ana) / bottom
        if err > worst:
            worst = err

    return worst

net = MLP([n_in] + nn_hidden + [n_out], state=state)

if nn_gradient:
    err = gradient_check(net, x_tr[:16], yn_tr[:16])
    if err < 1e-4:
        label = "OK"
    else:
        label = "CHECK BACKPROP"
    print(f"Gradient check: max relative error = {err:.2e} "
          f"({label})")

# ---- Training ---------------------------------------------------------------
train_hist = []
val_hist = []
t0 = time.time()

for epoch in range(1, nn_epochs + 1):
    order = np.random.permutation(len(x_tr))
    for s in range(0, len(order), nn_batch):
        bi = order[s:s + nn_batch]
        acts = net.forward(x_tr[bi])
        grads = net.backward(acts, yn_tr[bi])
        net.adam_step(grads, nn_learning)
    train_hist.append(net.loss(x_tr, yn_tr))
    val_hist.append(net.loss(x_val, yn_val))
    print_every = max(1, nn_epochs // 10)
    if epoch % print_every == 0 or epoch == 1:
        print(
            f"Epoch {epoch:4d}: "
            f"train MSE={train_hist[-1]:.5f}  "
            f"val MSE={val_hist[-1]:.5f}"
            )
scratch_time = time.time() - t0

def denorm(yn):
    return yn * y_std + y_mean

pred_norm = net.predict(x_val)
pred = denorm(pred_norm)
total_err = 0.0
count = 0
for i in range(len(y_val)):
    for j in range(n_out):
        total_err = total_err + abs(pred[i, j] - y_val[i, j])
        count = count + 1
mean_abs_error = total_err / count
print(f"From-scratch NN: val MAE = {mean_abs_error:.4f} rad ({math.degrees(mean_abs_error):.2f} deg), "
      f"train time {scratch_time:.1f}s")

# ---- Save model + generate NN gait -----------------------------------------
save_dict = {}
count = 0
for w in net.W:
    save_dict["arr_" + str(count)] = w
    count = count + 1
for b in net.b:
    save_dict["arr_" + str(count)] = b
    count = count + 1
save_dict["y_mean"] = y_mean
save_dict["y_std"] = y_std
save_dict["hidden"] = np.array(nn_hidden)
save_dict["n_layers"] = len(net.W)
np.savez("spider_nn_model.npz", **save_dict)
cycles_best = round(best_g[cycle_idx])
gait_phi = np.array([(cycles_best * k / n_vectors) % 1.0 for k in range(n_vectors)])
# Query the NN at maximum target fitness (target_cond = 1.0)
pred_norm = net.predict(phase_features(gait_phi, target_cond=1.0))
nn_gait = denorm(pred_norm)

for k in range(n_vectors):
    for j in range(24):
        lo, hi = joint_bounds(j // 3, j % 3)
        nn_gait[k, j] = min(max(nn_gait[k, j], lo), hi)
with open("nn_gait.csv", "w", newline="") as f:
    writer = csv.writer(f)
    for row in nn_gait.tolist():
        writer.writerow(row)
total_err = 0.0
count = 0
for k in range(n_vectors):
    for j in range(24):
        total_err = total_err + abs(nn_gait[k, j] - best_gait[k][j])
        count = count + 1
gait_mae = total_err / count
print(f"NN gait vs GA gait over {n_vectors} vectors: MAE = {gait_mae:.4f} rad. Saved nn_gait.csv")

# ---- Comparison with PyTorch -------------------------------------------------
torch_val_mae = None
torch_hist = None

if nn_compare_pytorch:
    try:
        import torch
        torch.manual_seed(state)
        layers = []
        prev = n_in
        for h in nn_hidden:
            layers.append(torch.nn.Linear(prev, h))
            layers.append(torch.nn.Tanh())
            prev = h
        layers.append(torch.nn.Linear(prev, n_out))
        tnet = torch.nn.Sequential(*layers)
        opt = torch.optim.Adam(tnet.parameters(), lr=nn_learning)
        xt = torch.tensor(x_tr, dtype=torch.float32)
        yt = torch.tensor(yn_tr, dtype=torch.float32)
        xv = torch.tensor(x_val, dtype=torch.float32)
        yv = torch.tensor(yn_val, dtype=torch.float32)
        torch_hist = []
        t0 = time.time()
        for epoch in range(nn_epochs):
            perm = torch.randperm(len(xt))
            for s in range(0, len(perm), nn_batch):
                bi = perm[s:s + nn_batch]
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(tnet(xt[bi]), yt[bi])
                loss.backward()
                opt.step()
            with torch.no_grad():
                val_loss = torch.nn.functional.mse_loss(tnet(xv), yv)
                torch_hist.append(float(val_loss))
        torch_time = time.time() - t0
        with torch.no_grad():
            torch_pred = denorm(tnet(xv).numpy())
        torch_val_mae = float(np.mean(np.abs(torch_pred - y_val)))
    except ImportError:
        print("PyTorch not installed in Webots' Python - skipping library comparison")

# ---- Plots ---------------------------------------------------------------------
# ---- Plots ---------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("Generating NN plots...")

    plt.figure()
    plt.semilogy(train_hist, label="train (scratch)")
    plt.semilogy(val_hist, label="validation (scratch)")
    if torch_hist:
        plt.semilogy(torch_hist, "--", label="validation (PyTorch)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (standardised)")
    plt.grid(True, which="both")
    plt.legend()
    plt.title("NN training progress")
    plt.savefig("nn_loss.png", dpi=150)
    plt.close()

    max_cond = x_val[:, 4].max()
    top_mask = np.isclose(x_val[:, 4], max_cond, atol=1e-6)
    val_phis_sub = phis[:n_val][top_mask]
    y_val_sub = y_val[top_mask]
    pred_val_sub = denorm(net.predict(x_val[top_mask]))

    sort_idx = np.argsort(val_phis_sub)
    val_phis_sorted = val_phis_sub[sort_idx]

    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    axes = axs.flatten()
    joints_to_plot = [1, 7, 13, 22]

    for k in range(4):
        ax = axes[k]
        j = joints_to_plot[k]
        ax.plot(val_phis_sorted, y_val_sub[sort_idx, j], "o", ms=3, label="target (top GA)")
        ax.plot(val_phis_sorted, pred_val_sub[sort_idx, j], "-", label=f"NN (cond={max_cond:.2f})")
        ax.set_title(f"{leg_order[j // 3]} {joints[j % 3]}")
        ax.set_xlabel("stride phase")
        ax.set_ylabel("angle (rad)")

    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig("nn_predictions.png", dpi=150)
    plt.close(fig)
    print("Saved nn_loss.png and nn_predictions.png")
except ImportError:
    print("matplotlib not available - plot the lists train_hist / val_hist separately")
except Exception as e:
    print("ERROR while plotting NN results:", repr(e))
    
print()

# ---- Compare in simulation ---------------------------------------------------
if nn_test:
    nn_gait_low = denorm(net.predict(phase_features(gait_phi, target_cond=0.0)))
    for k in range(n_vectors):
        for j in range(24):
            lo, hi = joint_bounds(j // 3, j % 3)
            nn_gait_low[k, j] = min(max(nn_gait_low[k, j], lo), hi)

    print("\nSimulation test (same fitness function):")
    print(f"  GA best gait       : fitness = {evaluate_gait(best_gait):.3f}")
    print(f"  NN gait (cond=1.0) : fitness = {evaluate_gait(nn_gait.tolist()):.3f}")
    print(f"  NN gait (cond=0.0) : fitness = {evaluate_gait(nn_gait_low.tolist()):.3f}")