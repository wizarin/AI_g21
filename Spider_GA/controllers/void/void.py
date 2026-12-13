import json
import csv
import random
from datetime import datetime
import os
from controller import Supervisor
#from compareGAandNN import best_GA_individual, best_NN_individual

# ========================== GA Settings =========================== #
# Central dictionary of settings for the genetic algorithm.         #
# Everything that might need tuning is in this dictionary.          #

GA_settings = {
    "pop_size": 3,                                                    # population size
    "joint_limits": {
        "hip_joint": (-157, 157),                                       # the lower and upper limits for the spider's hip joint
        "thigh_joint": (-157, 157),                                     # the lower and upper limits for the spider's thigh joint
        "knee_joint": (-200, 100)                                       # the lower and upper limits for the spider's knee joint
    },
    "generations": 10,                                                 # the maximum number of generations
    "tournament_size": 4,                                               # the number of individuals in a tournament
    "crossover_rate": 0.8,                                              # the probability that the crossover occurs
    "mutation_rate": 0.01,                                              # the probability a gene will mutate
    "sigma_start": 0.08,                                                # the strength of the mutation in the beginning
    "sigma_end": 0.02,                                                  # the strength of the mutation at the end
    "elites": 3,                                                        # the number of elite individuals carried to the next generation
    "patience": 100,                                                    # the maximum generations allowed without improving
    "target_fitness": None,                                             # the optimal fitness for an individual before the simulation stops
    "individual_length": 300,                                           # the length of an individual
    "evaluation_size": 300,                                             # the amount of genes used in the fitness evaluation
    "vector_interval": 5,                                               # the interval between each vector
    "f_height": 1,                                                      # the weight of the spider's height in terms of the fitness
    "f_forward": 10,                                                    # the weight of the spider's forward movement in terms of fitness
    "f_sideways": 5,                                                    # the weight of the spider's sideways movement in terms of the fitness (negatively applied)
    "leg_order": ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"],      # the order of the legs
    "joints": ["hip_joint", "thigh_joint", "knee_joint"],               # the order of the joints within each leg
    "standing_pos": [0.0, -1.0, 0.5, 0.0, -1.0, 0.5, 0.0, -1.0,         # these are the values of each limb in radians throughout the motor order (L1 hip, L1 thigh...)
                     0.5, 0.0, -1.0, 0.5, 0.0, 1.0, -0.5, 0.0, 
                     1.0, -0.5, 0.0, 1.0, -0.5, 0.0, 1.0, -0.5] 
}


# =========================== Robot Class ========================== #
# Class that controls the spider robot.                             #
# Handles the motors, GPS, stepping the simulation,                 #
# resetting to a standing pose, and evaluating an                   #
# individual's fitness. Everything that affects the robot is here.  #

class SpiderBot:
    def __init__(self):
        self.robot = Supervisor()                                       # classifies the robot as a supervisor helpful for resetting to stadning later
        self.timestep = int(self.robot.getBasicTimeStep())              # the amount of time that passes between each step so the spider can complete the movement
        self.robot.simulationSetMode(Supervisor.SIMULATION_MODE_FAST)   # forces the simulation into fast mode to speed up the simluation
        self.gps = self.robot.getDevice("gps")                          # finds the location of the spider in respect to the world
        self.gps.enable(self.timestep)                                  # turns the gps on so it updates its readings every timestep
        self.motors = self._load_motors()                               # calls load_motors function to establishes an order for the limbs
        self.standing_height = None                                     # establishes the standing_height variable so it can be used later
        self.body = None                                                # establishes the body variable so it can be used later
        self.trans_f = None                                             # establishes the trans_f variable so it can be used later
        self.rot_f = None                                               # establishes the rot_f variable so it can be used later
        self.start_t = None                                             # establishes the start_t variable so it can be used later
        self.start_r = None                                             # establishes the start_r variable so it can be used later

    def _load_motors(self):
        # Finds each leg joint's motor and stores them in a dictionary #
        motors = {}                                                     # creates an empty dictionary for the motor to be stored in
        for leg in GA_settings["leg_order"]:
            for jt in GA_settings["joints"]:
                motor = self.robot.getDevice(f"{leg}_{jt}")             # looks up the motor using its leg and joint name
                if motor is None:
                    print(f"WARNING: motor {leg}_{jt} not found")       # Raises an error if leg_joint pair cannot be found
                    continue
                motor.setVelocity(1.5)                                  # set max velocity for the motor to 1.5
                motors[f"{leg}_{jt}"] = motor                           # stores the motor in the dictionary under its leg_joint name
        return motors                                                   # returns the full dictionary

    def step(self, n=1):
        # Advances the simulation by n timesteps and exits if it equals -1 #
        for _ in range(n):
            if self.robot.step(self.timestep) == -1:                    # advances one timestep, and -1 means closing the simulation
                raise SystemExit                                        # stops cleanly when the simulation ends

    def apply_vector(self, vector):
        # Takes the list of vectors from the GA and applies each value to a leg in the corresponding order #
        i = 0                                                           # tracks which gene in the vector is being applied
        for motor in self.motors.values():
            motor.setPosition(vector[i])                                # sets the motor's target angle to the matching gene
            i += 1                                                      # moves on to the next gene for the next motor

    def set_standing(self):
        # Put all of the joints back to the starting position #
        i = 0                                                           # tracks which standing angle is being applied
        for motor in self.motors.values():
            motor.setPosition(GA_settings["standing_pos"][i])           # sets the motor's target angle to its standing angle
            i += 1                                                      # moves on to the next angle for the next motor

    def settle(self):
        # Lets the spider settle into its standing pose and records its starting height and position #
        self.set_standing()                                             # Sets the spider to standing position
        self.step(int(3000 / self.timestep))                            # steps for 3 seconds so robot can settle
        self.standing_height = self.gps.getValues()[2]                  # gets the z coordinate and prints below
        print(f"Standing height Z = {self.standing_height:.4f} m")

        self.body = self.robot.getSelf()                                # gets the spider's node so its position can be changed
        self.trans_f = self.body.getField("translation")                # gets the field that stores the spider's position
        self.rot_f = self.body.getField("rotation")                     # gets the field that stores the spider's rotation
        self.start_t = list(self.trans_f.getSFVec3f())                  # saves the starting position so every evaluation can reset to it
        self.start_r = list(self.rot_f.getSFRotation())                 # saves the starting rotation so every evaluation can reset to it

    def reset_to_standing(self):
        # Puts the spider back at its starting position and standing pose before each evaluation #
        self.body.resetPhysics()                                        # removes any momentum from the spider so that it does not interfere with the spiders movement.   
        new_position = [self.start_t[0], self.start_t[1], 
                        self.start_t[2] + 0.05]                         # starting position raised slightly so the spider drops onto the floor
        self.trans_f.setSFVec3f(new_position)                           # moves the spider to the new position
        self.rot_f.setSFRotation(self.start_r)                          # puts the spider back to its starting rotation
        self.body.resetPhysics()                                        # clean reset just incase
        self.set_standing()                                             # sets the legs to the standing pose
        self.step(int(1500 / self.timestep))                            # steps for 1.5 seconds so the spider can settle before the test

    def evaluate_gait(self, individual):
        # Runs an individual's gait in the simulation and returns its fitness score #
        self.reset_to_standing()                                        # same starting conditions
        start = self.gps.getValues()                                    # gets the spider x,y,z for reference
        z_values = []                                                   # stores the height throughout the simulation
        for vector in individual:                                       # each 24 angle pose in the individual
            self.apply_vector(vector)                                   # set the 24 angles
            for _ in range(GA_settings["vector_interval"]):             # allows the spider time to move to the pose
                self.step()                                             # advances the simulation by one timestep
                z_values.append(self.gps.getValues()[2])                # appends the z height
        end = self.gps.getValues()                                      # checks the end position

        total_steps = len(individual) * GA_settings["vector_interval"]  # how many simulation steps has passed for the individual
        height_total = 0                                                # running total of the heights
        for z in z_values:                                              # loops through recorded heights
            height_total += min(max(z, 0.0), self.standing_height)      # limits each height value so that its between 0 and the standing height
        height = ((height_total / total_steps / self.standing_height) 
                  if self.standing_height > 0 else 0.0)                 # this produces a value between 0 and 1. 1 being standing height and 0 being on the floor
        forward = end[0] - start[0]                                     # measures the x distance travelling
        sideways = abs(end[1] - start[1])                               # measures the y movement
        return (GA_settings["f_height"] * height                        # rewards staying tall
                + GA_settings["f_forward"] * forward                    # rewards moving forward
                - GA_settings["f_sideways"] * sideways)                 # penalises drifting sideways

# ====================== Population Generation ===================== #
# Creates the starting population for the GA.                       #
# Each individual is a sequence of 300 poses, and each pose is 24   #
# random joint angles (3 joints for each of the 8 legs).            #

def pop_gen():
    # Generates the starting population of random individuals, each a sequence of leg poses #
    pop = []                                                            # creates an empty list to hold the population
    for _ in range(GA_settings["pop_size"]):                            # creates one individual per population slot
        individual = []                                                 # 300 vectors
        for _ in range(GA_settings["individual_length"]):               # creates each pose in the individual
            vector = []                                                 # 24 genes
            for leg in GA_settings["leg_order"]:                        # goes through each leg in order
                if leg[0] == "L":                                       # left legs use negative thigh angles
                    vector.append(random.uniform(-157, 157) / 100)      # hip: random angle, divided by 100 to convert to radians
                    vector.append(random.uniform(-125, -50) / 100)      # thigh: random angle in the left leg's range
                    vector.append(random.uniform(-50, 50) / 100)        # knee: random angle close to straight
                else:                                                   # right legs use positive thigh angles
                    vector.append(random.uniform(-157, 157) / 100)      # hip: random angle, divided by 100 to convert to radians
                    vector.append(random.uniform(50, 125) / 100)        # thigh: random angle in the right leg's range
                    vector.append(random.uniform(-50, 50) / 100)        # knee: random angle close to straight
            individual.append(vector)                                   # adds the finished pose to the individual
        pop.append(individual)                                          # adds the finished individual to the population
    return pop                                                          # returns the full population

  
# ======================= Genetic Operators ======================== #
# Functions that create the next generation.                        #
# Selection picks the parents, crossover swaps legs between them,   #
# and mutation randomly nudges some of the joint angles.            #

def tournament_select(pop, fits):
    # Picks a random group of individuals and returns the fittest one as a parent #
    contestants = random.sample(range(len(pop)), GA_settings["tournament_size"])   # picks random individuals to compete by index, with no repeats
    best = contestants[0]                                               # assumes the first contestant is the best to start with
    for i in contestants[1:]:                                           # checks the remaining contestants one by one
        if fits[i] > fits[best]:                                        # checks if this contestant has a higher fitness than the current best
            best = i                                                    # updates the best contestant
    return pop[best]                                                    # returns the winning individual

def leg_crossover(parent1, parent2):
    # Swaps whole legs between two parents to create two children #
    child1 = [row[:] for row in parent1]                                # this copies parent1's genes straight onto child1 creating a new list
    child2 = [row[:] for row in parent2]                                # this copies parent2's genes straight onto child2 creating a new list
    for vector_idx in range(len(parent1)):                              # goes through the individual's length
        for leg in range(len(GA_settings["leg_order"])):                # goes through each leg one by one
            if random.random() < GA_settings["crossover_rate"]:         # this decides the probability of a crossover
                start = leg * len(GA_settings["joints"])                # finds where the legs starts (L1 = 0, L2 = 3 etc) (L1 = (hip = 0, thigh = 1, knee = 2))
                for joint in range(len(GA_settings["joints"])):         # loops through the joints on each leg
                    child1[vector_idx][start + joint] = parent2[vector_idx][start + joint]   # child1 takes this joint from parent2
                    child2[vector_idx][start + joint] = parent1[vector_idx][start + joint]   # child2 takes this joint from parent1
    return child1, child2                                               # returns the two new children 

def mutate(individual, sigma_frac):
    # Randomly adjusts some of an individual's joint angles to add variation #
    for vector in range(GA_settings["individual_length"]):              # loops through the 300 vectors
        for joint in range(24):                                         # loops through all the joints
            if random.random() < GA_settings["mutation_rate"]:          # decides the probability that this gene mutates
                joint_name = GA_settings["joints"][joint % 3]           # works out the joint type (0 = hip, 1 = thigh, 2 = knee) from the gene's position
                low = GA_settings["joint_limits"][joint_name][0] / 100  # gets the joints lower limit
                high = GA_settings["joint_limits"][joint_name][1] / 100 # gets the joints upper limit
                sigma = sigma_frac * (high - low)                       # scales the mutation strength to the joint's range
                new_angle = individual[vector][joint] + random.gauss(0, sigma)   # adds a small random change to the current angle
                individual[vector][joint] = min(max(new_angle, low), high)       # keeps the new angle within the joint's limits
    return individual                                                   # returns the mutated individual

# ========================= Running the GA ========================= #
# Runs the evolution loop.                                          #
# Scores each generation, carries over the elites, breeds the       #
# rest, and tracks the best, average and worst fitness over time.   #


def run_ga(bot):
    # Runs the genetic algorithm and returns the best individual, its fitness, and the logs #
    gen_logs = []                                                       # stores the data for every generation so it can be saved later

    # Create and score the first batch of random candidates.
    print("Evaluating generation 0...")
    population = pop_gen()                                              # generates the initial population
    fitnesses = []                                                      # creates the list of fitnesses
    for individual in population:                                       # goes through each individual in the population
        fitnesses.append(bot.evaluate_gait(individual))                 # adds the fitness of the individual to the list

    # Keep track of the strongest candidate
    best_idx = 0                                                        # assumes the first individual is the best to start with
    for i in range(1, GA_settings["pop_size"]):                         # loops through the individuals in the population
        if fitnesses[i] > fitnesses[best_idx]:                          # checks if current individuals fitness is better than the best
            best_idx = i                                                # updates the best individual
    best_individual = population[best_idx]                              # records the best individual
    best_fitness = fitnesses[best_idx]                                  # records the best fitness score
    history = []                                                        # stores (generation, best, average, worst) for the fitness plot
    stale = 0                                                           # starts the no improvement counter

    # Record generation 0 data for the run text file
    gen0_avg = sum(fitnesses) / GA_settings["pop_size"]                 # average fitness of the first population
    gen_logs.append({
        "gen": 0,                                                       # generation number
        "best_fit": best_fitness,                                       # best fitness in this generation
        "best_ind": list(best_individual),                              # the best individual in this generation
        "avg_fit": gen0_avg,                                            # average fitness in this generation
        "individuals": sorted([(fitnesses[i], list(population[i])) 
                               for i in range(GA_settings["pop_size"])],
                               key=lambda x: x[0], reverse=True)        # every individual with its fitness, best first
    })

    for generation in range(1, GA_settings["generations"] + 1):         # runs once per generation
        # Gradually reduce mutation size so later generations make smaller changes.
        sigma = GA_settings["sigma_start"] + (GA_settings["sigma_end"] - GA_settings["sigma_start"]) * generation / GA_settings["generations"]
        order = []                                                      # will hold the population indexes sorted from best to worst

        for i in range(GA_settings["pop_size"]):                        # creates a list of indexes 0 to pop_size - 1
            order.append(i)                                             # adds each index to the list

        for a in range(1, GA_settings["pop_size"]):                     # insertion sort: takes each index in turn
            current = order[a]                                          # the index being placed
            b = a - 1                                                   # starts comparing with the item before it

            while b >= 0 and fitnesses[order[b]] < fitnesses[current]:  # shifts lower-fitness items along to make room
                order[b + 1] = order[b]                                 # moves the lower-fitness item up one place
                b -= 1                                                  # moves on to the previous item
            order[b + 1] = current                                      # places the index in its sorted position

        # Copy the top candidates unchanged into the next generation.
        new_population = []                                             # the next generation's individuals
        new_fitness = []                                                # the next generation's fitness scores

        # Carry over the elites unchanged into the next generation.
        for k in range(GA_settings["elites"]):                          # goes through the top individuals
            new_population.append(population[order[k]])                 # copies the elite individual across
            new_fitness.append(fitnesses[order[k]])                     # copies its fitness so it doesn't need re-evaluating

        # Fill the remaining tournament slots with selected, crossed-over, and mutated offspring.
        while len(new_population) < GA_settings["pop_size"]:            # keeps going until the population is full
            parent1 = tournament_select(population, fitnesses)          # picks the first parent
            parent2 = tournament_select(population, fitnesses)          # picks the second parent

            if random.random() < GA_settings["crossover_rate"]:         # decides whether crossover happens
                child1, child2 = leg_crossover(parent1, parent2)        # swaps legs between the parents
            else:
                child1 = [row[:] for row in parent1]
                child2 = [row[:] for row in parent2]                    # no crossover, the children are copies of the parents
            mutated1 = mutate(child1, sigma)                            # randomly nudges some of the first child's genes
            mutated2 = mutate(child2, sigma)                            # randomly nudges some of the second child's genes

            if len(new_population) < GA_settings["pop_size"]:           # checks there is still room in the population
                new_population.append(mutated1)                         # adds the first child
                new_fitness.append(bot.evaluate_gait(mutated1))         # scores the first child in the simulation

            if len(new_population) < GA_settings["pop_size"]:           # checks there is still room in the population
                new_population.append(mutated2)                         # adds the second child
                new_fitness.append(bot.evaluate_gait(mutated2))         # scores the second child in the simulation

        # Replace the old population and measure how this generation performed.
        population = new_population                                     # the new generation replaces the old one
        fitnesses = new_fitness                                         # and so do its fitness scores
        gen_best = fitnesses[0]                                         # assumes the first individual is the best to start with
        gen_best_idx = 0                                                # index of the best individual in this generation
        worst = fitnesses[0]                                            # assumes the first individual is the worst to start with
        total = 0                                                       # running total used for the average

        # Record the best, average, and worst fitness for this generation.
        for i in range(GA_settings["pop_size"]):                        # goes through every individual
            score = fitnesses[i]                                        # the individual's fitness
            total = total + score                                       # adds it to the running total
            if score > gen_best:                                        # checks for a new best
                gen_best = score                                        # updates the best fitness
                gen_best_idx = i                                        # updates the best individual's index
            if score < worst:                                           # checks for a new worst
                worst = score                                           # updates the worst fitness
        avg = total / GA_settings["pop_size"]                           # works out the average fitness
        history.append((generation, gen_best, avg, worst))              # stores this generation's results for the plot

        # Record this generation's best, average, and all individuals for the run text file
        gen_logs.append({
            "gen": generation,                                          # generation number
            "best_fit": gen_best,                                       # best fitness in this generation
            "best_ind": list(population[gen_best_idx]),                 # the best individual in this generation
            "avg_fit": avg,                                             # average fitness in this generation
            "individuals": sorted([(fitnesses[i], list(population[i])) 
                                   for i in range(GA_settings["pop_size"])],
                                   key=lambda x: x[0], reverse=True)    # every individual with its fitness, best first
        })

        # Save any new overall best and track how long progress has stalled.
        if gen_best > best_fitness:                                     # checks if this generation beat the overall best
            best_fitness = gen_best                                     # updates the overall best fitness
            best_individual = population[gen_best_idx]                  # updates the overall best individual
            stale = 0                                                   # resets the no improvement counter
        else:
            stale += 1                                                  # no improvement, so the counter goes up

        # Show the generation's results and stop if either stopping condition of fitness or non-improvements over time is met.
        print(f"Gen {generation:3d}: best={gen_best:.3f} avg={avg:.3f} "
            f"worst={worst:.3f} overall={best_fitness:.3f}")

        if stale >= GA_settings["patience"]:                            # stops if there has been no improvement for too long
            print("Early stop: no improvement.")
            break
        if GA_settings["target_fitness"] is not None and best_fitness >= GA_settings["target_fitness"]:   # stops if the target fitness is reached
            print("Target fitness reached.")
            break

    print(f"Evolution finished. Best fitness = {best_fitness:.4f}")
    return best_individual, best_fitness, history, gen_logs             # hands the results back to main()


# ============================ Outputs ============================= #
# Functions that save the results of a run.                         #
# Writes the generation logs, the best gait, the fitness history    #
# and the fitness plot to files.                                    #

def save_logs(gen_logs):
    # Writes four text logs (best, average, and every individual per generation and final generation fitness) to the outputs folder #
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")            # timestamp so each run saves to its own files
    pop_log_filename = f"ga_populations_{run_timestamp}.txt"            # filename for the log of every individual
    best_pop_log_filename = f"best_ga_populations_{run_timestamp}.txt"  # filename for the log of each generation's best
    avg_pop_log_filename = f"avg_ga_populations_{run_timestamp}.txt"    # filename for the log of each generation's average
    final_pop_log_filename = f"final_ga_population_{run_timestamp}.txt" # filename for the log of the final generation fitness

    os.makedirs("outputs", exist_ok=True)                               # creates the outputs folder if it doesn't exist

    # Write best of each population to a file
    best_pop_log_path = os.path.join("outputs", best_pop_log_filename)  # full path of the best log
    with open(best_pop_log_path, "w") as f:                             # opens the file for writing
        f.write("========================================\n")           # header line
        f.write("BEST OF EACH POPULATION\n")                            # title
        f.write("========================================\n")           # header line
        for entry in gen_logs:                                          # goes through each generation
            f.write(f"Gen {entry['gen']}: best_fitness={entry['best_fit']:.6f}\n")   # writes the generation's best fitness
    print(f"Saved best population log to {best_pop_log_path}")

    # Write average of each population to a file
    avg_pop_log_path = os.path.join("outputs", avg_pop_log_filename)    # full path of the average log
    with open(avg_pop_log_path, "w") as f:                              # opens the file for writing
        f.write("\n========================================\n")         # header line
        f.write("AVERAGE OF EACH POPULATION\n")                         # title
        f.write("========================================\n")           # header line
        for entry in gen_logs:                                          # goes through each generation
            f.write(f"Gen {entry['gen']}: avg_fitness={entry['avg_fit']:.6f}\n")     # writes the generation's average fitness
    print(f"Saved average population log to {avg_pop_log_path}")

    # Write all individuals to a file
    pop_log_path = os.path.join("outputs", pop_log_filename)            # full path of the all-individuals log
    with open(pop_log_path, "w") as f:                                  # opens the file for writing
        f.write("\n========================================\n")         # header line
        f.write("ALL INDIVIDUALS OF EACH POPULATION\n")                 # title
        f.write("========================================\n")           # header line
        for entry in gen_logs:                                          # goes through each generation
            f.write(f"\n--- Generation {entry['gen']} ---\n")           # writes the generation heading
            for idx, (ind_fit, ind_genes) in enumerate(entry["individuals"]):   # goes through each individual with its index
                f.write(f"Individual {idx}: fitness={ind_fit:.6f} | genes={ind_genes}\n")   # writes its fitness and genes
    print(f"Saved population log to {pop_log_path}")

    # Write final generation to a file
    final_pop_log_path = os.path.join("outputs", final_pop_log_filename)
    with open(final_pop_log_path, "w") as f:
        f.write("\n========================================\n")
        f.write("INDIVIDUALS OF FINAL POPULATION\n")
        f.write("========================================\n")
        final_entry = gen_logs[-1]
        f.write(f"\n--- Generation {final_entry['gen']} ---\n")
        for idx, (ind_fit, ind_genes) in enumerate(final_entry["individuals"]):
            f.write(f"Individual {idx}: fitness={ind_fit:.6f} | genes={ind_genes}\n")
    print(f"Saved final population log to {final_pop_log_path}")


def save_best(best_individual, best_fitness):
    # Saves the best gait as a CSV of poses and a JSON file containing its genes and fitness #
    with open("best_gait.csv", "w", newline="") as f:                   # opens the CSV file for writing
        writer = csv.writer(f)                                          # creates a CSV writer
        for row in best_individual:                                     # goes through each pose (vector) in the gait
            writer.writerow(row)                                        # writes the pose as one row of 24 angles
    with open("best_chromosome.json", "w") as f:                        # opens the JSON file for writing
        data = {"genes": best_individual, "fitness": best_fitness, "order": GA_settings["leg_order"]}   # bundles the genes, fitness and leg order
        json.dump(data, f)                                              # writes the bundle to the file


def save_history(history):
    # Saves the best, average, and worst fitness of every generation to a CSV #
    with open("fitness_history.csv", "w", newline="") as f:             # opens the CSV file for writing
        writer = csv.writer(f)                                          # creates a CSV writer
        writer.writerow(["gen", "best", "avg", "worst"])                # writes the column headings
        for row in history:                                             # goes through each generation's results
            writer.writerow(row)                                        # writes one row per generation


def plot_history(history):
    # Plots the best, average, and worst fitness per generation and saves it as an image #
    try:
        import matplotlib                                               # imported here so a missing install doesn't crash the script
        matplotlib.use("Agg")                                           # draws to an image file instead of opening a window
        import matplotlib.pyplot as plt
        generations_list = []                                           # x values: generation numbers
        best_fit = []                                                   # y values: best fitness
        average_fit = []                                                # y values: average fitness
        worst_fit = []                                                  # y values: worst fitness
        for row in history:                                             # splits each history row into its separate lists
            generations_list.append(row[0])
            best_fit.append(row[1])
            average_fit.append(row[2])
            worst_fit.append(row[3])

        plt.plot(generations_list, best_fit, label="best")              # draws the best fitness line
        plt.plot(generations_list, average_fit, label="average")        # draws the average fitness line
        plt.plot(generations_list, worst_fit, label="worst")            # draws the worst fitness line
        plt.xlabel("Generation")                                        # x axis label
        plt.ylabel("Fitness")                                           # y axis label
        plt.legend()                                                    # shows which line is which
        plt.grid(True)                                                  # adds a background grid
        plt.title("GA fitness progression")                             # chart title
        plt.savefig("fitness_plot.png", dpi=150)                        # saves the chart as an image
        print("Saved fitness_plot.png")
    except ImportError:
        print("matplotlib not available in Webots Python - plot fitness_history.csv separately")

# ============================== Main ============================== #
# Entry point of the program.                                       #
# Sets up the robot, runs the GA, then saves the results.           #

def main():
    # Runs the whole program: set up the robot, evolve a gait, then save the results #
    bot = SpiderBot()                                                   # create the robot
    bot.settle()                                                        # settle and record standing height and start pose
    best_individual, best_fitness, history, gen_logs = run_ga(bot)      # run the evolution
    save_logs(gen_logs)                                                 # saves the three text logs
    save_best(best_individual, best_fitness)                            # saves the best gait
    save_history(history)                                               # saves the fitness history
    plot_history(history)                                               # saves the fitness plot

    from ast import literal_eval
    from pathlib import Path

    output_dir = Path(__file__).resolve().parents[4] / "outputs"
    best_GA_individual_path = output_dir / "best_GA_individual.txt"

    with best_GA_individual_path.open("r") as f:

        best_GA_individual_text = f.read()

    best_GA_individual = literal_eval(
        best_GA_individual_text.split("| genes=", 1)[1].strip()
    )

    best_NN_individual_path = output_dir / "best_NN_individual.txt"
    with best_NN_individual_path.open("r") as f:
        best_NN_individual_text = f.read()


    best_NN_individual = literal_eval(
    best_NN_individual_text.split("| genes=", 1)[1].strip()
    )

    best_GA_fitness = bot.evaluate_gait(best_GA_individual)
    best_NN_fitness = bot.evaluate_gait(best_NN_individual)

    comparison_path = output_dir / "best_individuals.txt"
    with comparison_path.open("w") as f:
        f.write("Best GA individual\n")
        f.write("==================\n")
        f.write(f"Fitness: {best_GA_fitness:.6f}\n")
        json.dump(best_GA_individual, f, indent=2)
        f.write("\n\nBest NN individual\n")
        f.write("==================\n")
        f.write(f"Fitness: {best_NN_fitness:.6f}\n")
        json.dump(best_NN_individual, f, indent=2)
        f.write("\n")

    print(f"Saved GA and NN individuals to {comparison_path}")

if __name__ == "__main__":
    main()
