# Spider Bot Genetic Algorithm

A genetic algorithm (GA) that evolves a walking gait for an eight-legged spider robot in the Webots simulator. The GA runs inside a Webot Supervisor controller, scores each candidate gait by running it in a simulated environment. it saves the best gait found as well as logs and a fitness plot.

## Running in Webots
1. Put the controller file(void.py) in your Webots controller folder(controllers).
2. In protos/SpiderOctopod.proto, on line 14 change supervisor 'FALSE' to 'TRUE'
2. Open the world and start the simulation. The GA runs automatically.
3. Progress prints to the Webots console once per generation and creates output files when complete.

## Outputs

| File | Location | Contents |
|------|----------|----------|
| `best_ga_populations_<timestamp>.txt` | `outputs/` | Best fitness of each generation |
| `avg_ga_populations_<timestamp>.txt` | `outputs/` | Average fitness of each generation |
| `ga_populations_<timestamp>.txt` | `outputs/` | Every individual and its fitness for each generation |
| `best_gait.csv` | controller folder | Best gait, one pose (24 angles) per row |
| `best_chromosome.json` | controller folder | Best genes, fitness, and leg order |
| `fitness_history.csv` | controller folder | Generation, best, average and worst fitness |
| `fitness_plot.png` | controller folder | Plot of fitness over generations |

## How It Works

### Encoding
- An individual is one gait, which is a sequence of 300 poses (vectors)
- A pose is 24 joints in radians: 8 legs x 3 joints (hip, thigh, knee)
- Genes are ordered by leg (L1, L2, L3, L4, R1, R2, R3, R4) and then by joint (hip, thigh, knee)
- Each pose is held for a vector_interval which is a simulation step before the next position is applied

### Fitness
Each individual is reset to a standing pose, played through the simulation and scored with:
"fitness = f_height * height + f_forward * forward - f_sideways * sideways"

height = Average body height, capped between 0 and the standing height, 0-1 respectedly
forward = Distance travelled along the x axis
sideways = 	Absolute drift along the y axis (penalised)

### Evolution loop
1. Generate a random starting population
2. Evaluate every individual in the simulation
3. For each generation
   - Sort by fitness and carry the top elites across unchanged
   - Fill the rest with offspring: tournament selection picks two parents, leg crossover swaps whole legs between them, then Gaussian mutation adjusts some genes
   - Mutation strength (sigma) decays from sigma_start to sigma_end (Decay allows convergence on an optimal solution, shifting from exploration towards exploitation)
   - Record the best, average and worst fitness
4. Stops at the maximum number of generations, after patience generations without improvement, or when target_fitness is reached

## Project structure

| Section | Contents |
|---------|----------|
| GA Settings | `GA_settings` dictionary holding every tunable parameter |
| Robot Class | `SpiderBot`: Supervisor, GPS and motor setup, stepping, applying poses, resetting, `evaluate_gait` |
| Population Generation | `pop_gen` |
| Genetic Operators | `tournament_select`, `leg_crossover`, `mutate` |
| Running the GA | `run_ga` |
| Outputs | `save_logs`, `save_best`, `save_history`, `plot_history` |
| Main | `main()` entry point |

## Robot and world requirements
- The Robot node must have supervisor TRUE.
- It needs a GPS device named gps.
- It needs 24 motors named <leg>_<joint>, for example L1_hip_joint, R4_knee_joint.
- The robot must be able to reset its own translation and rotation fields.

Evaluation is slow because every individual is simulated for 300 poses. The simulation is set to fast mode, and the total time scales with pop_size x generations

## Settings

All settings live in `GA_settings`.
 
| Setting | Default | Description |
|---------|---------|-------------|
| `pop_size` | 100 | Individuals per generation |
| `generations` | 100 | Maximum generations |
| `tournament_size` | 4 | Contestants per tournament |
| `crossover_rate` | 0.8 | Probability of crossover (also applied per leg inside `leg_crossover`) |
| `mutation_rate` | 0.01 | Probability that each gene mutates |
| `sigma_start` / `sigma_end` | 0.08 / 0.02 | Mutation strength at the start and end of the run, as a fraction of the joint range |
| `elites` | 3 | Best individuals copied unchanged to the next generation |
| `patience` | 100 | Generations without improvement before stopping early |
| `target_fitness` | `None` | Stop when this fitness is reached (`None` disables it) |
| `individual_length` | 300 | Poses per individual |
| `vector_interval` | 5 | Simulation steps each pose is held for |
| `f_height` / `f_forward` / `f_sideways` | 1 / 10 / 5 | Fitness weights |
| `joint_limits` | see file | Allowed angle range per joint type, in hundredths of a radian |
| `leg_order`, `joints` | see file | Leg and joint ordering used for genes and motor names |
| `standing_pos` | see file | The 24 joint angles of the standing pose |
 
`evaluation_size` is defined in the settings but is not currently used.

## Known limitations
 
- Fitness is measured from a single run per individual, so simulation noise can affect scores.
- Starting angles are drawn from a narrower range than `joint_limits`, and mutation can move genes out towards the full limits.
- Reports a single best gait only; there is no separate replay script yet.
