from ast import literal_eval
from pathlib import Path
import math
from void_temp import SpiderBot


def get_ga_gait():
    data_file = (Path(__file__).resolve().parent.parent/ "void" / "outputs"/ "example_final_ga_population.txt") 

    with data_file.open("r", encoding="utf-8") as file:
        for line in file:
            if "genes=" not in line:
                continue
            genes_str = line.split("genes=", 1)[1].strip() 
            ga_gait = literal_eval(genes_str)
            break
    return ga_gait


def get_nn_gait():
    data_file = Path(__file__).resolve().parents[3] / "nn_outputs" / "example_predicted_gait.txt"
    with data_file.open("r") as f:
        gait_text = f.read()
    nn_gait = literal_eval(gait_text)

    for vector in nn_gait:
        for i in range(len(vector)):
            if i % 3 == 0:  # Hip joint
                vector[i] = max(math.radians(-90), min(vector[i], math.radians(90)))

            elif i % 3 == 1:  # Thigh joint
                vector[i] = max(math.radians(-90), min(vector[i], math.radians(90)))

            else:  # Knee joint
                vector[i] = max(math.radians(-200), min(vector[i], math.radians(100)))

    return nn_gait


def main():
    # Runs the whole program: set up the robot, evolve a gait, then save the results #
    bot = SpiderBot()                                                   
    bot.settle()
    ga_gait = get_ga_gait()
    nn_gait = get_nn_gait()     
    # ga_fitness = bot.evaluate_gait(ga_gait)
    nn_fitness = bot.evaluate_gait(nn_gait)     
    # print(f"GA fitness: {ga_fitness}, NN_fitness: {nn_fitness}")

    # if ga_fitness > nn_fitness:
    #     print("GA gait is fitter.")
    # elif nn_fitness > ga_fitness:
    #     print("NN gait is fitter.")
    # else:
    #     print("Both gaits have equal fitness.")

    # difference = abs(ga_fitness - nn_fitness)
    # print(f"Fitness difference: {difference:.4f}")                                        
                                             
if __name__ == "__main__":
    main()