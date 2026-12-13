# Read 2 txt files
# Fittest individual
# Import from void spiderbot class, ga settings, supervisor
# read fittest individual from final gen
# nn make textfile predicted gate - read

# run two individual using evaluate gate
# put in text file

from ast import literal_eval
from pathlib import Path
from Spider_GA.controllers.void.void import SpiderBot, GA_settings


best_GA_individual_path = Path(__file__).resolve().parent.parent / "outputs" / "best_GA_individual.txt"
with best_GA_individual_path.open("r") as f:
    best_GA_individual_text = f.read()

best_GA_individual = literal_eval(
    best_GA_individual_text.split("| genes=", 1)[1].strip()
)

best_NN_individual_path = Path(__file__).resolve().parent.parent / "outputs" / "best_NN_individual.txt"
with best_NN_individual_path.open("r") as f:
    best_NN_individual_text = f.read()

best_NN_individual = literal_eval(
    best_NN_individual_text.split("| genes=", 1)[1].strip()
)

SpiderBot.evaluate_gait(best_GA_individual)
SpiderBot.evaluate_gait(best_NN_individual)

