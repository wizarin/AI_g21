# Nueral Network

This network takes an x amount (defined in code by NN_settings['input_size']) of connsecutive input vectors in a gait and predicts the next vector.

#### Failed experiment
    Once trained and tested the network is used to predict a gait of 300 steps using a single starting gait. 
    Each prediction is recursively added as part of the input for the next prediction.
#### Results
    Using recursive input causes the join angles to converge towards a fixed stable configuration.
    Caused by regression towards the mean, as MSE was used. 
    Also potentially a stable-point covergence, recursive inputs may have a stable equilibrium.

## Running the network
NN.py - Main Nueral Network file: Run this file to train & test the network and predict a 300 step gait
#### Failed experiment
compareGA_NN.py: A controller file for Webots used to measure the fitness of a gait from the GA and a predicted gait from the NN. To use:
    Place in controllers folder in a Webots world and rename void.py to void_temp.py, then rename compareGA_NN.py to void.py
    Run Webots world once compareGA_NN(renamed to void.py) is the contoller file, fitness outputs are displayed in console.


## Outputs
| File | Location | Contents |
|------|----------|----------|
"nn_overfit_underfit_{number of input vectors}.png" | 'nn_outputs/' | Over/Underfit graph for training and validation data, one for each tested input size
"spider_model_npz_{timestamp}" | 'nn_outputs/' | Trained parameters of a model + variables used in model reconstruction
"predicted_gate_{timestamp}" | 'nn_outputs/' | The 300 step gait predicted in NN.py

Example outputs have been included in case of unexpected output error, example files start with "example_"filename