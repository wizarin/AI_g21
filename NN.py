import csv
import numpy as np
from datetime import time, datetime
import os
from pathlib import Path
import ast

# ========================= NN SETTINGS (all tunable) =========================
NN_settings = {
    "layer_sizes" : [96, 128, 64, 24],      # number of neurons in each layer
    "learning_rate" : 0.005,                # Adam optimised learning rate
    "epochs" : 1000,                        # number of epochs
    "batch" : 32,                           # number of samples per training batch
    "input_size" : 4,                       # number of vectors used as the input
    "training_data_split" : 0.7,            # percentage of data split for training
    "valid_data_split" : 0.15,              # percentage of data split for validation
    "test_data_split" : 0.15,               # percentage of data split for testing
    "gradient" : True,                      # Toggle to check backpropagation gradients against numerical gradient
    "pytorch" : True,                       # Toggle to compare against PyTorch trained NN
    "test" : True,                          # comapre GA and NN fitnesses in simulation
    "state" : 0                             # Seed used for generating random values, allows reporducable generation
}
# ========================= NEURAL NETWORK =========================

np.random.seed(seed=0) # the random seed the NN simulation is run at

# ---- Data ------------------------------------------------------------------
# Take top 20%(can be a variable in settings e.g. NN_settings["GA_percentage"]) of final generation from GA
# Normalise the joint angles to be on a comparable numerical scale. Normalise for each joint type
# Currently angles are in different ranges so a higher range can have a larger impact on learning
    # Find mean and standard deviation across all angles in the data set for each joint type. 3 means and 3 SD
    # normalised_angle = (angle - mean) / std_dev
    # angle = (normalised_angle * std_dev) + mean
# Split each individual into input/output pairs using NN_settings["input_size"]
    # input: steps 1-4, output: step 5
    # input: steps 2-5, output: step 6
    # ...
    # input: steps 295-299, output: step 300
# Split dataset into training, validation and test data

#so variable = inline comment, otherwise line above. variable block = above aswell. thats fair. enjoy your break

def normalise(raw_data):
    joint1_list = []
    joint2_list = []
    joint3_list = []

    for individual in raw_data:
        for vector in individual:
            #Check to see which type of joint the angle belongs to and adds it to the corresponding list.
            for i in range(len(vector)):   
                if i % 3 == 0:
                    joint1_list.append(vector[i])
                elif i % 3 == 1:
                    joint2_list.append(vector[i])
                else:
                    joint3_list.append(vector[i])
    j1_mean = np.mean(joint1_list)
    j2_mean = np.mean(joint2_list)
    j3_mean = np.mean(joint3_list)
    j1_std = np.std(joint1_list)
    j2_std = np.std(joint2_list)
    j3_std = np.std(joint3_list)

    # normalised_angle = (angle - mean) / std_dev
    for individual in raw_data: 
        for vector in individual:
            # Checks to see which type of joint the angle belongs to and normalises it using the corresponding mean and standard deviation.
            for i in range(len(vector)):
                if i % 3 == 0:
                    vector[i] = (vector[1] - j1_mean) / j1_std
                elif i % 3 == 1:
                    vector[i] = (vector[1] - j2_mean) / j2_std
                else:
                    vector[i] = (vector[i] - j3_mean) / j3_std
    norm_dict = {
        "joint_1_mean": j1_mean,
        "joint_1_std": j1_std,
        "joint_2_mean": j2_mean,
        "joint_2_std": j2_std,
        "joint_3_mean": j3_mean,
        "joint_3_std": j3_std
    }
    return raw_data, norm_dict

def denormalise(prediction, norm_dict):
    norm_prediction = []
    # denormalised angle = (normalised_angle * std_dev) + mean
    # Check to see which type of joint the angle belongs to and denormalises it using the corresponding mean and standard deviation.
    for i in range(len(prediction)):
        if i % 3 == 0:
            norm_prediction[i] = (prediction[i] * norm_dict["joint_1_std"]) + norm_dict["joint_1_mean"]
        elif i % 3 == 1:
            norm_prediction[i] = (prediction[i] * norm_dict["joint_2_std"]) + norm_dict["joint_2_mean"]
        else:
            norm_prediction[i] = (prediction[i] * norm_dict["joint_3_std"]) + norm_dict["joint_3_mean"]
    return norm_prediction

def data():
    data_file = (Path(__file__).resolve().parent/ "Spider_GA" / "controllers" / "void" / "outputs"/ "final_ga_population_20261210_152920.txt") 
    #name of my ga file, route needs changing before/running.

    all_genes = []

    with data_file.open("r", encoding="utf-8") as file:
        for line in file:
            if "genes=" not in line:
                continue
            genes_str = line.split("genes=", 1)[1].strip() # splits each line around the first "genes=". so the [1] means we take the 2nd half of the split.  
            all_genes.append(ast.literal_eval(genes_str)) # takes that string and turns it into a list of lists of floats.
            pass

    normalised_data, norm_dict = normalise(all_genes)

    for i in range(NN_settings["ga_percentage"]):
        all_inputs = []
        all_outputs = []
        current_input = []
        target_index = list(range(NN_settings["input_size"]))

        for j in range(NN_settings["input_size"], len(normalised_data[i])):
            for k in target_index:
                current_input.append(normalised_data[i][k])
            current_output = normalised_data[i][target_index[-1]+1] 
            all_inputs.append(current_input)
            all_outputs.append(current_output)
            target_index = target_index[1:]+[j]

    train_inputs = []
    train_outputs = []
    val_inputs = []
    val_outputs = []
    test_inputs = []
    test_outputs = []

    for i in range(len(all_inputs)):
        # if it's currently less than or equal to 70% of the data then it gets set for training, between 70% and 85% gets set forvalidation, and the rest gets set for testing
        if i <= len(all_inputs) * NN_settings["training_data_split"]: 
            train_inputs.append(all_inputs[i])
            train_outputs.append(all_outputs[i])
        elif i < len(all_inputs) * (NN_settings["training_data_split"] + NN_settings["valid_data_split"]): 
            val_inputs.append(all_inputs[i])
            val_outputs.append(all_outputs[i])
        else:
            test_inputs.append(all_inputs[i])
            test_outputs.append(all_outputs[i])

    data = {
         "training_inputs" : train_inputs,
         "training_outputs" : train_outputs,
         "validation_inputs" : val_inputs,
         "validation_outputs" : val_outputs,
         "testing_inputs" : test_inputs,
         "testing_outputs" : test_outputs,
         "norm_dict" : norm_dict
     }
    return data
# ========================= NEURAL NETWORK =========================

np.random.seed(NN_settings["state"]) # the random seed the NN simulation is run at

# ---- Data ------------------------------------------------------------------
# Take top 20%(can be a variable in settings e.g. NN_settings["GA_percentage"]) of final generation from GA
# Normalise the joint angles to be on a comparable numerical scale. Normalise for each joint type
# Currently angles are in different ranges so a higher range can have a larger impact on learning
    # Find mean and standard deviation across all angles in the data set for each joint type. 3 means and 3 SD
    # normalised x = (x - mean) / standard_deviation
    # de-normalise predicted output using inverse function
# Split each individual into input/output pairs using NN_settings["input_size"]
    # input: steps 1-4, output: step 5
    # input: steps 2-5, output: step 6
    # ...
    # input: steps 295-299, output: step 300
# Split dataset into training, validation and test data

def normalise(raw_data):
    pass
    # return dataset, norm_dict

def denormalise(prediction):
    pass
    # return denormalised_output

def data():
    pass
    # dataset, norm_dict = normalise(raw_data)
    # data = {
    #     "training_inputs" : train_inputs,
    #     "training_outputs" : train_outputs,
    #     "validation_inputs" : val_inputs,
    #     "validation_outputs" : val_outputs,
    #     "testing_inputs" : test_inputs,
    #     "testing_outputs" : test_outputs,
    #     "norm_dict" : norm_dict
    # }
    # return data

# Function to de-normalise a 1x24 vector (a prediction)

# ---- Network  -------------------------------------------------
class MLP:
    def __init__(self, layer_sizes):
        rng = np.random.RandomState(NN_settings["state"])

        # stores 2D NumPy arrays for each layer
        self.weights = []
        self.biases = []

        # Initialise weights and biases
        for layer in range(len(layer_sizes) - 1):
            i = layer_sizes[layer]      # Number of input neurons for current layer
            o = layer_sizes[layer + 1]  # Number of output neurons for current layer
            if layer == len(layer_sizes) - 2:
                # Xavier initialisation for output layer
                scale = np.sqrt(2.0 / (i + o))
            else:
                # He initialisation for hidden layers
                scale = np.sqrt(2.0 / i)
            self.weights.append(rng.randn(i, o) * scale)
            self.biases.append(np.zeros((1, o)))

        # Initialise arrays of zeroes for the two moving averages used in Adam optimisation
        self.m = []         # First moment - moving average of gradients
        self.v = []         # Second moment - moving average of squared gradients
        for p in self.weights + self.biases:
            self.m.append(np.zeros_like(p))
            self.v.append(np.zeros_like(p))
        self.t = 0

    # Feedforward function, returns history of outputs at each layer
    # Can be used to run batches of samples as NumPy matrix multiplication (@) supports batch inputs
    def forward(self, X):
        activations = [X]   # first layer of acitvation history is the input layer
        for i in range(len(self.weights)):
            weighted_sum = activations[-1] @ self.weights[i] + self.biases[i]
            if i == len(self.weights) - 1:
                # Output layer is linear, no activation function
                activations.append(weighted_sum)
            else:
                # Apply ReLU activation function
                activations.append(np.maximum(0, weighted_sum))
        return activations

    # Prediction is the output from final layer of feedforward function
    def predict(self, X):
        return self.forward(X)[-1]

    # Loss function using Mean Squared Error
    def loss(self, X, Y):
        return float(np.mean((self.predict(X) - Y) ** 2))

    # Iterates backwards through the network to calculate the gradients of weights and biases at each layer
    def backward(self, activations, target_outputs):
        n, k = target_outputs.shape                                  # number of samples in batch, number of output neurons
        delta = 2.0 * (activations[-1] - target_outputs) / (n * k)   # Derivative of MSE loss function with respect to each predicted output at the output layer
        gW = [None] * len(self.weights)                 # Gradients of the weights at each layer
        gb = [None] * len(self.weights)                 # Gradients of the biases at each layer
        # Step through network layers backwards
        for i in reversed(range(len(self.weights))):
            gW[i] = activations[i].T @ delta            # Weight gradients = Transposed output of previous layer multiplied by gradients of errors at this layer 
            gb[i] = delta.sum(axis=0, keepdims=True)    # Bias gradients are the sum of each column in the delta matrix, gives one bias gradient per neuron
            if i > 0:
                # Update derivative for next layer
                delta = (delta @ self.weights[i].T) * (1.0 - activations[i] ** 2)
        return gW + gb

    # Applies Adam optimisation to update all weights and biases using adaptive learning rate and momentum
    def adam_step(self, gradients, learning_rate, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1                             # Tracks number of updates, used in bias correction
        params = self.weights + self.biases     # Combined parameters so they can be updated using the same loop
        for k in range(len(params)):
            p, g = params[k], gradients[k]
            # Update moving averages
            self.m[k] = b1 * self.m[k] + (1 - b1) * g           # First moment - Moving average of gradients, exponentially weighted using beta1(b1) hyperparameter
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g ** 2)    # Second moment - Moving average of squared gradients, exponentially weighted using beta2(b2) hyperparameter
            # Bias correction - Adjusts both moment values to compensate for initial moment values being 0
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            # Update parameter using adaptive learning rate
            p -= learning_rate * mh / (np.sqrt(vh) + eps)


# Check that backwards() function produces correct gradients by calculating them in a different way and comparing
def gradient_check(net, X, Y, n_checks=8, h=1e-5):
    activations = net.forward(X)
    gradients = net.backward(activations, Y)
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
        ana = gradients[k][idx]
        bottom = abs(num) + abs(ana)
        if bottom < 1e-8:
            bottom = 1e-8
        err = abs(num - ana) / bottom
        if err > worst:
            worst = err

    if worst < 1e-4:
        label = "OK"
    else:
        label = "CHECK BACKPROP"
    print(f"Gradient check: max relative error = {worst:.2e} "
          f"({label})")


# ---- Training & Testing -------------------------------------------------------
# Function to train a model
def train(nn, data, epochs, batch_size):
    train_hist = []
    val_hist = []
    t0 = time.time()        # Record start time of training

    for epoch in range(1, epochs + 1):
        order = np.random.permutation(len(data["training_inputs"]))                     # Random permutation of indexes for the training data
        for s in range(0, len(order), batch_size):
            batch_i = order[s:s + batch_size]                                           # List of indexes selected for the current batch
            # Calculate the activation history at every layer for each input in batch
            activations = nn.forward(data["training_inputs"][batch_i])
            # Calculate gradients of weights and biases for activations at each layer
            gradients = nn.backward(activations, data["training_outputs"][batch_i])
            # Update weights and biases using Adam optimisation
            nn.adam_step(gradients, NN_settings["learning_rate"])
        # Keep a history of loss from training and validation data for every epoch, used to plot over/underfitting
        train_hist.append(nn.loss(data["training_inputs"], data["training_outputs"]))
        val_hist.append(nn.loss(data["validation_inputs"], data["validation_outputs"]))
        # Print every x epoch
        print_every = max(1, epochs // 10)
        if epoch % print_every == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}: "
                f"train MSE={train_hist[-1]:.5f}  "
                f"val MSE={val_hist[-1]:.5f}"
                )
    scratch_time = time.time() - t0         # Time it took to train the model
    return scratch_time, train_hist, val_hist

# Measures loss of a trained model for the unseen testing data
def test_model(nn, data):
    test_loss = nn.loss(data["testing_inputs"], data["testing_outputs"])
    return test_loss

## Runs predictions using validation data, denormalises them. Calculates MAE. Not sure wwhere to put or when to use.
# pred_norm = net.predict(x_val)
# pred = denorm(pred_norm)
# total_err = 0.0
# count = 0
# for i in range(len(y_val)):
#     for j in range(n_out):
#         total_err = total_err + abs(pred[i, j] - y_val[i, j])
#         count = count + 1
# mean_abs_error = total_err / count
# print(f"From-scratch NN: val MAE = {mean_abs_error:.4f} rad ({math.degrees(mean_abs_error):.2f} deg), "
#       f"train time {scratch_time:.1f}s")

# ---- Save model -----------------------------------------
# Function to save the model parameters and values for reconstruction and write it to a file
def save_model(nn, data):
    save_dict = {}
    # Save each set of weights and biases, labelled with the layer
    for i, w in enumerate(nn.weights):
        save_dict["weight_" + i] = w
    for i, b in enumerate(nn.biases):
        save_dict["bias_" + i] = b
    # Network layer values saved for model reconstruction
    save_dict["n_layers"] = len(NN_settings["layer_sizes"])
    save_dict["layer_sizes"] = NN_settings["layer_sizes"]
    # Values for Normalisation of inputs and De-normalisation of outputs
    save_dict["joint_1_mean"] = data["norm_dict"]["joint_1_mean"]
    save_dict["joint_1_std"] = data["norm_dict"]["joint_1_std"]
    save_dict["joint_2_mean"] = data["norm_dict"]["joint_2_mean"]
    save_dict["joint_2_std"] = data["norm_dict"]["joint_2_std"]
    save_dict["joint_3_mean"] = data["norm_dict"]["joint_3_mean"]
    save_dict["joint_3_std"] = data["norm_dict"]["joint_3_std"]
    # Save model to a file
    filename = "spider_nn_model.npz"
    np.savez(filename, **save_dict)
    print(f"Model saved to {filename}")


# total_err = 0.0
# count = 0
# for k in range(n_vectors):
#     for j in range(24):
#         total_err = total_err + abs(nn_gait[k, j] - best_gait[k][j])
#         count = count + 1
# gait_mae = total_err / count
# print(f"NN gait vs GA gait over {n_vectors} vectors: MAE = {gait_mae:.4f} rad. Saved nn_gait.csv")

# ---- Comparison with PyTorch -------------------------------------------------
# Testing function - Trains model with same data using PyTorch
def compare_pytorch(data):
    torch_val_mae = None
    torch_hist = None

    try:
        import torch
        torch.manual_seed(NN_settings["state"])
        # Create NN using PyTorch
        layers = []
        for layer in NN_settings["layer_sizes"]:
            layers.append(torch.nn.Linear(layer, layer + 1))
            layers.append(torch.nn.ReLU())
        network = torch.nn.Sequential(*layers)
        # Optimisation method
        optimisation = torch.optim.Adam(network.parameters(), lr=NN_settings["learning_rate"])
        # Training and validation data in PyTorch usable format
        xt = torch.tensor(data["training_inputs"], dtype=torch.float32)
        yt = torch.tensor(data["training_outputs"], dtype=torch.float32)
        xv = torch.tensor(data["validation_inputs"], dtype=torch.float32)
        yv = torch.tensor(data["validation_outputs"], dtype=torch.float32)
        torch_hist = []
        t0 = time.time()    # Record time at start of training
        # Train using same number of epochs as other model
        for epoch in range(NN_settings["epochs"]):
            order = torch.randperm(len(xt))
            batch_size = NN_settings["batch"]
            # Run training in batches
            for s in range(0, len(order), batch_size):
                batch_i = order[s:s + batch_size]
                optimisation.zero_grad()
                loss = torch.nn.functional.mse_loss(network(xt[batch_i]), yt[batch_i])
                loss.backward()
                optimisation.step()
            # Loss of network in current epoch for the validation data
            with torch.no_grad():
                val_loss = torch.nn.functional.mse_loss(network(xv), yv)
                torch_hist.append(float(val_loss))
        torch_time = time.time() - t0   # Time it took to train the model
        with torch.no_grad():
            torch_pred = denormalise(network(xv).numpy())
        torch_val_mae = float(np.mean(np.abs(torch_pred - data["validation_outputs"])))

        return torch_time, torch_val_mae
    except ImportError:
        print("PyTorch not installed in Webots' Python - skipping library comparison")

# ---- Plots ---------------------------------------------------------------------
# Define the function; nn, data, torch_hist, and output_dir have defaults so minimal arguments still work
def plots(train_hist, val_hist, nn=None, data=None, torch_hist=None, output_dir="outputs"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(output_dir, exist_ok=True)

        leg_order = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"]
        joints = ["hip_joint", "thigh_joint", "knee_joint"]

        # Create x-axis values starting at epoch 1 up to the total number of recorded epochs
        epochs_axis = range(1, len(train_hist) + 1)
        # Open a new figure with width 8 inches and height 5 inches
        plt.figure(figsize=(8, 5))
        # Plot training MSE over epochs on a logarithmic y-axis
        plt.semilogy(epochs_axis, train_hist, label="Training Loss (MSE)")
        # Plot validation MSE over epochs on the same log-scaled y-axis to compare generalisation
        plt.semilogy(epochs_axis, val_hist, label="Validation Loss (MSE)")

        # Only plot PyTorch validation history if it was provided and non-empty
        if torch_hist:
            # Plot PyTorch validation loss as a dashed line for comparison
            plt.semilogy(range(1, len(torch_hist) + 1), torch_hist, "--", label="Validation Loss (PyTorch)")

        # Check that validation history has at least one value before finding its minimum
        if len(val_hist) > 0:
            # Find the index of lowest validation loss and add 1 since epochs are 1-indexed
            best_epoch = int(np.argmin(val_hist)) + 1
            # Get the lowest validation loss value itself
            best_val = min(val_hist)
            # Draw a vertical dotted grey line at the epoch with minimum validation loss
            plt.axvline(best_epoch, color="grey", linestyle=":", linewidth=1)
            # Plot a marker dot at (best_epoch, best_val) above other plot elements (zorder=5)
            plt.scatter([best_epoch], [best_val], zorder=5, label=f"Min Val Loss (ep {best_epoch})")

        # Label the horizontal axis
        plt.xlabel("Epoch")
        # Label the vertical axis, noting the log scale
        plt.ylabel("MSE Loss (log scale)")
        # Set the main title of the overfitting/underfitting chart
        plt.title("Overfitting / Underfitting Check: Train vs. Validation Loss")
        # Turn on major and minor grid lines with dashed styling and semi-transparency
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        # Display the legend box on the figure
        plt.legend()
        # Adjust spacing automatically so labels and titles aren't clipped
        plt.tight_layout()
        # Save the figure inside output_dir at 150 DPI
        print(os.path.abspath("outputs"))
        plt.savefig(os.path.join(output_dir, "nn_overfit_underfit.png"), dpi=150)
        # Close the figure to free memory
        plt.close()

        # Only build the prediction subplots if both the network and dataset dictionary are supplied
        if nn is not None and data is not None:
            # Extract validation input features from the data dictionary
            x_val = data["validation_inputs"]
            # Extract validation target joint angles from the data dictionary
            y_val = data["validation_outputs"]
            # Run validation inputs through the NN and denormalise back to radians
            pred_val = denormalise(nn.predict(x_val))

            # Cap plotted validation samples at 200 so the chart stays readable
            n_samples = min(len(y_val), 200)
            # Create sample indices 0, 1, ..., n_samples - 1 for the x-axis
            sample_idx = np.arange(n_samples)

            # Create a 2x2 grid of subplots with figure size 9x6 inches
            fig, axs = plt.subplots(2, 2, figsize=(9, 6))
            # Flatten the 2x2 array of axes into a 1D list of 4 subplots for easy indexing
            axes = axs.flatten()
            # Pick four joint column indices (0..23) to inspect across validation samples
            joints_to_plot = [1, 7, 13, 22]

            # Loop over the 4 subplots
            for k in range(4):
                # Select the k-th subplot axis
                ax = axes[k]
                # Select the j-th joint column index
                j = joints_to_plot[k]
                # Plot ground-truth target angles as small circle markers
                ax.plot(sample_idx, y_val[:n_samples, j], "o", ms=3, label="Target")
                # Plot NN predicted angles as a solid line
                ax.plot(sample_idx, pred_val[:n_samples, j], "-", label="NN Prediction")
                # Name the subplot using the leg (j // 3) and joint type (j % 3)
                ax.set_title(f"{leg_order[j // 3]} {joints[j % 3]}")
                # Label the subplot x-axis
                ax.set_xlabel("Validation Sample Index")
                # Label the subplot y-axis in radians
                ax.set_ylabel("Angle (rad)")

            # Add a legend to the top-left subplot
            axs[0, 0].legend()
            # Adjust subplot padding so titles and axis labels don't overlap
            fig.tight_layout()
            # Save the predictions grid inside output_dir at 150 DPI
            fig.savefig(os.path.join(output_dir, "nn_predictions.png"), dpi=150)
            # Close the multi-panel figure to free memory
            plt.close(fig)

        # Confirm where the generated plot files were written
        print(f"Saved plots to '{output_dir}/'")
    # Handle the case where matplotlib is not installed
    except ImportError:
        # Inform the user that plotting was skipped
        print("matplotlib not available - plot train_hist / val_hist separately")

# Predicts a gait of size x from one starting input. Uses prediction in the next input to recursively predict a gait
def predict_gait(nn, starting_gate, gait_size):
    final_gait = [starting_gate]    # Final gait starts with initial gait input
    input_gait = starting_gate      # Starting value for input gait

    while len(final_gait) != gait_size:
        prediction = nn.predict(input_gait)         # Prediction
        final_gait.append(prediction)               # Add prediction to final gait
        input_gait = input_gait[1:] + prediction    # Add prediction to input for next nprediction

    # Output predicted gait to a text file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") 
    filename = f"predicted_gait_{timestamp}.txt"
    filepath = os.path.join("nn_outputs", filename)
    with open(filepath, "w") as f:
        f.write(f"{final_gait}")
    print(f"Saved predicted gait to {filepath}")

# ---- Compare in simulation ---------------------------------------------------
## Needs to be in seperate py file or we combine GA and NN files
## Remove "test" setting when code is moved
# if nn_test:
#     print("\nSimulation test (same fitness function):")
#     print(f"  GA gait : fitness = {evaluate_gait(best_gait):.3f}")
#     print(f"  NN gait : fitness = {evaluate_gait(nn_gait.tolist()):.3f}")


def main():
    nn = MLP(NN_settings["layer_sizes"])     # Neural network object
    data = data()                           # Data dictionary

    # Testing functions, can be toggled in NN_settings
    if NN_settings["gradient"]:
        gradient_check(nn, data["training_inputs"][:16], data["training_outputs"][:16])
    if NN_settings["pytorch"]:
        train_time, val_mae = compare_pytorch(data)
        print(f"Time to train using PyTorch: {train_time}. Validation data MAE: {val_mae}")

    # Train model
    train_time, train_hist, val_hist = train(nn, data, NN_settings["epochs"], NN_settings["batch"])
    print(f"Training complete. Time taken:{train_time}") # Include MAE?

    # Output over/underfitting plots to png in outputs folder
    plots(train_hist, val_hist)

    # Output trained parameters to text file in outputs folder
    save_model(nn, data)

    # Test trained model using testing data
    test_loss = test_model(nn, data)
    print(f"Trained model tested. Loss on testing data: {test_loss}")

    # Use a trained model to output a 300 step gait using a single input. Outputs predicted gait to a text file.
    predict_gait(nn, data["testing_inputs"][0], 300)

if __name__ == "__main__":
    main()

