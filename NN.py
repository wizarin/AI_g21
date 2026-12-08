np.random.seed(state) # the random seed the NN simulation is run at

# ========================= NN SETTINGS (Part 2, all tunable) =========================
# (LEARNING STYLE, ADAM + XAVIER ETC)
# (WHY THAT NUMBER OF HIDDEN LAYERS)
nn_hidden = [64, 64] # the hidden layer sizes
nn_learning = 0.005 # Adam optimised learning rate
nn_epochs = 1000 # the number of epochs
nn_batch = 32 # the number of sample per training batch
nn_samples = 240 # phases sampled over one stride
nn_valid_fraction = 0.2 # the percentage of data saved for validation
nn_gradient = True # a check of numerical gradient according to the backpropagation
nn_compare_pytorch = True # compare against PyTorch
nn_test = True # comapre GA and NN fitnesses in simulation

# ========================= PART 2: NEURAL NETWORK =========================
print("\n===== PART 2: Neural Network =====")

# ---- Data ------------------------------------------------------------------
def gait_at_phase(g, phi):
    vector = []
    for leg_i in range(8):
        for joint_i in range(3):
            gene_base = (leg_i * 3 + joint_i) * 3
            angle = g[gene_base] + g[gene_base + 1] * math.sin(2 * math.pi * phi + g[gene_base + 2])
            low, high = joint_bounds(leg_i, joint_i)

            if angle < low:
                angle = low
            elif angle > high:
                angle = high
                
            vector.append(angle)
    return vector
    
print()

def phase_features(phi):
    phi = np.asarray(phi, dtype=float).flatten()
    n = len(phi)
    out = np.zeros((n, 4))
    for i in range(n):
        p = phi[i] * 2 * np.pi
        out[i, 0] = np.sin(p)
        out[i, 1] = np.cos(p)
        out[i, 2] = np.sin(2 * p)
        out[i, 3] = np.cos(2 * p)
    return out

n_in = 4
n_out = 24
phis = np.random.permutation(np.linspace(0, 1, nn_samples, endpoint=False))
x_all = phase_features(phis)
y_list = []
for p in phis:
    y_list.append(gait_at_phase(best_g, p))
y_all = np.array(y_list)
n_val = int(nn_valid_fraction * nn_samples)
x_val = x_all[:n_val]
y_val = y_all[:n_val]
x_tr = x_all[n_val:]
y_tr = y_all[n_val:]
y_mean = y_tr.mean(axis=0)
y_std = y_tr.std(axis=0)
for j in range(len(y_std)):
    if y_std[j] < 0.05:
        y_std[j] = 0.05
yn_tr = np.zeros_like(y_tr)
for i in range(len(y_tr)):
    for j in range(n_out):
        yn_tr[i, j] = (y_tr[i, j] - y_mean[j]) / y_std[j]
yn_val = np.zeros_like(y_val)
for i in range(len(y_val)):
    for j in range(n_out):
        yn_val[i, j] = (y_val[i, j] - y_mean[j]) / y_std[j]
print(f"Data: {len(x_tr)} train / {len(x_val)} validation samples (held-out phases)")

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
gait_phi = np.zeros(n_vectors)
for k in range(n_vectors):
    gait_phi[k] = (cycles_best * k / n_vectors) % 1.0
pred_norm = net.predict(phase_features(gait_phi))
nn_gait = denorm(pred_norm)
for k in range(n_vectors):
    for j in range(24):
        lo, hi = joint_bounds(j // 3, j % 3)
        if nn_gait[k, j] < lo:
            nn_gait[k, j] = lo
        elif nn_gait[k, j] > hi:
            nn_gait[k, j] = hi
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
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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

    sort_idx = np.argsort(phis[:n_val])
    val_phis_sorted = phis[:n_val][sort_idx]
    pred_val = denorm(net.predict(x_val))

    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    axes = axs.flatten()
    joints_to_plot = [1, 7, 13, 22]    

    for k in range(4):
        ax = axes[k]
        j = joints_to_plot[k]
        ax.plot(val_phis_sorted, y_val[sort_idx, j], "o", ms=3, label="target (GA)")
        ax.plot(val_phis_sorted, pred_val[sort_idx, j], "-", label="NN")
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

print()

# ---- Compare in simulation ---------------------------------------------------
if nn_test:
    print("\nSimulation test (same fitness function):")
    print(f"  GA gait : fitness = {evaluate_gait(best_gait):.3f}")
    print(f"  NN gait : fitness = {evaluate_gait(nn_gait.tolist()):.3f}")
