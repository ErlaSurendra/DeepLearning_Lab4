
import os
import time
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------
# User experiment config
# ------------------------
hidden_units_list = [128, 256]
num_layers_list = [1, 2]
trials = 3

# General hyperparams
SEED = 0
BATCH_SIZE = 128
NUM_CLASSES = 10
EPOCHS = 5
LEARNING_RATE = 1e-3

OUTPUT_DIR = "experiment_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------
# Reproducibility
# ------------------------
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# ------------------------
# Data loading
# ------------------------
def prepare_dataset(X, y, batch_size=BATCH_SIZE, shuffle=True):
    X = X.astype(np.float32)
    if X.ndim == 3:
        X = X[..., None]
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(10000, seed=SEED)
    ds = ds.batch(batch_size).cache().prefetch(tf.data.AUTOTUNE)
    return ds

def get_data():
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
    X_train, X_test = X_train / 255.0, X_test / 255.0
    return prepare_dataset(X_train, y_train), prepare_dataset(X_test, y_test, shuffle=False)

# ------------------------
# Custom RNN cells
# ------------------------
class BasicGRUCell(tf.Module):
    def __init__(self, input_dim, hidden_dim, name=None):
        super().__init__(name=name)
        init = tf.keras.initializers.GlorotUniform(seed=SEED)
        self.Wz_x, self.Wz_h = tf.Variable(init([input_dim, hidden_dim])), tf.Variable(init([hidden_dim, hidden_dim]))
        self.bz = tf.Variable(tf.zeros([hidden_dim]))
        self.Wr_x, self.Wr_h = tf.Variable(init([input_dim, hidden_dim])), tf.Variable(init([hidden_dim, hidden_dim]))
        self.br = tf.Variable(tf.zeros([hidden_dim]))
        self.Ws_x, self.Ws_h = tf.Variable(init([input_dim, hidden_dim])), tf.Variable(init([hidden_dim, hidden_dim]))
        self.bs = tf.Variable(tf.zeros([hidden_dim]))

    def __call__(self, h_prev, x):
        z = tf.sigmoid(x @ self.Wz_x + h_prev @ self.Wz_h + self.bz)
        r = tf.sigmoid(x @ self.Wr_x + h_prev @ self.Wr_h + self.br)
        h_hat = tf.tanh(x @ self.Ws_x + (r * h_prev) @ self.Ws_h + self.bs)
        return (1 - z) * h_prev + z * h_hat

    def variables(self):
        return [self.Wz_x, self.Wz_h, self.bz,
                self.Wr_x, self.Wr_h, self.br,
                self.Ws_x, self.Ws_h, self.bs]

class BasicMGUCell(tf.Module):
    def __init__(self, input_dim, hidden_dim, name=None):
        super().__init__(name=name)
        init = tf.keras.initializers.GlorotUniform(seed=SEED)
        self.Wf_x, self.Wf_h = tf.Variable(init([input_dim, hidden_dim])), tf.Variable(init([hidden_dim, hidden_dim]))
        self.bf = tf.Variable(tf.zeros([hidden_dim]))
        self.Ws_x, self.Ws_h = tf.Variable(init([input_dim, hidden_dim])), tf.Variable(init([hidden_dim, hidden_dim]))
        self.bs = tf.Variable(tf.zeros([hidden_dim]))

    def __call__(self, h_prev, x):
        f = tf.sigmoid(x @ self.Wf_x + h_prev @ self.Wf_h + self.bf)
        h_hat = tf.tanh(x @ self.Ws_x + (f * h_prev) @ self.Ws_h + self.bs)
        return (1 - f) * h_prev + f * h_hat

    def variables(self):
        return [self.Wf_x, self.Wf_h, self.bf,
                self.Ws_x, self.Ws_h, self.bs]

# ------------------------
# RNN Classifier
# ------------------------
class RNNClassifier(tf.Module):
    def __init__(self, cell_class, input_dim, hidden_units, num_layers, num_classes):
        super().__init__()
        self.cells = [cell_class(input_dim if i==0 else hidden_units, hidden_units) for i in range(num_layers)]
        init = tf.keras.initializers.GlorotUniform(seed=SEED)
        self.Wo = tf.Variable(init([hidden_units, num_classes]))
        self.bo = tf.Variable(tf.zeros([num_classes]))
        self.hidden_units, self.num_layers = hidden_units, num_layers

    def variables(self):
        vars_ = []
        for c in self.cells: vars_.extend(c.variables())
        vars_.extend([self.Wo, self.bo])
        return vars_

    def __call__(self, inputs, training=False):
        B, T = tf.shape(inputs)[0], tf.shape(inputs)[1]
        h_states = [tf.zeros([B, self.hidden_units], dtype=tf.float32) for _ in range(self.num_layers)]
        for t in range(T):
            x_t = inputs[:, t, :]
            for li, cell in enumerate(self.cells):
                inp = x_t if li==0 else h_states[li-1]
                h_states[li] = cell(h_states[li], inp)
        return tf.matmul(h_states[-1], self.Wo) + self.bo

# ------------------------
# Training & evaluation
# ------------------------
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def train_one_epoch(model, optimizer, train_ds):
    loss_m, acc_m = tf.keras.metrics.Mean(), tf.keras.metrics.SparseCategoricalAccuracy()
    model_vars = model.variables()
    for Xb, yb in train_ds:
        B = tf.shape(Xb)[0]
        X = tf.reshape(Xb, [B, Xb.shape[1], -1])
        with tf.GradientTape() as tape:
            logits = model(X, training=True)
            loss = loss_fn(yb, logits)
        grads = tape.gradient(loss, model_vars)
        optimizer.apply_gradients(zip(grads, model_vars))
        loss_m.update_state(loss)
        acc_m.update_state(yb, logits)
    return float(loss_m.result()), float(acc_m.result())

def evaluate(model, test_ds):
    loss_m, acc_m = tf.keras.metrics.Mean(), tf.keras.metrics.SparseCategoricalAccuracy()
    for Xb, yb in test_ds:
        B = tf.shape(Xb)[0]
        X = tf.reshape(Xb, [B, Xb.shape[1], -1])
        logits = model(X, training=False)
        loss_m.update_state(loss_fn(yb, logits))
        acc_m.update_state(yb, logits)
    return float(loss_m.result()), float(acc_m.result())

# ------------------------
# Run single configuration
# ------------------------
def run_config(cell_type, hidden_units, num_layers, trials, train_ds, test_ds):
    histories = []
    for t in range(trials):
        set_global_seed(SEED + t)
        print(f"  Trial {t+1}/{trials} - {cell_type} HU={hidden_units} NL={num_layers}")
        for xb, _ in train_ds.take(1):
            in_dim = int(xb.shape[2]) * int(xb.shape[3]) if xb.ndim==4 else int(xb.shape[2])
        Cell = BasicGRUCell if cell_type=="GRU" else BasicMGUCell
        model = RNNClassifier(Cell, in_dim, hidden_units, num_layers, NUM_CLASSES)
        optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
        history = {"train_acc":[],"test_acc":[],"train_loss":[],"test_loss":[]}
        for e in range(EPOCHS):
            tr_loss, tr_acc = train_one_epoch(model, optimizer, train_ds)
            te_loss, te_acc = evaluate(model, test_ds)
            history["train_acc"].append(tr_acc)
            history["test_acc"].append(te_acc)
            history["train_loss"].append(tr_loss)
            history["test_loss"].append(te_loss)
            print(f"    Epoch {e+1}/{EPOCHS}  train_acc={tr_acc:.4f}  test_acc={te_acc:.4f}")
        histories.append(history)
    return histories

# ------------------------
# Aggregation & plotting
# ------------------------
def aggregate_histories(hist_list):
    train_acc = np.array([h["train_acc"] for h in hist_list])
    test_acc  = np.array([h["test_acc"]  for h in hist_list])
    train_loss = np.array([h["train_loss"] for h in hist_list])
    test_loss  = np.array([h["test_loss"] for h in hist_list])
    return {
        "train_acc_mean": train_acc.mean(0),
        "train_acc_std": train_acc.std(0),
        "test_acc_mean": test_acc.mean(0),
        "test_acc_std": test_acc.std(0),
        "train_loss_mean": train_loss.mean(0),
        "test_loss_mean": test_loss.mean(0)
    }

def plot_mean_curves(agg, title, save_path=None):
    epochs = np.arange(1, EPOCHS+1)
    plt.figure(figsize=(6,4))
    plt.plot(epochs, agg["train_acc_mean"], label="train acc")
    plt.fill_between(epochs,
                     agg["train_acc_mean"]-agg["train_acc_std"],
                     agg["train_acc_mean"]+agg["train_acc_std"], alpha=0.2)
    plt.plot(epochs, agg["test_acc_mean"], '--', label="test acc")
    plt.fill_between(epochs,
                     agg["test_acc_mean"]-agg["test_acc_std"],
                     agg["test_acc_mean"]+agg["test_acc_std"], alpha=0.2)
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title(title)
    plt.legend(); plt.grid(True)
    if save_path: plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()

# ------------------------
# Full grid-run
# ------------------------
def run_grid(hidden_units_list, num_layers_list, trials):
    train_ds, test_ds = get_data()
    results_rows, plot_info = [], []
    start_all = time.time()
    for model_type in ["GRU","MGU"]:
        for hu in hidden_units_list:
            for nl in num_layers_list:
                print(f"\n=== Running: {model_type} HU={hu} NL={nl} ===")
                t0 = time.time()
                histories = run_config(model_type, hu, nl, trials, train_ds, test_ds)
                agg = aggregate_histories(histories)
                png_path = os.path.join(OUTPUT_DIR, f"{model_type}_hu{hu}_nl{nl}.png")
                plot_mean_curves(agg, f"{model_type} HU={hu} NL={nl}", png_path)
                final_test_accs = [h["test_acc"][-1] for h in histories]
                mean_acc, std_acc = float(np.mean(final_test_accs)), float(np.std(final_test_accs))
                mean_err, std_err = 1-mean_acc, std_acc
                results_rows.append({"model":model_type,"hidden_units":hu,"num_layers":nl,
                                     "mean_test_acc":mean_acc,"std_test_acc":std_acc,
                                     "mean_test_error":mean_err,"std_test_error":std_err,
                                     "png":png_path})
                print(f"Completed in {time.time()-t0:.1f}s -> final test acc mean={mean_acc:.4f} std={std_acc:.4f}")
    total_time = time.time()-start_all
    print(f"\nAll experiments finished in {total_time:.1f}s.")
    df = pd.DataFrame(results_rows)
    csv_path = os.path.join(OUTPUT_DIR,"summary_results.csv")
    df.to_csv(csv_path,index=False)
    print("Summary CSV saved to:", csv_path)
    return df, plot_info

# ------------------------
# Main
# ------------------------
if __name__=="__main__":
    set_global_seed(SEED)
    df_summary, _ = run_grid(hidden_units_list, num_layers_list, trials)
    print("\n\n=== SUMMARY TABLE ===")
    print(df_summary.to_string(index=False, float_format="{:.4f}".format))
