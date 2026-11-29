# task4_run.py Final version
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tasks import draw_frame


def generate_task4_output():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    data_npz = np.load("data/learning_states.npz")
    weights_all = data_npz["weights"]
    biases_all = data_npz["biases"]

    # CSV header: epoch, train_accuracy, val_accuracy
    raw = np.genfromtxt("data/learning_history.csv", delimiter=",", skip_header=1)
    epoch_arr = raw[:, 0]
    val_acc_arr = raw[:, 2]

    xx, yy = np.meshgrid(np.linspace(-2.5, 2.5, 100),
                         np.linspace(-2.5, 2.5, 100))
    grid_tuple = (xx, yy)
    grid_shape = xx.shape

    selected_epochs = [0,15,30]

    for target_ep in selected_epochs:
        idx = int(np.where(epoch_arr == target_ep)[0][0])
        w = weights_all[idx, :2, 0]
        b = biases_all[idx, 0]
        acc_val = val_acc_arr[idx]

        state_dict = {
            "weights": w,
            "bias": b,
            "epoch": target_ep,
            "acc": acc_val
        }

        fig, ax = plt.subplots(figsize=(5, 4.5))
        draw_frame(ax, state_dict, grid_tuple, grid_shape, X=None, y=None)
        save_path = out_dir / f"epoch_{target_ep}.png"
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"Saved: {save_path}")

    print("\n✅ Task‑4 outputs: epoch_0.png, epoch_15.png, epoch_300.png generated in outputs/")


if __name__ == "__main__":
    generate_task4_output()
