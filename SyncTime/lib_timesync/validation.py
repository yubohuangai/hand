import matplotlib.pyplot as plt
import numpy as np


def plot_error_hist(error, save_path=None):
    mean_error = error.mean()
    max_error = error.max()

    bins = np.linspace(0, 0.03, 100)
    # plt.hist(error, bins=100)
    _error = error.copy()
    _error[_error > bins[-1]] = bins[-1]
           
    plt.hist(_error, bins=bins)
    plt.title(f"mean error: {mean_error:.4f}, max error: {max_error:.4f}")
    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()
    plt.close()
    


def plot_error_scatter(error_ls, t_base_ls, save_path=None):
    t_base_ls = t_base_ls / 60

    print(t_base_ls.shape, error_ls.shape)

    plt.figure(figsize=(10, 10))
    plt.scatter(t_base_ls, error_ls, s=2, marker='o', c='b')
    plt.scatter(t_base_ls, error_ls, s=1, marker='o', c='r')

    plt.xlabel("time (min)")
    plt.ylabel("error (s)")

    plt.xlim([t_base_ls.min(), t_base_ls.max()])

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()