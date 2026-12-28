from plot_results import plot_flowchart, plot_results
from prepare_data import prepare_data
from train_knn import run_experiments


def main():
    beats = prepare_data()
    results, tuning, distributions, matrices = run_experiments(beats)
    plot_results(beats, results, tuning, distributions, matrices)
    plot_flowchart()


if __name__ == "__main__":
    main()