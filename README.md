# project2-visualization 
Visualisation of classifier decision boundaries and probability fields on the Iris dataset using Matplotlib and scikit-learn.

## Project Structure
```bash
project2-visualization-student/
├── data/
│   ├── learning_history.csv    # Training log: epoch, train & validation accuracy
│   └── learning_states.npz     # Saved weights and bias snapshots for gradient descent
├── outputs/                    # All generated figures
│   ├── logistic_regions.png
│   ├── logistic_probabilities.png
│   ├── forest_regions.png
│   ├── forest_probabilities.png
│   ├── boundary_3d.png
│   ├── probability_3d.png
│   ├── epoch_0.png
│   ├── epoch_15.png
│   └── epoch_30.png
├── task-sources/               # Auxiliary source files
├── main.py                     # Load Iris dataset, fit models, run Task1~3 plotting
├── tasks.py                    # Core plotting functions for Task1,2,3 + draw_frame for Task4
├── task4_run.py                # Task4 extension: load saved W & b, plot training snapshots
├── requirements.txt            # Python dependencies
└── README.md
```

## Dependencies
Install packages:
```bash
pip install -r requirements.txt
```
## Reproduce all results

1. Run Task1, Task2, Task3
```basg
python main.py
```
2.Run Task4 extension to generate gradient descent snapshots:
```
python task4_run.py
```
All output images will be saved automatically in the `outputs/` folder.

## Task Summary

- Task 1: 2D decision regions and class probability heatmaps for logistic regression and random forest
- Task 2: 3D linear decision plane for binary classification
- Task 3: 3D probability field scatter plot
- Task 4 Extension: Visualise the evolution of decision boundaries during gradient descent. Pre-trained weight and bias snapshots are loaded, **no retraining required**. Plots show the boundary change at epoch 0, 15, 30 with validation accuracy.
