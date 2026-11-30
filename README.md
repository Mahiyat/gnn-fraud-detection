# Explainable Temporal Graph Neural Network Framework for Transaction Fraud Detection

This repository contains the code for the research project "Explainable Temporal Graph Neural Network Framework for Transaction Fraud Detection". The project models timestamped transactions as heterogeneous temporal graph snapshots and proposes HAN-SAGE-LSTM, an inductive and explainable Graph Neural Network (GNN) for transaction fraud detection. HAN-SAGE-LSTM is evaluated against static and temporal GNN baselines on the PaySim and BankSim datasets.

## Project Structure

The project is organized into Jupyter Notebooks, grouped by task:

- **`han-sage-lstm/`**: the proposed model.
    - `[dataset]_han_sage_lstm.ipynb`: builds the graph snapshots (hourly for PaySim, daily for BankSim), then trains and evaluates HAN-SAGE-LSTM. HAN-SAGE-LSTM combines heterogeneous graph attention (HANConv), GraphSAGE (SAGEConv) and a heterogeneous graph convolutional LSTM (HeteroGCLSTM) with a per-account memory.
    - `snapshot_visualization.ipynb`: draws a sample graph snapshot of each dataset.

- **`baselines/`**: baseline models, named `[dataset]_[model].ipynb` (e.g., `paysim_gat.ipynb`).
    - Static: `GCN`, `GAT`, `HGT`.
    - Temporal: `GCN-LSTM`, `EvolveGCN-O`, `TGN`.

- **`ablations/`**: ablation studies of HAN-SAGE-LSTM.
    - `[dataset]_architecture_ablation*.ipynb`: removes one component at a time.
    - `[dataset]_loss_ablation*.ipynb`: replaces the adaptive dynamic focal loss with other losses.

- **`explainability/`**: interpretability of HAN-SAGE-LSTM decisions.
    - `[dataset]_explainability.ipynb`: transaction-level explanations and case studies on the test period.
    - `explainability_figures.ipynb`: feature, connection and history figures for one transaction per dataset.

## Datasets

- PaySim: [`ealaxi/paysim1`](https://www.kaggle.com/datasets/ealaxi/paysim1)
- BankSim: [`ealaxi/banksim1`](https://www.kaggle.com/datasets/ealaxi/banksim1)

## Installation

To run the notebooks, you need to install the required Python packages. You can install them using pip:

```bash
pip install torch torch-geometric torch-geometric-temporal pandas numpy scikit-learn matplotlib seaborn plotly networkx tqdm datasets
```

*Note: Ensure you have a compatible version of PyTorch installed for your system (CPU or CUDA). Each notebook also installs the packages it needs in its first cell.*

## Usage

1.  Clone this repository.
2.  Navigate to the project directory.
3.  Launch Jupyter Notebook or JupyterLab:
    ```bash
    jupyter notebook
    ```
4.  Open and run the desired notebook (e.g., `baselines/paysim_gat.ipynb`) to reproduce the experiments or view the analysis.

### Run order

The notebooks were run on Kaggle and read their inputs from `/kaggle/input/`. Some notebooks use the output of others, so run them in this order:

1.  Run `han-sage-lstm/[dataset]_han_sage_lstm.ipynb` with the dataset attached. It writes the graph snapshots and the trained model.
2.  Attach its output to the notebooks that need it (the temporal baselines, the ablations, the explainability notebooks and `snapshot_visualization.ipynb`). The **Input** line at the top of each notebook lists what it needs.
3.  The static baselines (GCN, GAT, HGT) only need the dataset.
4.  Run `explainability/explainability_figures.ipynb` last, with the output of both explainability notebooks attached.

## Performance Comparison

The following tables summarize the test-set performance of the models on the PaySim and BankSim datasets (best values in bold).

### Table 1: Model comparison on PaySim

| Model | Accuracy | Precision | Recall | F1-Score | MCC | AUC-ROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HAN-SAGE-LSTM | **0.9994** | 0.9918 | **0.9633** | **0.9773** | **0.9771** | 0.9963 |
| GCN | 0.9930 | 0.8776 | 0.5783 | 0.6972 | 0.7093 | 0.9553 |
| GAT | 0.9960 | **0.9956** | 0.7149 | 0.8322 | 0.8419 | 0.9958 |
| HGT | 0.9972 | 0.9363 | 0.8570 | 0.8949 | 0.8944 | **0.9993** |
| GCN-LSTM | 0.9944 | 0.8950 | 0.6805 | 0.7731 | 0.7778 | 0.9602 |
| EvolveGCN-O | 0.9926 | 0.8678 | 0.5559 | 0.6777 | 0.6913 | 0.8032 |
| TGN | 0.9910 | 0.8963 | 0.4073 | 0.5601 | 0.6009 | 0.9376 |

### Table 2: Model comparison on BankSim

| Model | Accuracy | Precision | Recall | F1-Score | MCC | AUC-ROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HAN-SAGE-LSTM | 0.9981 | 0.9195 | 0.9071 | 0.9133 | 0.9123 | **0.9996** |
| GCN | 0.9962 | 0.8487 | 0.7866 | 0.8165 | 0.8152 | 0.9967 |
| GAT | 0.9969 | 0.8614 | 0.8491 | 0.8552 | 0.8537 | 0.9925 |
| HGT | 0.9966 | 0.8780 | 0.7902 | 0.8318 | 0.8312 | 0.9986 |
| GCN-LSTM | **0.9983** | 0.9259 | **0.9152** | **0.9205** | **0.9197** | 0.9991 |
| EvolveGCN-O | 0.9934 | 0.7105 | 0.6509 | 0.6794 | 0.6767 | 0.9890 |
| TGN | 0.9978 | **0.9278** | 0.8607 | 0.8930 | 0.8925 | 0.9992 |

### Table 3: Architecture ablation of HAN-SAGE-LSTM (F1-Score)

| Variant | PaySim | BankSim |
| :--- | :--- | :--- |
| HAN-SAGE-LSTM (full) | 0.9773 | **0.9133** |
| Without HANConv | **0.9785** | 0.7769 |
| Without GraphSAGE | 0.3796 | 0.5707 |
| Without HeteroGCLSTM | 0.9702 | 0.8965 |
| HeteroGCLSTM only | 0.2952 | 0.7556 |

### Table 4: Loss ablation of HAN-SAGE-LSTM (F1-Score)

| Loss | PaySim | BankSim |
| :--- | :--- | :--- |
| Focal + weighted BCE, per snapshot (original) | **0.9773** | 0.9133 |
| Weighted BCE only | 0.9772 | 0.9057 |
| Focal term only | 0.9494 | 0.8890 |
| Without positive-class weight | 0.9343 | 0.8244 |
| Parameters over training period | 0.9023 | 0.9135 |
| Standard focal (α = 0.25, γ = 2) | 0.7921 | **0.9146** |
| Plain BCE | 0.9042 | 0.8889 |
