"""
Main code for training General-PepMNet on HELMGPT dataset with multiple endpoints
"""

import time
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
from math import sqrt
import os
from src.general_data import GeneralGeoDataset
from src.general_process import general_train, general_test, general_predict_test
from src.general_model import general_pepmnet
from src.device import device_info


# Get device information
device_information = device_info()
print(device_information)
device = device_information.device
start_time = time.time()

# Dataset paths
DATASET = './dataset/HELM_GPT_prior/HELMGPT_prior_data_processed.csv'
os.makedirs('weights/helm_gpt_general', exist_ok=True)
os.makedirs('results/helm_gpt_general', exist_ok=True)

# Properties to predict
PROPERTIES = ['permeability', 'kras_kd', 'LogP']

# Training parameters
TRAIN_TEST_SPLIT = 0.90
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 100
RANDOM_SEED = 42

# Model architecture parameters
HIDDEN_DIM_NN_1 = 500
HIDDEN_DIM_NN_2 = 250  
HIDDEN_DIM_NN_3 = 100
HIDDEN_DIM_GAT_0 = 15
HIDDEN_DIM_FCN_1 = 100
HIDDEN_DIM_FCN_2 = 50
HIDDEN_DIM_FCN_3 = 10
DROPOUT = 0.1

# Training

for property_name in PROPERTIES:

    print(f"Training Model For: {property_name}")
    torch.cuda.empty_cache()
    
    # Dataset Initialization
    print(f"Loading dataset for {property_name}...")
    dataset = GeneralGeoDataset(
        root='',  # Processed files will be saved in {property_name}_processed/
        raw_name=DATASET,
        property_name=property_name
    )
    
    # ============================================================
    # Train/Test Split
    # ============================================================
    
    n_training = int(len(dataset) * TRAIN_TEST_SPLIT)
    n_testing = len(dataset) - n_training
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Training set: {n_training}")
    print(f"Testing set: {n_testing}")
    
    # Random split with fixed seed for reproducibility
    training_set, testing_set = torch.utils.data.random_split(
        dataset, 
        [n_training, n_testing],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    
    # Create data loaders
    train_dataloader = DataLoader(training_set, BATCH_SIZE, shuffle=True)
    test_dataloader = DataLoader(testing_set, BATCH_SIZE, shuffle=False)
    
    # Print feature dimensions
    print(f'\nNumber of NODE features: {dataset.num_features}')
    print(f'Number of EDGE features: {dataset.num_edge_features}')
    
    finish_time_preprocessing = time.time()
    time_preprocessing = (finish_time_preprocessing - start_time) / 60
    
    # ============================================================
    # Model Setup
    # ============================================================
    
    # Set seed for reproducibility
    torch.manual_seed(RANDOM_SEED)
    
    initial_dim_gcn = dataset.num_features
    edge_dim_feature = dataset.num_edge_features
    
    # Instantiate model
    model = general_pepmnet(
        initial_dim_gcn,
        edge_dim_feature,
        HIDDEN_DIM_NN_1,
        HIDDEN_DIM_NN_2,
        HIDDEN_DIM_NN_3,
        HIDDEN_DIM_GAT_0,
        HIDDEN_DIM_FCN_1,
        HIDDEN_DIM_FCN_2,
        HIDDEN_DIM_FCN_3,
        DROPOUT
    ).to(device)
    
    print(f"\nModel architecture:")
    print(f"  Input dim: {initial_dim_gcn}")
    print(f"  Edge dim: {edge_dim_feature}")
    print(f"  Hidden dims: {HIDDEN_DIM_NN_1} -> {HIDDEN_DIM_NN_2} -> {HIDDEN_DIM_NN_3}")
    print(f"  GAT dim: {HIDDEN_DIM_GAT_0}")
    print(f"  FCN dims: {HIDDEN_DIM_FCN_1} -> {HIDDEN_DIM_FCN_2} -> {HIDDEN_DIM_FCN_3}")
    
    # ============================================================
    # Optimizer Setup
    # ============================================================
    
    optimizer = optim.Adam(model.parameters(), LEARNING_RATE)
    
    train_losses = []
    test_losses = []
    best_val_loss = float('inf')
    
    start_time_training = time.time()
    
    # ============================================================
    # Training Loop
    # ============================================================
    
    print(f"\n{'='*60}")
    print(f"TRAINING - {property_name}")
    print(f"{'='*60}")
    
    for epoch in range(1, NUM_EPOCHS + 1):
        # Train for one epoch
        train_loss = general_train(
            model,
            device,
            train_dataloader,
            optimizer,
            epoch
        )
        train_losses.append(train_loss)
        
        # Test on validation set
        test_loss = general_test(
            model,
            device,
            test_dataloader,
            epoch
        )
        test_losses.append(test_loss)
        
        # Save best model
        if train_loss < best_val_loss:
            best_val_loss = train_loss
            torch.save(
                model.state_dict(),
                f"weights/helm_gpt_general/{property_name}_best_model_weights.pth"
            )
    
    finish_time_training = time.time()
    time_training = (finish_time_training - start_time_training) / 60
    
    # ============================================================
    # Evaluation - Loss Curves
    # ============================================================
    
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses, label='Training Loss', color='darkorange', linewidth=2.5) 
    plt.plot(test_losses, label='Validation Loss', color='seagreen', linewidth=2.5)  
    plt.legend(fontsize=14) 
    plt.xlabel('Epochs', fontsize=14, labelpad=10)
    plt.ylabel('Loss (MSE)', fontsize=14, labelpad=10)
    plt.title(f'Training and Validation Loss\n{property_name}', fontsize=16, pad=20)
    plt.grid(True, alpha=0.3)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.savefig(
        f'results/helm_gpt_general/{property_name}_loss_curves.png',
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()
    
    # ============================================================
    # Evaluation - Training Set
    # ============================================================
    
    weights_file = f"weights/helm_gpt_general/{property_name}_best_model_weights.pth"
    
    print(f"\nEvaluating on training set...")
    input_all_train, target_all_train, pred_all_train = general_predict_test(
        model,
        train_dataloader,
        device,
        weights_file,
        has_targets=True
    )
    
    # Save predictions
    prediction_train_set = {
        'Index': range(len(input_all_train)),
        'Target': target_all_train.cpu().numpy(),
        'Prediction': pred_all_train.cpu().numpy()
    }
    
    df = pd.DataFrame(prediction_train_set)
    df.to_excel(
        f'results/helm_gpt_general/{property_name}_training_set_prediction.xlsx',
        index=False
    )
    
    # Calculate metrics
    r2_train = r2_score(target_all_train.cpu(), pred_all_train.cpu())
    r_train, _ = pearsonr(target_all_train.cpu(), pred_all_train.cpu()) 
    mae_train = mean_absolute_error(target_all_train.cpu(), pred_all_train.cpu())
    mse_train = mean_squared_error(target_all_train.cpu(), pred_all_train.cpu())
    rmse_train = sqrt(mse_train)
    
    print(f"Training Metrics:")
    print(f"  R²: {r2_train:.4f}")
    print(f"  Pearson R: {r_train:.4f}")
    print(f"  MAE: {mae_train:.4f}")
    print(f"  RMSE: {rmse_train:.4f}")
    
    # Scatter plot - training
    plt.figure(figsize=(7, 7), dpi=300)
    plt.scatter(
        target_all_train.cpu(), 
        pred_all_train.cpu(), 
        alpha=0.3, 
        color='steelblue',
        s=30
    )
    
    # Perfect prediction line
    min_val = min(target_all_train.cpu().min(), pred_all_train.cpu().min())
    max_val = max(target_all_train.cpu().max(), pred_all_train.cpu().max())
    plt.plot(
        [min_val, max_val], 
        [min_val, max_val], 
        color='darkred', 
        ls="--", 
        alpha=0.7, 
        linewidth=2.5
    )
    
    plt.xlim([min_val, max_val])
    plt.ylim([min_val, max_val])
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.title(
        f'Training Set - {property_name}\nR² = {r2_train:.4f}, RMSE = {rmse_train:.4f}', 
        fontsize=16, 
        pad=20
    )
    plt.xlabel(f"True {property_name}", fontsize=14, labelpad=10)
    plt.ylabel(f"Predicted {property_name}", fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(
        f'results/helm_gpt_general/{property_name}_scatter_training.png',
        format="png",
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()
    
    # ============================================================
    # Evaluation - Testing Set
    # ============================================================
    
    print(f"\nEvaluating on test set...")
    input_all_test, target_all_test, pred_all_test = general_predict_test(
        model,
        test_dataloader,
        device,
        weights_file,
        has_targets=True
    )
    
    # Save predictions
    prediction_test_set = {
        'Index': range(len(input_all_test)),
        'Target': target_all_test.cpu().numpy(),
        'Prediction': pred_all_test.cpu().numpy()
    }
    
    df = pd.DataFrame(prediction_test_set)
    df.to_excel(
        f'results/helm_gpt_general/{property_name}_test_set_prediction.xlsx',
        index=False
    )
    
    # Calculate metrics
    r2_test = r2_score(target_all_test.cpu(), pred_all_test.cpu())
    r_test, _ = pearsonr(target_all_test.cpu(), pred_all_test.cpu())
    mae_test = mean_absolute_error(target_all_test.cpu(), pred_all_test.cpu())
    mse_test = mean_squared_error(target_all_test.cpu(), pred_all_test.cpu())
    rmse_test = sqrt(mse_test)
    
    print(f"Test Metrics:")
    print(f"  R²: {r2_test:.4f}")
    print(f"  Pearson R: {r_test:.4f}")
    print(f"  MAE: {mae_test:.4f}")
    print(f"  RMSE: {rmse_test:.4f}")
    
    # Scatter plot - testing
    plt.figure(figsize=(7, 7), dpi=300)
    plt.scatter(
        target_all_test.cpu(), 
        pred_all_test.cpu(), 
        alpha=0.3, 
        color='steelblue',
        s=30
    )
    
    min_val = min(target_all_test.cpu().min(), pred_all_test.cpu().min())
    max_val = max(target_all_test.cpu().max(), pred_all_test.cpu().max())
    plt.plot(
        [min_val, max_val], 
        [min_val, max_val], 
        color='darkred', 
        ls="--", 
        alpha=0.7, 
        linewidth=2.5
    )
    
    plt.xlim([min_val, max_val])
    plt.ylim([min_val, max_val])
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.title(
        f'Test Set - {property_name}\nR² = {r2_test:.4f}, RMSE = {rmse_test:.4f}', 
        fontsize=16, 
        pad=20
    )
    plt.xlabel(f"True {property_name}", fontsize=14, labelpad=10)
    plt.ylabel(f"Predicted {property_name}", fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(
        f'results/helm_gpt_general/{property_name}_scatter_test.png',
        format="png",
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()
    
    # ============================================================
    # Time Summary
    # ============================================================
    
    finish_time = time.time()
    time_prediction = (finish_time - finish_time_training) / 60
    total_time = (finish_time - start_time) / 60
    
    print(f"\n{'='*60}")
    print(f"TIME SUMMARY - {property_name}")
    print(f"{'='*60}")
    print(f"Preprocessing time: {time_preprocessing:.3f} minutes")
    print(f"Training time: {time_training:.3f} minutes")
    print(f"Prediction time: {time_prediction:.3f} minutes")
    print(f"Total time: {total_time:.3f} minutes")
    
    # ============================================================
    # Save Results Summary
    # ============================================================
    
    results_data = {
        "Metric": [
            "property_name",
            "num_features",
            "num_edge_features",
            "initial_dim_gcn",
            "edge_dim_feature",
            "hidden_dim_nn_1",
            "hidden_dim_nn_2",
            "hidden_dim_nn_3",
            "hidden_dim_gat_0",
            "hidden_dim_fcn_1",
            "hidden_dim_fcn_2",
            "hidden_dim_fcn_3",
            "dropout",
            "train_test_split",
            "batch_size", 
            "learning_rate",
            "num_epochs",
            "r2_train",
            "r_train",
            "mae_train",
            "mse_train", 
            "rmse_train", 
            "r2_test",
            "r_test",
            "mae_test",
            "mse_test",
            "rmse_test",
            "time_preprocessing", 
            "time_training",
            "time_prediction",
            "total_time"
        ],
        "Value": [
            property_name,
            dataset.num_features,
            dataset.num_edge_features,
            initial_dim_gcn,
            edge_dim_feature,
            HIDDEN_DIM_NN_1,
            HIDDEN_DIM_NN_2,
            HIDDEN_DIM_NN_3,
            HIDDEN_DIM_GAT_0,
            HIDDEN_DIM_FCN_1,
            HIDDEN_DIM_FCN_2,
            HIDDEN_DIM_FCN_3,
            DROPOUT,
            TRAIN_TEST_SPLIT,
            BATCH_SIZE,
            LEARNING_RATE,
            NUM_EPOCHS,
            r2_train, 
            r_train, 
            mae_train, 
            mse_train,
            rmse_train,
            r2_test,
            r_test,
            mae_test, 
            mse_test,
            rmse_test,
            time_preprocessing, 
            time_training,
            time_prediction,
            total_time
        ]
    }
    
    df_results = pd.DataFrame(results_data)
    df_results.to_csv(
        f'results/helm_gpt_general/{property_name}_results.csv',
        index=False
    )
    
    print(f"\nResults saved for {property_name}")
    print(f"{'='*80}\n")

print("\n" + "="*80)
print("ALL PROPERTIES TRAINING COMPLETE!")
print("="*80)
