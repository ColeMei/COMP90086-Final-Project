import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np


def train_epoch(model, train_loader, optimizer, criterion, device):
    """
    Train the model for one epoch.
    
    Args:
        model: PyTorch model
        train_loader: DataLoader for training data
        optimizer: Optimizer
        criterion: Loss function (e.g., MSE)
        device: Device to run on (cuda/mps/cpu)
    
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc='Training', leave=False)
    
    for batch in progress_bar:
        rgb = batch['rgb'].to(device)
        depth = batch['depth'].to(device)
        mask = batch.get('mask')
        if mask is not None:
            mask = mask.to(device)
        calorie = batch['calorie'].to(device)
        
        # Forward pass
        predictions = model(rgb, depth, mask)
        loss = criterion(predictions, calorie)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Accumulate loss
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.2f}'})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(model, val_loader, criterion, device):
    """
    Validate the model.
    
    Args:
        model: PyTorch model
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to run on (cuda/mps/cpu)
    
    Returns:
        avg_loss: Average validation loss
        predictions: List of predicted values
        targets: List of ground truth values
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    all_predictions = []
    all_targets = []
    
    progress_bar = tqdm(val_loader, desc='Validation', leave=False)
    
    with torch.no_grad():
        for batch in progress_bar:
            rgb = batch['rgb'].to(device)
            depth = batch['depth'].to(device)
            mask = batch.get('mask')
            if mask is not None:
                mask = mask.to(device)
            calorie = batch['calorie'].to(device)
            
            # Forward pass
            predictions = model(rgb, depth, mask)
            loss = criterion(predictions, calorie)
            
            # Accumulate loss
            total_loss += loss.item()
            num_batches += 1
            
            # Store predictions and targets
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(calorie.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.2f}'})
    
    avg_loss = total_loss / num_batches
    return avg_loss, np.array(all_predictions), np.array(all_targets)


def train_model(model, train_loader, val_loader, optimizer, criterion, 
                device, num_epochs=50, patience=10, save_path=None):
    """
    Full training loop with early stopping.
    
    Args:
        model: PyTorch model
        train_loader: DataLoader for training
        val_loader: DataLoader for validation
        optimizer: Optimizer
        criterion: Loss function
        device: Device to run on (cuda/mps/cpu)
        num_epochs: Maximum number of epochs
        patience: Early stopping patience
        save_path: Path to save best model (optional)
    
    Returns:
        history: Dictionary with training history
        best_model_state: State dict of best model
    """
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    best_model_state = None
    
    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch + 1}/{num_epochs}')
        print('-' * 50)
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss, _, _ = validate(model, val_loader, criterion, device)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best_model_state = model.state_dict().copy()
            
            # Save model if path provided
            if save_path:
                torch.save(best_model_state, save_path)
                print(f'Model saved to {save_path}')
        else:
            epochs_without_improvement += 1
            print(f'No improvement for {epochs_without_improvement} epoch(s)')
        
        # Early stopping
        if epochs_without_improvement >= patience:
            print(f'\nEarly stopping triggered after {epoch + 1} epochs')
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return history, best_model_state
