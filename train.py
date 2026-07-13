import numpy as np
import matplotlib.pyplot as plt
from model import NeuralNetwork
from losses import categorical_cross_entropy
from optimizers import Adam
from dataset import load_and_preprocess_mnist, create_mini_batches

def compute_accuracy(X, Y, model):
    A = model.forward(X)
    predictions = np.argmax(A, axis=0)
    labels = np.argmax(Y, axis=0)
    return np.mean(predictions == labels) * 100

def visualize_loss(loss_history):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o', color='b', linestyle='-')
    plt.title('Training Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Categorical Cross-Entropy)')
    plt.grid(True)
    
    plt.savefig('loss_curve.png', bbox_inches='tight')
    plt.close() 
    print("✓ Loss curve saved successfully as 'loss_curve.png'")

def visualize_misclassified(X, Y, model, num_images=5):
    A = model.forward(X)
    predictions = np.argmax(A, axis=0)
    labels = np.argmax(Y, axis=0)
    
    misclassified_indices = np.where(predictions != labels)[0]
    print(f"\nTotal misclassified images in test set: {len(misclassified_indices)}")
    
    display_count = min(num_images, len(misclassified_indices))
    selected_indices = misclassified_indices[:display_count]
    
    plt.figure(figsize=(12, 3))
    for i, idx in enumerate(selected_indices):
        img = X[:, idx].reshape(28, 28) * 255.0 
        
        plt.subplot(1, display_count, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(f"Pred: {predictions[idx]} | True: {labels[idx]}", fontsize=10)
        plt.axis('off')
        
    plt.suptitle('Sample Misclassified Images', fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()
    
    plt.savefig('misclassified_samples.png', bbox_inches='tight')
    plt.close()
    print("✓ Misclassified visualization saved successfully as 'misclassified_samples.png'")

def main():
    print("Loading and preprocessing MNIST data...")
    X_train, Y_train, X_test, Y_test = load_and_preprocess_mnist()
    
    model = NeuralNetwork([784, 128, 64, 10], activation=["relu", "relu", "softmax"])
    optimizer = Adam(lr=0.001)
    
    epochs = 15
    batch_size = 64
    loss_history = []  
    
    print("\n--- Starting Training Loop ---")
    for epoch in range(epochs):
        epoch_loss = 0
        batches = create_mini_batches(X_train, Y_train, batch_size)
        
        for mini_batch_X, mini_batch_Y in batches:
            A = model.forward(mini_batch_X)
            loss = categorical_cross_entropy(mini_batch_Y, A)
            epoch_loss += loss
            
            model.backward(mini_batch_Y)
            model.update(optimizer)
            
        epoch_loss /= len(batches)
        loss_history.append(epoch_loss)  
        
        train_acc = compute_accuracy(X_train, Y_train, model)
        val_acc = compute_accuracy(X_test, Y_test, model)
        print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
    print("\n--- Training Complete! ---")
    
    visualize_loss(loss_history)
    
    visualize_misclassified(X_test, Y_test, model, num_images=5)

if __name__ == "__main__":
    main()