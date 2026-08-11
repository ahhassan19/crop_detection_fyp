import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from ai_engine import CropAdvisorModel

# 1. Ensure models folder exists
if not os.path.exists('models'):
    os.makedirs('models')

# 2. Load Final Processed Data
try:
    df = pd.read_csv('dataset/final_processed_data.csv')
    print("✅ final_processed_data.csv successfully load ho gayi!")
except FileNotFoundError:
    print("❌ Error: 'dataset/final_processed_data.csv' nahi mili. Pehle python prepare_data.py chalayein.")
    exit()

# 3. Categorical Encoders
le_city = LabelEncoder()
le_soil = LabelEncoder()
le_season = LabelEncoder()
le_crop = LabelEncoder()

df['City_Enc'] = le_city.fit_transform(df['City'])
df['Soil_Enc'] = le_soil.fit_transform(df['Soil_Type'])
df['Season_Enc'] = le_season.fit_transform(df['Season'])

# Tamam unique crops ko encode karein
all_crops = pd.unique(df[['Top_1_Crop', 'Top_2_Crop', 'Top_3_Crop']].values.ravel('K'))
le_crop.fit(all_crops)

# 4. Features (X) aur Target (Y) tayar karein
X_matrix = df[['City_Enc', 'Soil_Enc', 'Season_Enc', 'N', 'P', 'K', 'pH']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_matrix)

Y_vector = le_crop.transform(df['Top_1_Crop'])

# Train-Test Split (80% Train, 20% Test) taake genuine accuracy mile
X_train, X_test, y_train, y_test = train_test_split(X_scaled, Y_vector, test_size=0.2, random_state=42)

# Convert to Tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# Create PyTorch DataLoaders (Mini-Batch Gradient Descent)
train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)  # Batch Size 32 is key!

# 5. Model Initialize karein
input_dim = X_train_t.shape[1]
num_classes = len(le_crop.classes_)
model = CropAdvisorModel(input_dim, num_classes)

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)  # Slightly bumped LR

# 6. Training Loop with Mini-Batches
print("\n🚀 Training started with Mini-Batches...")
epochs = 200

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0
    correct = 0
    total = 0
    
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * batch_X.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)
        
    # Average calculations for epoch
    epoch_loss /= len(train_loader.dataset)
    train_accuracy = (correct / total) * 100
    
    if (epoch + 1) % 20 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")

# 7. Final Test Evaluation (Checking Top-1 and Top-3 Accuracy)
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    
    # 1. Standard Top-1 Accuracy
    _, test_predicted = torch.max(test_outputs, 1)
    test_correct = (test_predicted == y_test_t).sum().item()
    top1_accuracy = (test_correct / y_test_t.size(0)) * 100
    
    # 2. Top-3 Accuracy (Best for Recommendation Engines)
    _, top3_predicted = torch.topk(test_outputs, k=3, dim=1)
    top3_correct = torch.eq(top3_predicted, y_test_t.unsqueeze(1)).any(dim=1).sum().item()
    top3_accuracy = (top3_correct / y_test_t.size(0)) * 100
    
    print(f"\n🎯 FINAL EVALUATION (Strict Top-1 Crop Match): {top1_accuracy:.2f}%")
    print(f"🚀 FINAL EVALUATION (Top-3 Recommendations Match): {top3_accuracy:.2f}%")

# 8. Model aur Weights ko Save karein
torch.save({
    'model_state': model.state_dict(),
    'classes': le_crop.classes_,
    'le_city': le_city,
    'le_soil': le_soil,
    'le_season': le_season,
    'scaler': scaler
}, 'models/crop_model.pth')

print("\n🎉 SUCCESS: Model successfully trained and saved to 'models/crop_model.pth'!")