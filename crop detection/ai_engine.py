import torch
import torch.nn as nn

class CropAdvisorModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(CropAdvisorModel, self).__init__()
        
        # Layer 1: Expansion to handle Pakistan's deep geographic data maps
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)      # Batch Normalization stabilizing training
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)     # Safe regularizer
        
        # Layer 2: Intermediate features lookup representation
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        
        # Layer 3: Fine-tuning dense signals
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu3 = nn.ReLU()
        
        # Final Output Layer
        self.fc4 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # Forward pass tracking shapes and layers with BatchNorm
        x = self.dropout1(self.relu1(self.bn1(self.fc1(x))))
        x = self.dropout2(self.relu2(self.bn2(self.fc2(x))))
        x = self.relu3(self.bn3(self.fc3(x)) if x.size(0) > 1 else self.fc3(x)) # Safety fallback for single input evaluation
        x = self.fc4(x)
        return x