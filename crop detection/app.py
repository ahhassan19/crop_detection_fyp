from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import numpy as np
import pandas as pd
import os
from ai_engine import CropAdvisorModel

app = Flask(__name__)
CORS(app)

# 1. Load Trained Weights and Encoders Safely
try:
    checkpoint = torch.load('models/crop_model.pth', weights_only=False)
    le_crop_classes = checkpoint['classes']
    le_city = checkpoint['le_city']
    le_soil = checkpoint['le_soil']
    le_season = checkpoint['le_season']
    scaler = checkpoint['scaler']
    
    # Model Configuration
    input_dim = 7  # City, Soil, Season, N, P, K, pH
    num_classes = len(le_crop_classes)
    model = CropAdvisorModel(input_dim, num_classes)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print("✅ PyTorch Model and Encoders loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {str(e)}. Please run 'python train.py' first.")

# 2. Load Final Processed CSV for Real Data-Driven Lookup
try:
    df_data = pd.read_csv('dataset/final_processed_data.csv')
    print("✅ final_processed_data.csv loaded successfully!")
except Exception as e:
    print(f"❌ Error loading CSV: {str(e)}. Please run 'python prepare_data.py' first.")

# 3. Main Route to Check Backend Server Status (JSON Response)
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "status": "success",
        "message": "Backend server chal raha hai!",
        "project": "CROPS AI Engine",
        "version": "2.2"
    })


# 4. Predict Endpoint for HTML JavaScript Fetch Requests
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No input data provided"}), 400

        city = data.get('city', 'Faisalabad')
        soil = data.get('soil', 'Loamy')
        season = data.get('season', 'Rabi')
        n = float(data.get('n', 80))
        p = float(data.get('p', 45))
        k = float(data.get('k', 40))
        ph = float(data.get('ph', 7.2))
        
        # Encoding Inputs
        city_enc = le_city.transform([city])[0]
        soil_enc = le_soil.transform([soil])[0]
        season_enc = le_season.transform([season])[0]
        
        features = np.array([[city_enc, soil_enc, season_enc, n, p, k, ph]])
        features_scaled = scaler.transform(features)
        
        input_tensor = torch.tensor(features_scaled, dtype=torch.float32)
        
        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            k_val = min(5, num_classes)
            top5_prob, top5_indices = torch.topk(probabilities, k=k_val)
            
        recommendations = []
        for i in range(k_val):
            crop_name = le_crop_classes[top5_indices[0][i].item()]
            confidence = top5_prob[0][i].item() * 100
            
            # --- REAL CSV LOOKUP (No Dummy Functions/Dicts) ---
            crop_match = df_data[(df_data['Top_1_Crop'] == crop_name) & (df_data['Season'] == season)]
            
            if not crop_match.empty:
                water_time = crop_match.iloc[0]['Watering_Interval']
                harvest_time = crop_match.iloc[0]['Harvesting_Duration']
                expected_yield = crop_match.iloc[0]['Real_Yield_KG_per_HA']
            else:
                fallback = df_data[df_data['Top_1_Crop'] == crop_name]
                water_time = fallback.iloc[0]['Watering_Interval'] if not fallback.empty else "15-20 days"
                harvest_time = fallback.iloc[0]['Harvesting_Duration'] if not fallback.empty else "4-5 months"
                expected_yield = fallback.iloc[0]['Real_Yield_KG_per_HA'] if not fallback.empty else 2500

            recommendations.append({
                "rank": i + 1,
                "crop": crop_name,
                "suitability_score": f"{round(confidence, 2)}%",
                "watering_schedule": f"Water every {water_time}",
                "harvesting_time": f"Harvest after {harvest_time}",
                "fao_expected_yield": f"{expected_yield} kg/ha"
            })
            
        return jsonify({
            "status": "success",
            "city": city,
            "soil_type": soil,
            "season": season,
            "top_5_crops": recommendations
        })

    except Exception as e:
        return jsonify({"status": "error", "message": f"Invalid Input or Error: {str(e)}"}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5001)