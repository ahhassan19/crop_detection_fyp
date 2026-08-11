import pandas as pd
import random
import os

# 1. Ensure dataset folder exists
if not os.path.exists('dataset'):
    os.makedirs('dataset')

print("⏳ Step 1: Generating 2,500 realistic Pakistan crop records...")

# --- POORE PAKISTAN KE MAJOR AGRICULTURAL CITIES & REALISTIC SOIL PROFILES ---
districts_data = {
    'Punjab': [
        {'name': 'Faisalabad', 'soil': 'Loamy', 'ph_min': 7.2, 'ph_max': 8.2, 'fav_rabi': ['Wheat', 'Canola', 'Potato'], 'fav_kharif': ['Sugarcane', 'Maize', 'Cotton']},
        {'name': 'Multan', 'soil': 'Sandy Loam', 'ph_min': 7.5, 'ph_max': 8.5, 'fav_rabi': ['Wheat', 'Mustard', 'Gram'], 'fav_kharif': ['Cotton', 'Sorghum', 'Mango']},
        {'name': 'Lahore', 'soil': 'Loamy', 'ph_min': 7.1, 'ph_max': 7.9, 'fav_rabi': ['Wheat', 'Potato', 'Canola'], 'fav_kharif': ['Rice', 'Maize', 'Sugarcane']},
        {'name': 'Sargodha', 'soil': 'Silty Loam', 'ph_min': 7.0, 'ph_max': 8.0, 'fav_rabi': ['Wheat', 'Gram', 'Canola'], 'fav_kharif': ['Citrus', 'Sugarcane', 'Maize']},
        {'name': 'Sahiwal', 'soil': 'Loamy', 'ph_min': 7.2, 'ph_max': 8.1, 'fav_rabi': ['Wheat', 'Potato', 'Mustard'], 'fav_kharif': ['Maize', 'Cotton', 'Rice']},
        {'name': 'Gujranwala', 'soil': 'Clayey Loam', 'ph_min': 7.0, 'ph_max': 7.8, 'fav_rabi': ['Wheat', 'Mustard', 'Barley'], 'fav_kharif': ['Rice', 'Sugarcane', 'Maize']},
        {'name': 'Bahawalpur', 'soil': 'Sandy Loam', 'ph_min': 7.8, 'ph_max': 8.6, 'fav_rabi': ['Wheat', 'Gram', 'Mustard'], 'fav_kharif': ['Cotton', 'Sorghum', 'Millet']},
        {'name': 'Rahim Yar Khan', 'soil': 'Loamy', 'ph_min': 7.4, 'ph_max': 8.3, 'fav_rabi': ['Wheat', 'Mustard', 'Canola'], 'fav_kharif': ['Sugarcane', 'Cotton', 'Mango']}
    ],
    'Sindh': [
        {'name': 'Hyderabad', 'soil': 'Clayey', 'ph_min': 7.4, 'ph_max': 8.3, 'fav_rabi': ['Wheat', 'Mustard', 'Linseed'], 'fav_kharif': ['Cotton', 'Sugarcane', 'Rice']},
        {'name': 'Sukkur', 'soil': 'Alluvial', 'ph_min': 7.2, 'ph_max': 8.1, 'fav_rabi': ['Wheat', 'Gram', 'Mustard'], 'fav_kharif': ['Rice', 'Cotton', 'Sorghum']},
        {'name': 'Larkana', 'soil': 'Clay Loam', 'ph_min': 7.3, 'ph_max': 8.2, 'fav_rabi': ['Wheat', 'Gram', 'Guar'], 'fav_kharif': ['Rice', 'Maize', 'Mung Bean']},
        {'name': 'Mirpurkhas', 'soil': 'Sandy Loam', 'ph_min': 7.5, 'ph_max': 8.4, 'fav_rabi': ['Wheat', 'Mustard', 'Potato'], 'fav_kharif': ['Sugarcane', 'Cotton', 'Mango']},
        {'name': 'Nawabshah', 'soil': 'Loamy', 'ph_min': 7.3, 'ph_max': 8.2, 'fav_rabi': ['Wheat', 'Mustard', 'Gram'], 'fav_kharif': ['Sugarcane', 'Cotton', 'Maize']},
        {'name': 'Karachi (Malir)', 'soil': 'Sandy Loam', 'ph_min': 7.6, 'ph_max': 8.5, 'fav_rabi': ['Potato', 'Mustard', 'Wheat'], 'fav_kharif': ['Mung Bean', 'Millet', 'Sorghum']}
    ],
    'KPK': [
        {'name': 'Peshawar', 'soil': 'Silty Loam', 'ph_min': 6.8, 'ph_max': 7.8, 'fav_rabi': ['Wheat', 'Barley', 'Potato'], 'fav_kharif': ['Sugarcane', 'Maize', 'Rice']},
        {'name': 'Mardan', 'soil': 'Loamy', 'ph_min': 6.9, 'ph_max': 7.9, 'fav_rabi': ['Wheat', 'Mustard', 'Gram'], 'fav_kharif': ['Sugarcane', 'Maize', 'Sorghum']},
        {'name': 'Swat', 'soil': 'Mountainous-Loam', 'ph_min': 6.0, 'ph_max': 7.2, 'fav_rabi': ['Potato', 'Wheat', 'Barley'], 'fav_kharif': ['Maize', 'Rice', 'Mung Bean']}
    ],
    'Balochistan': [
        {'name': 'Quetta', 'soil': 'Arid-Sandy', 'ph_min': 7.5, 'ph_max': 8.5, 'fav_rabi': ['Wheat', 'Potato', 'Barley'], 'fav_kharif': ['Sorghum', 'Millet', 'Maize']},
        {'name': 'Khuzdar', 'soil': 'Gravelly-Loam', 'ph_min': 7.4, 'ph_max': 8.3, 'fav_rabi': ['Wheat', 'Gram', 'Barley'], 'fav_kharif': ['Millet', 'Sorghum', 'Mung Bean']},
        {'name': 'Jafarabad', 'soil': 'Clayey', 'ph_min': 7.6, 'ph_max': 8.4, 'fav_rabi': ['Wheat', 'Mustard', 'Gram'], 'fav_kharif': ['Rice', 'Sugarcane', 'Cotton']}
    ]
}

crop_rules = {
    'Rabi': {
        'crops': ['Wheat', 'Mustard', 'Gram', 'Barley', 'Linseed', 'Canola', 'Potato'],
        'water': '15-25 days', 'harvest': '4-5 months'
    },
    'Kharif': {
        'crops': ['Rice', 'Cotton', 'Sugarcane', 'Maize', 'Sorghum', 'Millet', 'Mung Bean'],
        'water': '5-12 days', 'harvest': '5-6 months'
    }
}

data_rows = []
for _ in range(2500):
    province = random.choice(list(districts_data.keys()))
    district_info = random.choice(districts_data[province])
    city = district_info['name']
    soil_type = district_info['soil']
    ph = round(random.uniform(district_info['ph_min'], district_info['ph_max']), 2)
    season = random.choice(['Rabi', 'Kharif'])
    
    if season == 'Kharif':
        n, p, k = random.randint(100, 140), random.randint(50, 75), random.randint(40, 65)
        fav_crops = district_info['fav_kharif']
    else:
        n, p, k = random.randint(65, 95), random.randint(35, 55), random.randint(30, 50)
        fav_crops = district_info['fav_rabi']
        
    # Shehar ke mutabik localized logic taake dynamic aur accurate output aaye
    all_season_crops = crop_rules[season]['crops'].copy()
    remaining_crops = [c for c in all_season_crops if c not in fav_crops]
    
    random.shuffle(fav_crops)
    random.shuffle(remaining_crops)
    
    # Top ranks par shehar ke mutabik behtareen crops aayengi
    top5 = (fav_crops + remaining_crops)[:5]
    
    data_rows.append({
        'City': city, 'Province': province, 'Soil_Type': soil_type, 'pH': ph, 'Season': season,
        'N': n, 'P': p, 'K': k, 'Top_1_Crop': top5[0], 'Top_2_Crop': top5[1],
        'Top_3_Crop': top5[2], 'Top_4_Crop': top5[3], 'Top_5_Crop': top5[4],
        'Watering_Interval': crop_rules[season]['water'], 'Harvesting_Duration': crop_rules[season]['harvest']
    })

df_sim = pd.DataFrame(data_rows)

# --- MERGING WITH YOUR FAOSTAT DATA ---
fao_path = 'dataset/FAOSTAT_data_en_6-17-2026 (Copy).csv'

if not os.path.exists(fao_path):
    print(f"❌ Error: FAOSTAT file nahi mili! Check karein ke path sahi hai: {fao_path}")
    exit()

print("⏳ Step 2: Loading FAOSTAT real data and merging...")
df_fao = pd.read_csv(fao_path)

item_col = 'Item' if 'Item' in df_fao.columns else df_fao.columns[2]
element_col = 'Element' if 'Element' in df_fao.columns else None
val_col = 'Value' if 'Value' in df_fao.columns else 'value'

if element_col and 'Yield' in df_fao[element_col].values:
    df_yield = df_fao[df_fao[element_col] == 'Yield']
else:
    df_yield = df_fao

avg_yield = df_yield.groupby(item_col)[val_col].mean().to_dict()

def assign_yield(row):
    crop = row['Top_1_Crop']
    base_yield = 2500
    for k, v in avg_yield.items():
        if crop.lower() in k.lower() or k.lower() in crop.lower():
            base_yield = v
            break
    factor = 1.1 if 6.5 <= row['pH'] <= 7.5 else 0.9
    return round(base_yield * factor, 2)

df_sim['Real_Yield_KG_per_HA'] = df_sim.apply(assign_yield, axis=1)

output_path = 'dataset/final_processed_data.csv'
df_sim.to_csv(output_path, index=False)
print(f"🚀 SUCCESS! '{output_path}' generate ho chuki hai. Ab aap 'python train.py' run kar sakte hain.")