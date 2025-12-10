import joblib
import pandas as pd
from flask import Flask, request, jsonify
import numpy as np
import warnings
warnings.filterwarnings("ignore") # Ignorar advertencias de pandas y scikit-learn

# 1. Inicializar la aplicación Flask
app = Flask(__name__)

# 2. Cargar el modelo y los nombres de las columnas
try:
    model = joblib.load("random_forest_model.pkl")
    model_features = joblib.load("model_features.pkl")
    print("Modelo y features cargados correctamente.")
except Exception as e:
    print(f"Error al cargar archivos del modelo: {e}")
    model = None

# --- Función CRÍTICA de Preprocesamiento en la API ---
# Esta función garantiza que los datos de entrada del usuario (JSON)
# se transformen exactamente al mismo formato (55 columnas) que el modelo espera.
def format_data_for_prediction(data):
    """
    Convierte el JSON de entrada a un DataFrame de 1 fila listo para la predicción.
    Aplica la imputación de nulos y el One-Hot Encoding.
    """
    
    # 1. Extraer datos y definir valores de imputación (medianas del dataset original)
    # Los valores de imputación son cruciales si el usuario no envía un dato.
    # Usaremos valores seguros:
    medians = {
        'Dorms': data.get('Dorms', 3.0),
        'Baths': data.get('Baths', 2.0),
        'Built Area': data.get('Built Area', 82.0), 
        'Total Area': data.get('Total Area', 130.0),
        'Parking': data.get('Parking', 1.0),
        'Comuna': data.get('Comuna', 'Santiago') # Asumimos Santiago si no se especifica
    }
    
    # 2. Crear un DataFrame inicial con las 6 features y la Comuna
    df_input = pd.DataFrame([medians])

    # 3. Aplicar One-Hot Encoding a la 'Comuna'
    df_encoded_comuna = pd.get_dummies(df_input, columns=['Comuna'], drop_first=True)
    
    # 4. Alinear columnas (Esto asegura que las 55 columnas estén presentes en el orden correcto)
    
    # Creamos un DataFrame vacío con TODAS las 55 columnas esperadas por el modelo, inicializadas en 0
    final_df = pd.DataFrame(0, index=[0], columns=model_features)

    # Insertar los valores numéricos ya imputados
    for col in ['Dorms', 'Baths', 'Built Area', 'Total Area', 'Parking']:
        final_df[col] = df_encoded_comuna[col].values[0] # Insertar los 5 valores numéricos
        
    # Insertar la columna de la comuna codificada (si existe)
    # La columna codificada se llama 'Comuna_NOMBRECOMUNA'
    comuna_col_name = f"Comuna_{medians['Comuna']}"
    
    if comuna_col_name in final_df.columns:
        final_df[comuna_col_name] = 1 # Marcar la comuna del usuario como 1
    # Las demás comunas quedan en 0, que es lo que espera el modelo.

    return final_df

# --- Endpoint de Predicción ---
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Modelo no cargado. Verificar archivos .pkl'}), 500
        
    try:
        # Obtener los datos del JSON de la petición
        data = request.get_json(force=True)
        
        # 1. Preprocesar y formatear los datos
        final_input_df = format_data_for_prediction(data)

        # 2. Realizar la predicción
        prediction = model.predict(final_input_df)
        
        # 3. Devolver la predicción en formato JSON
        response = {
            'prediccion_uf': round(prediction[0], 2),
            'unidad': 'UF (Unidad de Fomento)'
        }
        return jsonify(response)

    except Exception as e:
        # Manejo de errores durante la predicción
        return jsonify({'error': f'Error en el procesamiento de la predicción. Detalle: {e}. Asegure que las claves sean correctas: Dorms, Baths, Built Area, Total Area, Parking, Comuna'}), 400

# --- Endpoint de Prueba (Salud del servicio) ---
@app.route('/', methods=['GET'])
def health_check():
    return "API de Predicción de Precios de Viviendas (Chile) está operativa.", 200

# 4. Iniciar el servidor Flask
if __name__ == '__main__':
    # Ejecución local para pruebas
    print("Iniciando servidor local en http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)