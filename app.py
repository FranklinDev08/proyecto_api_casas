import joblib
import pandas as pd
from flask import Flask, request, jsonify
import numpy as np
import warnings

# Ignorar advertencias de pandas y scikit-learn
warnings.filterwarnings("ignore") 

# Inicia la aplicación Flask
app = Flask(__name__)

# cargar el modelo y los nombres de las columnas
try:
    model = joblib.load("random_forest_model.pkl")
    model_features = joblib.load("model_features.pkl")
    print("Modelo y features cargados correctamente.")
except Exception as e:
    print(f"Error al cargar archivos del modelo: {e}")
    model = None

# función de Preprocesamiento en la API
def format_data_for_prediction(data):
    """
    Convierte el JSON de entrada a un DataFrame de 1 fila listo para la predicción.
    Aplica la imputación de nulos y el One-Hot Encoding.
    """
    
    medians = {
        'Dorms': data.get('Dorms', 3.0),
        'Baths': data.get('Baths', 2.0),
        'Built Area': data.get('Built Area', 82.0), 
        'Total Area': data.get('Total Area', 130.0),
        'Parking': data.get('Parking', 1.0),
        'Comuna': data.get('Comuna', 'Santiago') 
    }
    
    # crear el dataFrame inicial y procesar
    df_input = pd.DataFrame([medians])
    df_encoded_comuna = pd.get_dummies(df_input, columns=['Comuna'], drop_first=True)
    
    # alinear columnas 
    final_df = pd.DataFrame(0, index=[0], columns=model_features)

    # Insertar los 5 valores numericos
    for col in ['Dorms', 'Baths', 'Built Area', 'Total Area', 'Parking']:
        final_df[col] = df_encoded_comuna[col].iloc[0] 
        
    comuna_col_name = f"Comuna_{medians['Comuna']}"
    
    if comuna_col_name in final_df.columns:
        final_df[comuna_col_name] = 1

    return final_df

# prediccion
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Modelo no cargado. Verificar archivos .pkl'}), 500
        
    try:
        data = request.get_json(force=True)
        final_input_df = format_data_for_prediction(data)
        prediction = model.predict(final_input_df)
        
        response = {
            'prediccion_uf': round(prediction[0], 2),
            'unidad': 'UF (Unidad de Fomento)'
        }
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': f'Error en el procesamiento. Asegure que las claves sean correctas. Detalle: {e}'}), 400

# --- Endpoint de Inicio (Mejor Presentación) ---
@app.route('/', methods=['GET'])
def home():
    
    # URL base para el ejemplo de JSON (Render)
    base_url = request.base_url.rstrip('/')
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>API de Predicción de Precios de Propiedades</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #f4f4f9; color: #333; }}
            .container {{ max-width: 800px; margin: auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1); }}
            h1 {{ color: #007bff; border-bottom: 2px solid #007bff; padding-bottom: 10px; }}
            h2 {{ color: #28a745; margin-top: 25px; }}
            code {{ background-color: #eee; padding: 2px 5px; border-radius: 3px; font-weight: bold; }}
            pre {{ background-color: #333; color: white; padding: 15px; border-radius: 5px; overflow-x: auto; }}
            .note {{ background-color: #fff3cd; border-left: 5px solid #ffc107; padding: 10px; margin-top: 20px; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #007bff; color: white; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1> API de Predicción de Precios de Propiedades en Chile</h1>
            <p>Esta API utiliza un modelo Random Forest Regressor entrenado con datos del mercado inmobiliario chileno para estimar el precio de venta en Unidad de Fomento (UF)</p>
            
            <div class="note">
                <strong>Estado:</strong> La API está OPERATIVA
            </div>

            <h2>Endpoint Principal</h2>
            <p>Para obtener una predicción, envíe una solicitud <code>POST</code> al siguiente endpoint:</p>
            <pre>{base_url}/predict</pre>
            
            <h2>Datos de Entrada (JSON Body)</h2>
            <p>La solicitud <code>POST</code> debe contener un objeto JSON con las siguientes 6 características:</p>
            
            <table>
                <thead>
                    <tr><th>Parámetro</th><th>Tipo</th><th>Ejemplo</th><th>Descripción</th></tr>
                </thead>
                <tbody>
                    <tr><td><code>Dorms</code></td><td>Numérico</td><td>3.0</td><td>Número de dormitorios.</td></tr>
                    <tr><td><code>Baths</code></td><td>Numérico</td><td>2.0</td><td>Número de baños.</td></tr>
                    <tr><td><code>Built Area</code></td><td>Numérico</td><td>100.0</td><td>Área construida (m²).</td></tr>
                    <tr><td><code>Total Area</code></td><td>Numérico</td><td>150.0</td><td>Área total del terreno (m²).</td></tr>
                    <tr><td><code>Parking</code></td><td>Numérico</td><td>1.0</td><td>Número de estacionamientos.</td></tr>
                    <tr><td><code>Comuna</code></td><td>String</td><td>"Las Condes"</td><td>Nombre exacto de la comuna (e.g., "Santiago", "Providencia").</td></tr>
                </tbody>
            </table>

            <h2>Ejemplo de Petición</h2>
            <p>Este es el formato que debe enviar:</p>
            <pre><code>
&#123;
    "Dorms": 3.0,
    "Baths": 2.0,
    "Built Area": 100.0,
    "Total Area": 150.0,
    "Parking": 1.0,
    "Comuna": "Las Condes"
&#125;
            </code></pre>

            <h2>Ejemplo de Respuesta</h2>
            <p>El modelo devolverá el precio estimado en UF:</p>
            <pre><code>
&#123;
    "prediccion_uf": 9123.45,
    "unidad": "UF (Unidad de Fomento)"
&#125;
            </code></pre>
            
        </div>
    </body>
    </html>
    """
    return html_content, 200

# 4. Iniciar el servidor Flask
if __name__ == '__main__':
    print("Iniciando servidor local en http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)