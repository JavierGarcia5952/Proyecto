# ==============================================================================
# app_riesgos.py - Aplicación Streamlit para Predicción de Riesgo de Tiempo en Proyectos
# Constructora Hidráulica del Sur S.A.
# ==============================================================================

# Paso 0: Importar librerías necesarias
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier # Importamos solo el modelo que usaremos

# --- Configuración de la página de Streamlit ---
st.set_page_config(
    page_title="Predicción de Riesgo de Proyectos - Constructora Hidráulica del Sur",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ Sistema de Predicción de Riesgo de Tiempo en Proyectos")
st.markdown("---")
st.write("Bienvenido al sistema inteligente de la Constructora Hidráulica del Sur S.A. Este dashboard interactivo permite predecir el riesgo de retraso en nuevos proyectos basándose en datos históricos y características clave.")

# ==============================================================================
# Paso 1: Generación del Dataset Simulado y Preprocesamiento (Integrado para Streamlit)
# Nota: En una aplicación real, cargarías datos de una DB y cargarías un modelo pre-entrenado.
# Para este proyecto final, re-generamos y re-entrenamos por simplicidad.
# ==============================================================================

@st.cache_data # Decorador para cachear los datos y no re-ejecutar en cada interacción
def load_and_preprocess_data():
    np.random.seed(42)
    num_proyectos = 100
    data = {
        'ID_Proyecto': [f'PROY_H_{i:03d}' for i in range(1, num_proyectos + 1)],
        'Tipo_Actividad': np.random.choice(['Diseño', 'Construccion_Civil', 'Montaje_Equipos', 'Instalacion_Tuberias', 'Pruebas'], num_proyectos),
        'Duracion_Estimada': np.random.randint(30, 200, num_proyectos),
        'Costo_Estimado': np.random.randint(100000, 1000000, num_proyectos),
        'N_Contratistas': np.random.randint(1, 5, num_proyectos),
        'Complejidad': np.random.choice([1, 2, 3], num_proyectos, p=[0.4, 0.35, 0.25]),
        'Experiencia_PM': np.random.randint(2, 20, num_proyectos),
        'Historial_Retrasos': np.random.choice([0, 1], num_proyectos, p=[0.6, 0.4])
    }
    df = pd.DataFrame(data)
    df['Duracion_Real'] = df['Duracion_Estimada'] + np.random.randint(-10, 50, num_proyectos) + (df['Complejidad'] * 5) + (df['Historial_Retrasos'] * 15)
    df['Costo_Real'] = df['Costo_Estimado'] * (1 + np.random.rand(num_proyectos) * 0.2 - 0.1) + (df['Complejidad'] * 5000) + (df['Historial_Retrasos'] * 10000)
    df['Duracion_Real'] = df['Duracion_Real'].apply(lambda x: max(x, df['Duracion_Estimada'].min()))
    df['Costo_Real'] = df['Costo_Real'].apply(lambda x: max(x, df['Costo_Estimado'].min()))
    df['Desviacion_Tiempo'] = df['Duracion_Real'] - df['Duracion_Estimada']
    df['Desviacion_Presupuesto'] = df['Costo_Real'] - df['Costo_Estimado']
    df['Riesgo_Tiempo'] = (df['Desviacion_Tiempo'] > 0).astype(int)
    df['Riesgo_Presupuesto'] = (df['Desviacion_Presupuesto'] > 0).astype(int)

    # Definir variables predictoras (X) y variable objetivo (y)
    features = ['Tipo_Actividad', 'Duracion_Estimada', 'Costo_Estimado', 'N_Contratistas',
                'Complejidad', 'Experiencia_PM', 'Historial_Retrasos']
    target_tiempo = 'Riesgo_Tiempo'

    X = df[features]
    y = df[target_tiempo]

    # Identificar columnas numéricas y categóricas para el preprocesamiento
    numeric_features = ['Duracion_Estimada', 'Costo_Estimado', 'N_Contratistas', 'Complejidad', 'Experiencia_PM']
    categorical_features = ['Tipo_Actividad', 'Historial_Retrasos']

    # Crear el preprocesador (ColumnTransformer)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # Dividir los datos en conjuntos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Ajustar y transformar los datos de entrenamiento
    X_train_processed = preprocessor.fit_transform(X_train)
    # Transformar los datos de prueba
    X_test_processed = preprocessor.transform(X_test)

    # Entrenar el modelo Random Forest
    model_rf = RandomForestClassifier(random_state=42)
    model_rf.fit(X_train_processed, y_train)

    return df, preprocessor, model_rf, features, X_test, y_test # Retornamos X_test y y_test para métricas

df_simulado, preprocessor, model_rf_tiempo, features_list, X_test_original, y_test_tiempo_original = load_and_preprocess_data()

# ==============================================================================
# Sección de Predicción de Nuevo Proyecto
# ==============================================================================

st.header("✨ Predicción de Riesgo para un Nuevo Proyecto")
st.write("Introduce las características del proyecto para obtener una predicción de riesgo de tiempo.")

# --- Widgets de entrada para el usuario ---
col1, col2 = st.columns(2)

with col1:
    tipo_actividad = st.selectbox(
        "Tipo de Actividad",
        ('Diseño', 'Construccion_Civil', 'Montaje_Equipos', 'Instalacion_Tuberias', 'Pruebas')
    )
    duracion_estimada = st.slider("Duración Estimada (días)", 30, 300, 90)
    costo_estimado = st.number_input("Costo Estimado (USD)", 50000, 2000000, 500000, step=50000)

with col2:
    n_contratistas = st.slider("Número de Contratistas", 1, 10, 2)
    complejidad_map = {"Baja": 1, "Media": 2, "Alta": 3}
    complejidad_label = st.radio("Complejidad del Proyecto", ("Baja", "Media", "Alta"))
    complejidad = complejidad_map[complejidad_label]
    experiencia_pm = st.slider("Experiencia del PM (años)", 1, 30, 5)
    historial_retrasos_label = st.radio("Historial de Retrasos Previos", ("No", "Sí"))
    historial_retrasos = 1 if historial_retrasos_label == "Sí" else 0

# --- Botón para realizar la predicción ---
if st.button("Predecir Riesgo de Tiempo"):
    # Crear un DataFrame con los datos de entrada del usuario
    new_project_data = pd.DataFrame({
        'Tipo_Actividad': [tipo_actividad],
        'Duracion_Estimada': [duracion_estimada],
        'Costo_Estimado': [costo_estimado],
        'N_Contratistas': [n_contratistas],
        'Complejidad': [complejidad],
        'Experiencia_PM': [experiencia_pm],
        'Historial_Retrasos': [historial_retrasos]
    })

    # Asegurarse de que el orden y tipo de columnas sea el mismo que en el entrenamiento
    # Para ColumnTransformer, es importante que las columnas estén presentes incluso si no se usan
    # en el subset de features original, pero para 'features' esto ya está manejado.
    
    # Transformar los nuevos datos usando el preprocesador ya ajustado
    new_project_processed = preprocessor.transform(new_project_data)

    # Realizar la predicción
    prediction = model_rf_tiempo.predict(new_project_processed)[0]
    prediction_proba = model_rf_tiempo.predict_proba(new_project_processed)[0]

    st.markdown("---")
    st.subheader("Resultados de la Predicción:")

    if prediction == 1:
        st.error(f"🚨 **¡ALERTA! El proyecto tiene ALTO RIESGO de Retraso.**")
        st.write(f"Probabilidad de Riesgo: **{prediction_proba[1]*100:.2f}%**")
        st.warning("Se recomienda una revisión exhaustiva de la planificación, asignación de recursos y mitigación proactiva. Considere asignar un PM con mayor experiencia o recursos adicionales.")
    else:
        st.success(f"✅ **El proyecto tiene BAJO RIESGO de Retraso.**")
        st.write(f"Probabilidad de No Riesgo: **{prediction_proba[0]*100:.2f}%**")
        st.info("Mantener el monitoreo continuo, pero el pronóstico inicial es favorable.")

    st.markdown("---")

# ==============================================================================
# Sección de Resumen del Modelo y Métricas
# ==============================================================================

st.header("📊 Resumen del Modelo y Métricas")
st.write("El modelo utilizado para esta predicción es **Random Forest Classifier**, seleccionado por su robustez y alto rendimiento en la detección de riesgos.")

# Mostrar métricas del modelo (obtenidas del X_test y y_test generados en load_and_preprocess_data)
y_pred_test = model_rf_tiempo.predict(preprocessor.transform(X_test_original))

st.subheader("Métricas de Evaluación del Modelo (en conjunto de prueba):")
accuracy = accuracy_score(y_test_tiempo_original, y_pred_test)
precision = precision_score(y_test_tiempo_original, y_pred_test, zero_division=0) # zero_division=0 para evitar warnings con clase minoritaria
recall = recall_score(y_test_tiempo_original, y_pred_test, zero_division=0)
f1 = f1_score(y_test_tiempo_original, y_pred_test, zero_division=0)

st.metric(label="Accuracy", value=f"{accuracy*100:.2f}%", help="Precisión global del modelo.")
st.metric(label="Recall (Clase 'Con Riesgo')", value=f"{recall*100:.2f}%", help="De todos los proyectos con riesgo real, cuántos fueron detectados.")
st.metric(label="Precision (Clase 'Con Riesgo')", value=f"{precision*100:.2f}%", help="De las predicciones de riesgo, cuántas fueron correctas.")
st.metric(label="F1-Score (Clase 'Con Riesgo')", value=f"{f1*100:.2f}%", help="Equilibrio entre Precision y Recall.")

st.write("---")
st.subheader("Matriz de Confusión (Random Forest en conjunto de prueba):")
cm = confusion_matrix(y_test_tiempo_original, y_pred_test)
df_cm = pd.DataFrame(cm, index=['Real: No Riesgo (0)', 'Real: Con Riesgo (1)'],
                     columns=['Predicción: No Riesgo (0)', 'Predicción: Con Riesgo (1)'])
st.dataframe(df_cm)
st.write(" * **VP (Verdaderos Positivos):** Proyectos con riesgo predichos correctamente.")
st.write(" * **VN (Verdaderos Negativos):** Proyectos sin riesgo predichos correctamente.")
st.write(" * **FP (Falsos Positivos):** Proyectos sin riesgo predichos como con riesgo (Falsa Alarma).")
st.write(" * **FN (Falsos Negativos):** Proyectos con riesgo predichos como sin riesgo (Fallo Crítico).")
st.markdown("---")

# ==============================================================================
# Sección de Importancia de Características
# ==============================================================================
st.header("📈 Importancia de las Características")
st.write("Las siguientes características son las más influyentes para que el modelo Random Forest prediga el riesgo de tiempo de un proyecto.")

# Obtener nombres de las características después del preprocesamiento para la importancia
# Esto es un poco más complejo debido al OneHotEncoder y StandardScaler
# Tendremos que re-crear una X_train_df para mapear los nombres correctamente si los queremos.
# Por simplicidad, usaremos los nombres de las features originales más las categorías expandidas.
# Re-creamos la X_train para obtener los nombres de las columnas procesadas de forma segura.
dummy_X_train = df_simulado[features_list]
preprocessor_dummy = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])
preprocessor_dummy.fit(dummy_X_train) # Ajustar el preprocesador una vez
processed_feature_names_for_importance = numeric_features + list(preprocessor_dummy.named_transformers_['cat'].get_feature_names_out(categorical_features))


feature_importances_rf = pd.Series(model_rf_tiempo.feature_importances_, index=processed_feature_names_for_importance)
feature_importances_rf = feature_importances_rf.sort_values(ascending=False)

st.bar_chart(feature_importances_rf)
st.write("Estas variables son clave para entender por qué un proyecto podría sufrir retrasos. Prestar atención a ellas puede ayudar a la gestión proactiva.")

st.markdown("---")
st.markdown("Desarrollado con ❤️ por tu Asistente de IA para Constructora Hidráulica del Sur S.A.")
st.markdown("Fecha de generación: " + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))