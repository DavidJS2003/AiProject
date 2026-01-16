import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Importamos librerías de ML
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import GridSearchCV


# FUNCIONES DE LIMPIEZA DE TEXTO (NLP MEJORADO)
def limpiar_texto(text_series):
    """
    Limpia el texto eliminando emojis, puntuación y convirtiendo a minúsculas.
    Esto mejora la calidad del análisis NLP.
    """
    def clean(text):
        if pd.isna(text): return ""
        text = str(text).lower()
        # Eliminar caracteres especiales y emojis (dejamos solo letras y números básicos)
        text = re.sub(r'[^\w\s]', '', text) 
        return text

    return text_series.apply(clean)

# Definimos STOP WORDS mixtas Español + Inglés para Airbnb Madrid
stop_words_mix = [
    
    'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las', 'por', 'un', 'para', 
    'con', 'no', 'una', 'su', 'al', 'lo', 'como', 'más', 'pero', 'sus', 'le', 'ya', 'o', 
    'este', 'esta', 'son', 'mi', 'tu', 'te', 'ti', 'muy', 'sin', 'sobre', 'mi',
    
    'the', 'and', 'in', 'of', 'to', 'with', 'a', 'is', 'for', 'on', 'at', 'by', 'from', 
    'this', 'that', 'it', 'as', 'be', 'are', 'was', 'or', 'an', 'will', 'my', 'your',
    
    'madrid', 'spain'
]

# Cargamos los datos
print("1. Cargando y procesando datos...")
df = pd.read_csv('listings.csv')

# datos sucios antes de limpiarlos 
df_raw_sample = df[['id', 'name', 'price', 'neighbourhood_group', 'room_type']].head(50).copy()

# Quitamos los precios 
df = df.dropna(subset=['price'])
df['name'] = df['name'].fillna('')


#Generacion de graficas con los outliers
print("Generando gráfica de distribución original...")
plt.figure(figsize=(12, 5))

# Histograma
plt.subplot(1, 2, 1)
sns.histplot(df['price'], bins=50, color='red', kde=True)
plt.title('Distribución de Precios (Original)')
plt.xlabel('Precio (€)')

# Boxplot
plt.subplot(1, 2, 2)
sns.boxplot(x=df['price'], color='red')
plt.title('Detectando Outliers (Original)')

plt.tight_layout()
plt.savefig('distribucion_antes.png')
plt.close()


# Limpieza de Outliers
print("Limpiando outliers con método IQR...")
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

filas_antes = len(df)
df = df[(df['price'] >= limite_inferior) & (df['price'] <= limite_superior)]
filas_despues = len(df)

print(f"Eliminados {filas_antes - filas_despues} registros extremos.")

# Guardamos una muestra de los datos limpios para la Web
df_clean_sample = df[['id', 'name', 'price', 'neighbourhood_group', 'room_type']].head(50).copy()

# Generaciond e grafica con lso datos limpios sin outliers
print("Generando gráfica de distribución limpia...")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['price'], bins=50, color='green', kde=True)
plt.title('Distribución de Precios (Limpia)')
plt.xlabel('Precio (€)')

plt.subplot(1, 2, 2)
sns.boxplot(x=df['price'], color='green')
plt.title('Sin Outliers Extremos')

plt.tight_layout()
plt.savefig('distribucion_despues.png')
plt.close()

# 5.Preparacion de pipeline
features_num = ['minimum_nights', 'availability_365', 'number_of_reviews']
features_cat = ['neighbourhood_group', 'room_type']
features_text = 'name'

X = df[features_num + features_cat + [features_text]]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Pipeline específico para el texto
text_pipeline = Pipeline([
    ('cleaner', FunctionTransformer(limpiar_texto, validate=False)), 
    ('tfidf', TfidfVectorizer(
        max_features=1000,          
        stop_words=stop_words_mix,  
        ngram_range=(1, 2),         
        min_df=2                   
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), features_num),
        ('cat', OneHotEncoder(handle_unknown='ignore'), features_cat),
        ('nlp', text_pipeline, features_text) 
    ]
)


# 6. Torneo de modelos
print("\n2. Iniciando Torneo de Modelos...")
param_grid = {
    'n_estimators': [20, 50]
}

# Modelos
modelos = {
    'Random Forest': GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    ),
    'Gradient Boosting': GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid,
        cv=5,
        scoring='r2'
    ),
    'Ridge Regression': Ridge(),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42)
}

resultados = []
mejor_modelo = None
menor_error = float('inf')
mejor_nombre = ""

for nombre, algoritmo in modelos.items():
    print(f"   Entrenando -> {nombre}...")
    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', algoritmo)])
    pipe.fit(X_train, y_train)
    if isinstance(algoritmo, GridSearchCV):
        best_n = algoritmo.best_params_['n_estimators']
        best_score = algoritmo.best_score_
        print(f"Mejor n_estimators: {best_n} (CV R2: {best_score:.4f})")
    y_pred = pipe.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    resultados.append({
        'Modelo': nombre, 
        'MAE': mae, 
        'R2': r2_score(y_test, y_pred), 
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred))
    })
    
    if mae < menor_error:
        menor_error = mae
        mejor_modelo = pipe
        mejor_nombre = nombre

print(f"\nGANADOR: {mejor_nombre} (MAE: {menor_error:.2f}€)")


# Guardado final 
joblib.dump(mejor_modelo, 'modelo_airbnb.pkl')

# Gráfica del Torneo
plt.figure(figsize=(10, 6))
sns.barplot(data=pd.DataFrame(resultados).sort_values('MAE'), x='MAE', y='Modelo', palette='viridis')
plt.title('Resultados del Torneo')
plt.tight_layout()
plt.savefig('grafica_torneo.png')
plt.close()

# Gráfica de Predicción
y_pred_ganador = mejor_modelo.predict(X_test)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred_ganador, alpha=0.5, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title(f'Precisión de {mejor_nombre}')
plt.xlabel('Real')
plt.ylabel('Predicho')
plt.savefig('grafica_prediccion.png')
plt.close()

# Info para la App
info_modelo = {
    'ganador': mejor_nombre,
    'resultados_torneo': pd.DataFrame(resultados),
    'mae': menor_error,
    'r2': r2_score(y_test, y_pred_ganador),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ganador)),
    'feature_importance': None,
    # Datos para la pestaña de limpieza
    'datos_sucios': df_raw_sample,
    'datos_limpios': df_clean_sample,
    'registros_eliminados': filas_antes - filas_despues
}

# Intentar sacar feature importance 
try:
    regressor = mejor_modelo.named_steps['regressor']
    if hasattr(regressor, 'feature_importances_'):
        cols_num = features_num
        cols_cat = mejor_modelo.named_steps['preprocessor'].transformers_[1][1].get_feature_names_out(features_cat)
        cols_nlp = mejor_modelo.named_steps['preprocessor'].transformers_[2][1].named_steps['tfidf'].get_feature_names_out()
        
        all_names = np.concatenate([cols_num, cols_cat, cols_nlp])
        imps = regressor.feature_importances_
        
        if len(all_names) == len(imps):
            info_modelo['feature_importance'] = pd.DataFrame({'Variable': all_names, 'Importancia': imps}).sort_values('Importancia', ascending=False).head(20)
except Exception as e:
    print(f"No se pudo extraer la importancia detallada de variables ({e})")

joblib.dump(info_modelo, 'info_modelo.pkl')
print("Entrenamiento completado archivos generados correctamente.")