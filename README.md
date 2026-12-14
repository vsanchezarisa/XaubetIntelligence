# 🏋️‍♂️ Xaubet Intelligence: Sistema Predictivo de Retención e IA Generativa

## 📌 Descripción del Proyecto
Este proyecto es el trabajo final del curso de IA y Big Data. Implementa una solución integral para un centro deportivo con el objetivo de anticipar las posibles bajas de socios (Churn Prediction) a partir de datos demográficos y de comportamiento, y automatizar estrategias de retención personalizadas. 

El valor diferencial de esta arquitectura es la integración de un **modelo predictivo (XGBoost)** con un **motor de IA Generativa en local (Ollama - Gemma 2)** a través de una aplicación web interactiva. Esto permite generar campañas persuasivas de rescate garantizando al 100% la privacidad de los datos de los clientes, ya que ninguna información sensible abandona el equipo.

## ⚙️ Arquitectura de la Solución (Pipeline)

El proyecto está estructurado en 5 fases analíticas y una fase de despliegue:

1. **ETL y Unificación (Notebooks 01 & 02):** Integración de registros históricos de altas/bajas y extracción de logs masivos de accesos diarios mediante `pandas`.
2. **Feature Engineering (Notebook 03):** Creación de variables de comportamiento clave (frecuencia, recencia, distancia al centro, día favorito) y consolidación de la Tabla Base Analítica (ABT).
3. **Machine Learning Predictivo (Notebook 04):** Entrenamiento, validación y exportación de un modelo `XGBoost` optimizado para detectar usuarios en riesgo crítico de abandono.
4. **IA Generativa Prescriptiva (Notebook 05):** Integración con el LLM `gemma2:9b` vía Ollama para redactar correos de retención altamente personalizados según la trayectoria de cada socio.
5. **Despliegue e Interfaz Web (`app_retencion.py`):** Plataforma interactiva en Streamlit con tres módulos: simulador de riesgo individual, análisis de bases de datos masivas por lotes y automatizador masivo de emails de rescate.

## 🛠️ Stack Tecnológico
* **Lenguaje:** Python 3.10+
* **Procesamiento y Análisis:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, XGBoost, Joblib
* **IA Generativa (Local):** Ollama, framework OpenAI (Python), Gemma 2 (9B)
* **Frontend / UI:** Streamlit, Plotly (Gráficos interactivos)
* **Base de Datos & BI:** SQLite, exportaciones en CSV/Excel para Power BI

## 📂 Estructura del Repositorio
```text
├── app/
│   ├── app_retencion.py
│   ├── requirements.txt
│   └── modelo_xgboost.pkl
├── datos_pruebas/
│   ├── prueba_carga_usuarios.csv
├── notebooks/
│   ├── 01_ETL_Unificacion_Datos.ipynb
│   ├── 02_ETL_Maestro_Socios.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Preparacion_y_Modelado.ipynb
│   └── 05_IA_Generativa_Ollama.ipynb
├── .gitignore
└── README.md
```

## 🚀 Cómo ejecutar este proyecto en local
Para garantizar la reproducibilidad y evitar conflictos entre versiones de librerías, la aplicación está configurada para ejecutarse dentro de un Entorno Virtual de Python.

### Requisitos previos:
* Tener Python instalado en el sistema.
* Tener instalado y ejecutándose Ollama con el modelo descargado (ejecutar en terminal: `ollama run gemma2:9b`).

### Pasos de instalación:

1. **Clonar el repositorio y entrar en la carpeta de la app:**
   ```bash
   git clone https://github.com/vsanchezarisa/XaubetIntelligence.git
   cd XaubetIntelligence
   ```

2. **Crear el entorno virtual:**
   ```bash
   python -m venv venv
   ```

3. **Activar el entorno virtual:**
   * En Windows (CMD):
     ```bash
     venv\Scripts\activate.bat
     ```
   * En Windows (PowerShell):
     ```bash
     .\venv\Scripts\Activate.ps1
     ```
     Si da error de permisos, ejecutar antes:
      ```bash
     Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
     ```
   * En Mac/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Instalar las dependencias:**
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r app/requirements.txt
   ```

5. **Ejecutar la plataforma:**
   ```bash
   python -m streamlit run app/app_retencion.py
   ```

💡 Nota: Si es la primera vez que ejecutas Streamlit en tu equipo, la consola te pedirá un correo electrónico. Simplemente presiona la tecla Enter para dejarlo en blanco y saltar ese paso. Se abrirá automáticamente una pestaña en tu navegador web (típicamente en `http://localhost:8501`) con la aplicación funcionando.

---

## 🖥️ Funcionalidades de la Plataforma

La aplicación web está dividida en tres módulos principales diseñados para cubrir todo el flujo de trabajo, desde la simulación de casos concretos hasta la automatización de campañas reales de retención:
<img width="1917" height="906" alt="Captura de pantalla 2026-12-14 120636" src="https://github.com/user-attachments/assets/fb30e3c6-e48a-4ff8-b561-35576fc0e2f1" />

### 1. 🎯 Simulador Individual
Permite simular el perfil de cualquier socio modificando sus características en tiempo real desde el panel lateral (**Edad**, **Días sin venir**, **Ubicación**, **Total de visitas** y **Tipo de Cuota**) para evaluar instantáneamente su probabilidad de baja mediante un indicador visual (*Riesgo de Baja Real*).
* **Acción condicional por IA:** Si el riesgo calculado supera el **65%**, la plataforma activa el plan de recuperación inmediata y habilita el botón para generar un correo personalizado de rescate.
* **Personalización del mensaje:** Desde el panel de configuración de la IA se puede ajustar el **tono del mensaje** (por ejemplo, *Formal y directo* o *Urgente e incentivador*) y el **incentivo a ofrecer** (como una *Sesión gratis con entrenador* o un *15% de descuento el próximo mes*).
<img width="1897" height="847" alt="Captura de pantalla 2026-12-14 120833" src="https://github.com/user-attachments/assets/61b3e871-8b11-420a-b9a9-a35283cf67d5" />


### 2. 📁 Carga Masiva (Análisis por Lotes)
Orientado al uso real en producción, este módulo permite cargar un archivo `.csv` con la base de datos completa de socios del centro deportivo.
* **Validación y procesamiento:** Al subir el archivo, se muestra una vista previa de los primeros registros para verificar que la estructura es correcta antes de procesar toda la tabla con el modelo predictivo.
<img width="1917" height="832" alt="Captura de pantalla 2026-12-14 120917" src="https://github.com/user-attachments/assets/feaf29e2-b061-4e28-ae68-614d1748c11f" />

* **Visualización de resultados:** Tras el cálculo, la aplicación genera una tabla con la probabilidad de baja y el estado asignado a cada usuario, acompañada de un gráfico circular interactivo (*Distribución de Riesgos Real*) que resume el porcentaje de socios en estado **Seguro**, **Riesgo Moderado** y **Riesgo Crítico**.
<img width="1917" height="782" alt="Captura de pantalla 2026-12-14 120941" src="https://github.com/user-attachments/assets/56a78e3f-48e5-4ce8-9abd-2b184a0f06f5" />

* **Exportación:** Permite descargar directamente la lista filtrada de rescate en formato `.csv` (`socios_criticos.csv`).
<img width="1910" height="897" alt="Captura de pantalla 2026-12-14 121002" src="https://github.com/user-attachments/assets/95ed6092-d9a3-48c4-87f0-387ce212bedf" />


### 3. ✉️ Automatización de Rescate (Generador Masivo de Emails)
Cierra el ciclo conectando la predicción con la acción comercial automatizada.
* **Generación por lotes:** Se carga el archivo `.csv` de socios en riesgo crítico descargado en el paso anterior y el motor de IA local redacta de forma automática un correo personalizado para cada uno de ellos, aplicando el tono y la oferta seleccionados en la barra lateral.
* **Descarga del reporte:** Una vez finalizada la generación, se muestran los correos en pantalla y se pueden exportar en un archivo descargable listo para su uso en campañas de envío.
<img width="1917" height="906" alt="Captura de pantalla 2026-12-14 121131" src="https://github.com/user-attachments/assets/6dd5faf7-e630-4362-aae6-a8b9c9232236" />


---
*Proyecto desarrollado como Trabajo Final del curso de IA y Big Data.*
