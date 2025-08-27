# Imagen base con Python
FROM python:3.10-slim

# Crear carpeta de trabajo
WORKDIR /app

# Copiar dependencias
COPY requirements.txt .

# Instalar dependencias
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el script y dataset
COPY . .

# Comando por defecto: ejecutar el script
CMD ["python", "bike_sharing_workflow.py"]
