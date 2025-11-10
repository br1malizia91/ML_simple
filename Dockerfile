# Usa l'immagine Python ufficiale
FROM python:3.11-slim

# Imposta la cartella di lavoro dentro il container
WORKDIR /app

# Copia i file del progetto nel container
COPY . /app

# Installa le dipendenze
RUN pip install --no-cache-dir -r requirements.txt

# Comando di default quando il container parte
CMD ["python", "main.py"]
