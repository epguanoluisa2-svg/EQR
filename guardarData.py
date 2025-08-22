import pandas as pd
import psycopg2
from sqlalchemy import create_engine
import gzip
import nltk
nltk.download('punkt_tab')
# Ruta al archivo de datos comprimido
data_path = 'MedMentions/full/data/corpus_pubtator.txt.gz'

# Leer y descomprimir el archivo de datos
data = []
with gzip.open(data_path, 'rt', encoding='utf-8') as file:
    for line in file:
        if line.strip():
            parts = line.strip().split('\t')
            if len(parts) == 3:
                pmid, type_, text = parts
                data.append([pmid, type_, text])
            elif len(parts) == 6:
                pmid, start, end, mention, sem_type, entity_id = parts
                data.append([pmid, start, end, mention, sem_type, entity_id])

# Convertir a DataFrame
columns = ['PMID', 'Inicio', 'Fin', 'Mention', 'SemanticTypeID', 'EntityID']
df = pd.DataFrame(data, columns=columns)

# Conectar a la base de datos PostgreSQL usando psycopg2
connection = psycopg2.connect(
    user="postgres",
    password="password",
    host="localhost",
    port="5432",
    database="corpus"
)

# Crear un motor SQLAlchemy usando la conexión psycopg2
engine = create_engine('postgresql+psycopg2://postgres:password@localhost:5432/corpus')

# Almacenar los datos en la base de datos
df.to_sql('medmentions', con=engine, if_exists='replace', index=False)

print("Datos cargados exitosamente")