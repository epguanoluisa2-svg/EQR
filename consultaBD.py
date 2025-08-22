import pandas as pd
from sqlalchemy import create_engine
from transformers import pipeline
import networkx as nx
from itertools import combinations
from transformers import BertTokenizer, BertForTokenClassification, pipeline
import nltk
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
import string
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ThreadPoolExecutor

# Función para encontrar palabras similares basadas en la similitud de coseno
def find_similar_words(embedding, all_embeddings, all_words, top_n=5):
    similarities = cosine_similarity([embedding], all_embeddings)[0]
    similar_indices = similarities.argsort()[-top_n:][::-1]
    similar_words = [(all_words[i], similarities[i]) for i in similar_indices]
    return similar_words

# Función para extraer entidades de un texto usando un modelo de NER
def extract_entities(text, nlp):
    entities = nlp(text)
    words = []
    for entity in entities:
        if entity['word'].startswith('##'):
            words[-1] += entity['word'][2:]
        else:
            words.append(entity['word'])
    return words

# Función para filtrar entidades no relevantes
def filter_entities(entities):
    stop_words = set(stopwords.words('english'))
    punctuation = set(string.punctuation)
    filtered_entities = [entity for entity in entities if entity.lower() not in stop_words and entity not in punctuation]
    return filtered_entities

# Función para generar embeddings para una lista de sinónimos
def generate_embeddings(synonyms, tokenizer, model, max_length=128):
    embeddings = []
    for synonym in synonyms:
        inputs = tokenizer(synonym, return_tensors='pt', truncation=True, max_length=max_length)
        outputs = model(**inputs)
        embeddings.append(outputs.logits.mean(dim=1).squeeze().detach().numpy())
    return embeddings

# Función para combinar embeddings mediante concatenación, promedio o producto
def combine_embeddings(embeddings, method='average'):
    if method == 'concatenate':
        return np.concatenate(embeddings)
    elif method == 'average':
        return np.mean(embeddings, axis=0)
    elif method == 'product':
        return np.prod(embeddings, axis=0)
    else:
        raise ValueError("Método de combinación no soportado")

# Función para buscar por EntityID
def buscar_por_entity_id(entity_id):
    query = """
    SELECT "PMID", "Mention"
    FROM medmentions
    WHERE "EntityID" = %s
    """
    df = pd.read_sql(query, engine, params=(entity_id,))
    cuis = list(zip(df["PMID"], df["Mention"]))
    return cuis

def get_synonyms(entity):
    query = """
    SELECT "PMID", "Mention", "EntityID"
    FROM medmentions
    WHERE "Mention" = %s
    """
    df = pd.read_sql(query, engine, params=(entity,))
    synonyms = list(zip(df["EntityID"], df["Mention"]))
    return synonyms

# Función para desambiguar conceptos en un texto
def disambiguate_concepts(text, tokenizer, model, nlp, method='average', max_length=128):
    entities = extract_entities(text, nlp)
    filtered_entities = filter_entities(entities)
    disambiguated_entities = {}
    cui_mapping = {}
    with ThreadPoolExecutor() as executor:
        futures = {executor.submit(get_synonyms, entity): entity for entity in filtered_entities}
        for future in futures:
            entity = futures[future]
            synonyms = future.result()
            results = buscar_por_entity_id(synonyms[0][0])
            if results:
                cuis, names = zip(*results)
                embeddings = generate_embeddings(names, tokenizer, model, max_length)
                combined_embedding = combine_embeddings(embeddings, method)
                disambiguated_entities[entity] = combined_embedding
                cui_mapping[entity] = cuis[0]  # Assuming the first CUI is the most relevant
    return disambiguated_entities, cui_mapping

# Crear el motor de SQLAlchemy
engine = create_engine('postgresql+psycopg2://postgres:password@localhost:5432/corpus')

# Función para buscar por mención
def buscar_por_mention(mention):
    query = """
    SELECT "PMID", "Mention", "EntityID"
    FROM medmentions
    WHERE "Mention" = %s
    """
    df = pd.read_sql(query, engine, params=(mention,))
    return df

# Función para desambiguar entidades
def desambiguar_entidades(df):
    grouped = df.groupby(['PMID', 'EntityID']).size().reset_index(name='counts')
    desambiguated = grouped.loc[grouped.groupby('PMID')['counts'].idxmax()]
    return desambiguated

# Función para crear el grafo general
def crear_grafo_general():
    query = """
    SELECT "PMID", "Mention", "EntityID"
    FROM medmentions
    """
    df = pd.read_sql(query, engine)
    G = nx.Graph()
    for _, row in df.iterrows():
        G.add_node(row['Mention'], entity_id=row['EntityID'])
        G.add_edge(row['PMID'], row['Mention'])
    return G

# Función para crear un subgrafo basado en una frase
def crear_subgrafo(frase, tokenizer, model, nlp):
    disambiguated_entities, cui_mapping = disambiguate_concepts(frase, tokenizer, model, nlp, method='average', max_length=128)
    G = crear_grafo_general()
    subgraph_nodes = [entity for entity in disambiguated_entities.keys()]
    subgraph = G.subgraph(subgraph_nodes)
    return subgraph

if __name__ == '__main__':
    tokenizer = BertTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    model = BertForTokenClassification.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    nlp = pipeline("ner", model=model, tokenizer=tokenizer)
    
    frase = "The patient suffered a cerebral infarction after surgery."
    subgraph = crear_subgrafo(frase, tokenizer, model, nlp)
    print("Nodos del subgrafo:", subgraph.nodes())
    print("Aristas del subgrafo:", subgraph.edges())