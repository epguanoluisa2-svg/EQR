from transformers import BertTokenizer, BertForTokenClassification, pipeline
import torch
import numpy as np
import requests
from nltk.corpus import stopwords
import string
import nltk
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
import networkx as nx
from googletrans import Translator
import asyncio

# Descargar stopwords si no están disponibles
nltk.download('stopwords')

# Función para encontrar palabras similares basadas en la similitud de coseno
def find_similar_words(embedding, all_embeddings, all_words, top_n=5):
    similarities = cosine_similarity([embedding], all_embeddings)[0]
    similar_indices = similarities.argsort()[-top_n:][::-1]
    similar_words = [(all_words[i], similarities[i]) for i in similar_indices]
    return similar_words

# Función para obtener sinónimos de un concepto usando UMLS API
def get_synonyms(entity, api_key):
    url = f"https://uts-ws.nlm.nih.gov/rest/search/current?string={entity}&apiKey={api_key}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        if data['result']['results']:
            return [(result['ui'], result['name']) for result in data['result']['results']]
    return []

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

# Función para desambiguar conceptos en un texto
# ...existing code...

# Función para generar el embedding de una frase completa
def generate_sentence_embedding(text, tokenizer, model, max_length=128):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=max_length)
    outputs = model(**inputs)
    return outputs.logits.mean(dim=1).squeeze().detach().numpy()

# Función para desambiguar conceptos en un texto
def disambiguate_concepts(text, tokenizer, model, api_key, nlp, method='average', max_length=128):
    entities = extract_entities(text, nlp)
    filtered_entities = filter_entities(entities)
    disambiguated_entities = {}
    cui_mapping = {}
    sentence_embedding = generate_sentence_embedding(text, tokenizer, model, max_length)
    
    with ThreadPoolExecutor() as executor:
        futures = {executor.submit(get_synonyms, entity, api_key): entity for entity in filtered_entities}
        for future in futures:
            entity = futures[future]
            synonyms = future.result()
            if synonyms:
                print(f"Sinónimos para '{entity}': {synonyms}")
                cuis, names = zip(*synonyms)
                embeddings = generate_embeddings(names, tokenizer, model, max_length)
                combined_embedding = combine_embeddings(embeddings, method)
                
                # Seleccionar el CUI más relevante basado en la similitud con el embedding de la frase completa
                similarities = cosine_similarity([sentence_embedding], embeddings)[0]
                most_relevant_index = similarities.argmax()
                most_relevant_cui = cuis[most_relevant_index]
                most_relevant_name = names[most_relevant_index]
                similarity = similarities[most_relevant_index]
                
                disambiguated_entities[entity] = combined_embedding
                cui_mapping[entity] = most_relevant_cui
                print(f"Entidad: {entity}, CUI seleccionado: {most_relevant_cui}, Sinónimo más relevante: {most_relevant_name}, Similitud: {similarity:.2f}")
    
    return disambiguated_entities, cui_mapping


# ...existing code...

# Función para generar y mostrar un grafo de entidades y sus relaciones
def plot_graph(entities, embeddings, cui_mapping):
    G = nx.DiGraph()  # Usar DiGraph para grafos dirigidos
    for entity, embedding in zip(entities, embeddings):
        cui = cui_mapping.get(entity, "N/A")
        G.add_node(entity, label=cui)
        similar_words = find_similar_words(embedding, embeddings, entities)
        for similar_word, similarity in similar_words:
            # Agregar aristas dirigidas basadas en la co-ocurrencia de conceptos biomédicos
            G.add_edge(entity, similar_word, weight=round(similarity, 2))  # Redondear a 2 decimales

    # Calcular PageRank
    pagerank = nx.pagerank(G)
    print("PageRank de las entidades:")
    for entity, rank in pagerank.items():
        print(f"Entidad: {entity}, PageRank: {rank}")

    pos = nx.spring_layout(G)
    plt.figure(figsize=(12, 8))
    nx.draw(G, pos, with_labels=True, labels=nx.get_node_attributes(G, 'label'), node_size=3000, node_color="skyblue", font_size=10, font_weight="bold", arrows=True)
    labels = nx.get_edge_attributes(G, 'weight')
    labels = {k: f"{v:.2f}" for k, v in labels.items()}  # Formatear los valores a 2 decimales
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)
    plt.show()

# Función principal
async def main():
    api_key = "c79035c7-5e4e-4071-b043-a3b0884fca0f"
    tokenizer = BertTokenizer.from_pretrained("bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12")
    model = BertForTokenClassification.from_pretrained("bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12")
    nlp = pipeline("ner", model=model, tokenizer=tokenizer)
    translator = Translator()

    while True:
        user_input = input("Ingrese una frase con términos médicos (o 'salir' para terminar): ")
        if user_input.lower() == 'salir':
            break

        # Validar la entrada del usuario
        if len(user_input.split()) < 3:
            print("Por favor, ingrese una frase más larga con términos médicos.")
            continue

        # Traducir la frase al inglés
        translated_input = await translator.translate(user_input, src='es', dest='en')
        translated_text = translated_input.text
        print(f"Frase traducida: {translated_text}")

        disambiguated_entities, cui_mapping = disambiguate_concepts(translated_text, tokenizer, model, api_key, nlp, method='average', max_length=128)
        if not disambiguated_entities:
            print("No se encontraron entidades biomédicas relevantes en la frase.")
            continue

        print("Entidades desambiguadas y sus embeddings:")
        all_words = []
        all_embeddings = []
        for entity, embedding in disambiguated_entities.items():
            print(f"Entidad: {entity}, Embedding: {embedding}")
            all_words.append(entity)
            all_embeddings.append(embedding)

        plot_graph(all_words, all_embeddings, cui_mapping)


if __name__ == '__main__':
    asyncio.run(main())