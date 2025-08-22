import nltk
import networkx as nx
import matplotlib.pyplot as plt
from src.components.similitudCoseno import calcular_similitud_coseno
from src.components.grafos import crear_grafo_general, crear_subgrafo
from src.components.pageRank import calcular_pagerank
from src.components.extraBiomedic import obtener_menciones_db, crear_dataframe_menciones_similares, extraer_palabras_biomedicas


# Descargar datos de NLTK si es la primera vez
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

def dibujar_subgrafo_dirigido(subgrafo, nodo_principal):
    subgrafo_dirigido = nx.DiGraph()
    for nodo in subgrafo.nodes():
        subgrafo_dirigido.add_node(nodo)
        if nodo != nodo_principal:
            subgrafo_dirigido.add_edge(nodo_principal, nodo)
    fig = plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(subgrafo_dirigido, seed=42)
    nx.draw(subgrafo_dirigido, pos, with_labels=True, node_size=3000, node_color="skyblue", font_size=10, font_weight="bold", arrows=True)
    return fig

def buscar_terminos_coseno(frase):
    menciones_db = obtener_menciones_db()
    grafo_general = crear_grafo_general(menciones_db)
    print(f"Número de nodos en el grafo general: {grafo_general.number_of_nodes()}")
    similitudes, tfidf_matrix = calcular_similitud_coseno(frase, menciones_db)
    menciones_similares = sorted(zip(menciones_db, similitudes), key=lambda x: x[1], reverse=True)
    top_menciones = menciones_similares[:50]
    df = crear_dataframe_menciones_similares(top_menciones)
    subgrafo = crear_subgrafo(grafo_general, top_menciones, tfidf_matrix, menciones_db)
    df_pagerank = calcular_pagerank(subgrafo, menciones_db)
    
    nodo_principal = df_pagerank.iloc[0]['Mention']
    fig = dibujar_subgrafo_dirigido(subgrafo, nodo_principal)
    palabras_biomedicas = extraer_palabras_biomedicas(frase, menciones_db)
    print("Palabras biomédicas encontradas en la frase:", palabras_biomedicas)
    return df, df_pagerank, fig if not df.empty else "No se encontraron coincidencias relevantes."