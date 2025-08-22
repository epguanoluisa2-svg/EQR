import flet as ft
import matplotlib.pyplot as plt
import networkx as nx
from io import BytesIO
from PIL import Image
from practicaMed import buscar_terminos_coseno
import base64

def main(page: ft.Page):
    page.title = "Análisis de Textos Biomédicos"
    page.vertical_alignment = ft.MainAxisAlignment.CENTER

    def on_submit(e):
        frase = input_text.value
        resultado, pagerank_resultado, subgrafo_fig = buscar_terminos_coseno(frase)
        
        # Mostrar resultados de similitud de coseno en una tabla
        pagerank_table.rows.clear()
        for index, row in pagerank_resultado.iterrows():
            pagerank_table.rows.append(
                ft.DataRow(cells=[
                    ft.DataCell(ft.Text(row['Mention'])),
                    ft.DataCell(ft.Text(str(row['PageRankScore']))),
                    ft.DataCell(ft.Text(row['PMID'])),
                    ft.DataCell(ft.Text(row['SemanticTypeID'])),
                    ft.DataCell(ft.Text(row['EntityID']))
                ])
            )
        
        # Dibujar subgrafo y mostrar en la interfaz
        subgrafo_canvas = BytesIO()
        subgrafo_fig.savefig(subgrafo_canvas, format='png')
        subgrafo_canvas.seek(0)
        subgrafo_img.src_base64 = base64.b64encode(subgrafo_canvas.getvalue()).decode('utf-8')
        
        page.update()

    input_text = ft.TextField(label="Ingrese texto biomédico", multiline=True, width=600)
    submit_button = ft.ElevatedButton(text="Analizar", on_click=on_submit)
    pagerank_table = ft.DataTable(
        columns=[
            ft.DataColumn(label=ft.Text("Mention")),
            ft.DataColumn(label=ft.Text("PageRankScore")),
            ft.DataColumn(label=ft.Text("PMID")),
            ft.DataColumn(label=ft.Text("SemanticTypeID")),
            ft.DataColumn(label=ft.Text("EntityID"))
        ],
        rows=[]
    )
    subgrafo_img = ft.Image(src="", width=600, height=360)

    page.add(
        ft.Column([
            ft.Text("Sistema de Análisis de Textos Biomédicos", size=24, weight="bold"),
            ft.Row([
                ft.Column([
                    input_text,
                    submit_button
                ], alignment=ft.MainAxisAlignment.START, width=300),
                ft.Column([
                    ft.Text("PageRank:"),
                    ft.Container(
                        content=ft.ListView(
                            controls=[pagerank_table],
                            expand=1,
                            spacing=10,
                            padding=10,
                            auto_scroll=True
                        ),
                        width=900,
                        height=300  # Ajusta la altura según sea necesario
                    ),
                    ft.Text("Subgrafo:"),
                    subgrafo_img
                ], alignment=ft.MainAxisAlignment.START, width=900)
            ], alignment=ft.MainAxisAlignment.CENTER)
        ], alignment=ft.MainAxisAlignment.CENTER)
    )

ft.app(target=main)