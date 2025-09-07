import os

from dotenv import load_dotenv
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from pyvis.network import Network
from langchain_neo4j import Neo4jGraph

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
llm_transformer = LLMGraphTransformer(llm=llm)

graph = Neo4jGraph(refresh_schema=False)

text = """
Sumanth Damma, born in 2000, is a Software Engineer. 
He completed his bachelor's degree in computer science from Insitute of Aeronautical Engineering. 
He worked at Droame, and currently working at Arista Networks. 
He has a sister named Jyoshna Damma, born in 1996. 
His sister completed bachelor's in computer science from Sri Indu College.
"""

documents = [Document(page_content=text)]
graph_documents = llm_transformer.convert_to_graph_documents(documents)
# print(f"Nodes:{graph_documents[0].nodes}")
# print(f"Relationships:{graph_documents[0].relationships}")

graph.add_graph_documents(graph_documents)

def visualize_graph(graph_document):

    net = Network(height="1200px", width="100%", directed=True, 
                  notebook=False, bgcolor="#222222", font_color="white")
    
    nodes = graph_document.nodes
    relationships = graph_document.relationships

    for node in nodes:
        try:
            if (node.id == "Sumanth Damma"):
                net.add_node(node.id, label=node.id, shape="image", title=node.type, group=node.type, image="./images/myImage.jpeg")
            else:
                net.add_node(node.id, label=node.id, title=node.type, group=node.type)
        except:
            continue

    for rel in relationships:
        try:
            net.add_edge(rel.source.id, rel.target.id, label=rel.type)
        except:
            continue
        
    net.set_options("""
            {
                "physics": {
                    "forceAtlas2Based": {
                        "gravitationalConstant": -100,
                        "centralGravity": 0.01,
                        "springLength": 200,
                        "springConstant": 0.08
                    },
                    "minVelocity": 0.75,
                    "solver": "forceAtlas2Based"
                }
            }
            """)
    
    output_file = "Knowledge_graph.html"
    net.save_graph(output_file)
    
visualize_graph(graph_documents[0])