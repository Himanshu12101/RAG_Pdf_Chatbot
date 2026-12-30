import os
import chromadb
from sklearn.metrics.pairwise import cosine_similarity
import uuid
from chromadb.config import Settings
from typing import Any,Tuple,Dict,List
import numpy as np
from embeddings import EmbeddingManager



class VectorStore:
    # manage document embeddings in a chromaDB vector store
    def __init__(self,collection_name:str="pdf_documents",persist_directory:str="../data/vector_store"):
        #initialize the vector store
        self.collection_name=collection_name
        self.persist_directory=persist_directory
        self.client=None
        self.collection=None    
        self._initialize_store()

    def _initialize_store(self):
        # initialize chromaDB client and collection
        try:
            # create persisent db client
            os.makedirs(self.persist_directory,exist_ok=True)
            self.client=chromadb.PersistentClient(path=self.persist_directory)

            self.collection=self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description":"Pdf document embedding for RAG"}
            )
            print(f"Vector store initialized. Collection name : {self.collection_name}")
            print(f"Existing document in collection : {self.collection.count()}")
        except Exception as e:
            print(f"Error initializing vector store : {e}")
            raise

    def add_documents(self,documents:List[Any],embeddings:np.ndarray):
        # add documnets and their embeddings to vector store
        if (len(documents)!=len(embeddings)):
            raise ValueError("Length of document must be equal to length of embeddings")
        print(f"Adding {len(documents)} documents to vector store...")

        # prepare data for chromaDB
        ids=[]
        metadatas=[]
        documents_texts=[]
        embeddings_lists=[]

        for i,(doc,embedding) in enumerate(zip(documents,embeddings)):
            # generate unique id
            doc_id=f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            # preparing metadata
            metadata=dict(doc.metadata)
            metadata["doc_index"]=i
            metadata["content_length"]=len(doc.page_content)
            metadatas.append(metadata)

            # document content
            documents_texts.append(doc.page_content)

            #embedding
            embeddings_lists.append(embedding.tolist())

        # add to collection
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings_lists,
                metadatas=metadatas,
                documents=documents_texts
            )
        except Exception as e:
            print(f"error adding document to vector store : {e}")
            raise

class RAGRetriever:
    # handle query based retrievel from vector store
    def __init__(self,vector_store:VectorStore,embedding_manager=EmbeddingManager):
        # initialize the retriever
        self.vector_store=vector_store
        self.embedding_manager=embedding_manager

    def retrieve(self,query:str,top_k:int=5,score_threshold:float=0.0)->List[Dict[str,Any]]:
        # retreive relevant document for a query
        print(f"Retreiving document for query : {query}")
        print(f"Top k : {top_k}. Score Threshold : {score_threshold}")

        # generate query embedding
        query_embedding=self.embedding_manager.generate_embedding([query])[0]

        # search in vector store
        try:
            result=self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            #process_result
            retrieved_docs=[]
            if result['documents'] and result['documents'][0]:
                documents=result['documents'][0]
                metadatas=result['metadatas'][0]
                ids=result['ids'][0]
                distances=result['distances'][0]

                for i,(doc_id,document,metadata,distance) in enumerate(zip(ids,documents,metadatas,distances)):
                    # convert distance to similarity score (ChromaDB uses cosine distance)
                    similarity_score=1-distance
                    if(similarity_score>=score_threshold):
                        retrieved_docs.append({
                            'id':doc_id,
                             'content':document,
                             'metadata':metadata,
                             'similarity_score':similarity_score,
                             'distance':distance,
                             'rank':i+1
                        })

                print(f"Retrieved {len(retrieved_docs)} documents after filtering")
            else:
                print("No documet found")
            return retrieved_docs
        except Exception as e:
            print(f'Error during retrieval : {e}')
            return []
