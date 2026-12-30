from pdf_chatbot_rag.vector_store import VectorStore
from pdf_chatbot_rag.embeddings import EmbeddingManager
from typing import Any,Tuple,Dict,List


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
