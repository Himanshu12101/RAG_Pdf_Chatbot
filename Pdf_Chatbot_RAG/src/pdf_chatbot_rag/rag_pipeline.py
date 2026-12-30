from langchain_groq import ChatGroq
import os 
from dotenv import load_dotenv
load_dotenv()

# initialize the groq LLM
groq_api_key=os.getenv("GROQ_API_KEY")
llm=ChatGroq(groq_api_key=groq_api_key,model='openai/gpt-oss-120b',temperature=0.1,max_tokens=2048,reasoning_effort="medium")

def rag_advanced(query,retriever,llm,top_k=5,min_score=0.2,return_context=False):
    # return answer,source,confidence score,and optionally full context
    results=retriever.retrieve(query,top_k=top_k,score_threshold=min_score)
    if not results:
            return {'answer':'no relevant context found','source':[],'confidence':0.0,'context':''}

    #prepare context and source
    context="\n".join([doc['content'] for doc in results])
    sources=[{
          'source':doc['metadata'].get('source_file',doc['metadata'].get('source','unknown')),
          'page':doc['metadata'].get('page','unknown'),
        #   'score':doc['similarity_score'],
        #   'preview':doc['content'][:200]+"..."
    } for doc in results]
    confidence=max([doc['similarity_score'] for doc in results])

    # generate answer
    prompt = f"""Use the following context to answer the question concisely. Context: {context} Question: {query} Answer:"""
    response=llm.invoke([prompt.format(context=context,query=query)])
    output={
         'answer':response.content,
         'source':sources,
         'confidence':confidence
    }
    if return_context:
          output['context']=context
    return output
