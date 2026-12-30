import tempfile
from langchain_community.document_loaders import PyPDFLoader,PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

# read all pdf inside a directory
def process_all_pdfs(uploaded_file):
    all_documents=[]
    failed_files=[]
    for file in uploaded_file:
        print(f"Processing file : {file.name}")
        try:
            with tempfile.NamedTemporaryFile(suffix='.pdf',delete=False) as temp_file:
                temp_file.write(file.getvalue())
                temp_path=temp_file.name
                loader=PyMuPDFLoader(str(temp_path))
                documents=loader.load()

                if not documents:
                    raise ValueError("No pages extracted")
                
                for doc in documents:
                    doc.metadata['source_file']=file.name
                    doc.metadata['file_type']="pdf"
                all_documents.extend(documents)

        except Exception as e:
            failed_files.append({
                "file_name": file.name,"error": str(e)})
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)  

    return all_documents,failed_files

# chunking
def chunk_pdfs(documents,chunk_size=1000,chunk_overlap=200):
    chunk_splitter=RecursiveCharacterTextSplitter(separators=['\n',' ','',"\n\n"],chunk_size=chunk_size,chunk_overlap=chunk_overlap,length_function=len)
    split_doc=chunk_splitter.split_documents(documents)
    return split_doc