"""Vector store creation and management"""
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def create_vectorstore(documents_path: str = "data/documents", output_path: str = "data/vectorstore"):
    """Create FAISS vector store from documents"""
    
    print("Loading documents...")
    
    # Load documents
    loader = DirectoryLoader(
        documents_path,
        glob="**/*.txt",
        loader_cls=TextLoader
    )
    documents = loader.load()
    
    if not documents:
        print("No documents found. Creating sample document...")
        # Create sample document
        sample_doc = """
        Company Overview:
        Our company specializes in AI and machine learning solutions for enterprise clients.
        We have been in business since 2020 and serve clients across Europe.
        
        Product Lines:
        1. AgenticMind - Autonomous research assistant
        2. DataInsight - Business analytics platform
        3. SmartVision - Computer vision solutions
        
        Key Metrics Q3 2024:
        - Revenue: €2.5M
        - Customer count: 150
        - Employee count: 45
        - Customer satisfaction: 4.8/5
        """
        
        with open(f"{documents_path}/sample.txt", "w") as f:
            f.write(sample_doc)
        
        documents = loader.load()
    
    print(f"Loaded {len(documents)} documents")
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(documents)
    
    print(f"Split into {len(splits)} chunks")
    
    # Create embeddings
    embeddings = OpenAIEmbeddings()
    
    # Create vector store
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    # Save
    os.makedirs(output_path, exist_ok=True)
    vectorstore.save_local(output_path)
    
    print(f"✅ Vector store created at {output_path}")
    
    return vectorstore


def add_documents_to_vectorstore(
    new_documents_path: str,
    vectorstore_path: str = "data/vectorstore"
):
    """Add new documents to existing vector store"""
    
    # Load existing vectorstore
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        vectorstore_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    # Load new documents
    loader = DirectoryLoader(
        new_documents_path,
        glob="**/*.txt",
        loader_cls=TextLoader
    )
    documents = loader.load()
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(documents)
    
    # Add to vectorstore
    vectorstore.add_documents(splits)
    
    # Save
    vectorstore.save_local(vectorstore_path)
    
    print(f"✅ Added {len(splits)} new chunks to vector store")
    
    return vectorstore


if __name__ == "__main__":
    # Create vector store when run directly
    create_vectorstore()