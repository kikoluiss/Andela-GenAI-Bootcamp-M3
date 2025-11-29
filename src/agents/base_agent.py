import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langfuse.langchain import CallbackHandler
from langfuse_init import get_langfuse

from dotenv import load_dotenv

load_dotenv()

class BaseRAGAgent:
    def __init__(self, data_path:str, index_path: str=None, persist: bool=False, k:int=4):
        self.data_path = data_path
        self.index_path = index_path
        self.persist = persist
        self.k = k

        self.embedding_model = os.getenv("RAG_EMBEDDING_MODEL")
        self.llm_model = os.getenv("RAG_LLM_MODEL")

        self.emb = HuggingFaceEmbeddings(
            model_name=self.embedding_model
        )

        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None

        self.langfuse = get_langfuse()
        self.callback = CallbackHandler()

    def _load_documents(self):
        loader = DirectoryLoader(self.data_path, glob="**/*", loader_cls=TextLoader)
        return loader.load()

    def build(self):
        docs = self._load_documents()
        if len(docs) == 0:
            raise ValueError(f"No documents found in {self.data_path}.")

        if self.index_path and os.path.exists(self.index_path):
            self.vectorstore = FAISS.load_local(self.index_path, self.emb, allow_dangerous_deserialization=True)
        else:
            self.vectorstore = FAISS.from_documents(docs, self.emb)
            if self.index_path and self.persist:
                self.vectorstore.save_local(self.index_path)

        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.k})

        llm = ChatOpenAI(model=self.llm_model, temperature=0, callbacks=[self.callback])
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.retriever,
            callbacks=[self.callback]
        )

    def run(self, query: str) -> str:
        if not self.qa_chain:
            self.build()

        with self.langfuse.start_as_current_span(
            name="rag_agent_query",
            input={"query": query, "agent": self.__class__.__name__}
        ) as trace:
            answer = self.qa_chain.invoke(query)
            trace.update(output={"answer": answer})
            return answer
