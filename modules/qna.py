"""
Module pour le système de Questions-Réponses sur documents
Utilise LangChain avec retrieval augmenté (RAG)
"""

import logging
import os
from typing import Dict, Any, List, Optional, Tuple
import re

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.schema import Document
from langchain.prompts import PromptTemplate
# Import conditionnel selon la disponibilité
try:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from langchain_community.llms import Ollama
    from langchain_community.embeddings import HuggingFaceEmbeddings
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Import du module embeddings local
try:
    from .embeddings import EmbeddingsManager
    LOCAL_EMBEDDINGS_AVAILABLE = True
except ImportError:
    LOCAL_EMBEDDINGS_AVAILABLE = False


class DocumentQA:
    """
    Système de Questions-Réponses sur documents avec RAG
    """
    
    def __init__(self, model_type: str = "openai", model_name: str = None, 
                 embedding_type: str = "local", api_key: str = None):
        """
        Initialise le système QA
        
        Args:
            model_type: Type de modèle LLM ("openai", "gemini", "ollama")
            model_name: Nom spécifique du modèle
            embedding_type: Type d'embeddings ("openai", "gemini", "local")
            api_key: Clé API pour les modèles cloud
        """
        self.model_type = model_type.lower()
        self.model_name = model_name or self._get_default_model_name(model_type)
        self.embedding_type = embedding_type.lower()
        self.api_key = api_key or os.getenv(self._get_api_key_env())
        
        self.llm = None
        self.embeddings = None
        self.vectorstore = None
        self.qa_chain = None
        
        self.logger = logging.getLogger(__name__)
        self._initialize_components()
    
    def _get_default_model_name(self, model_type: str) -> str:
        """Retourne le nom de modèle par défaut selon le type"""
        defaults = {
            "openai": "gpt-3.5-turbo",
            "gemini": "gemini-pro",
            "ollama": "llama2"
        }
        return defaults.get(model_type, "gpt-3.5-turbo")
    
    def _get_api_key_env(self) -> str:
        """Retourne la variable d'environnement pour la clé API"""
        if self.model_type == "openai":
            return "OPENAI_API_KEY"
        elif self.model_type == "gemini":
            return "GOOGLE_API_KEY"
        return ""
    
    def _initialize_components(self):
        """Initialise le LLM et les embeddings"""
        try:
            # Initialisation LLM
            self._initialize_llm()
            
            # Initialisation embeddings
            self._initialize_embeddings()
            
            self.logger.info(f"Composants QA initialisés: {self.model_type}/{self.embedding_type}")
            
        except Exception as e:
            self.logger.error(f"Erreur initialisation composants: {str(e)}")
    
    def _initialize_llm(self):
        """Initialise le LLM selon le type choisi"""
        try:
            self.logger.info(f"Initialisation du modèle {self.model_type} avec la clé API: {self.api_key[:5] if self.api_key else 'Aucune clé'}...")
            
            if self.model_type == "openai":
                if not OPENAI_AVAILABLE:
                    raise ImportError("langchain-openai non installé")
                if not self.api_key:
                    raise ValueError("Clé API OpenAI requise")
                
                self.llm = ChatOpenAI(
                    model=self.model_name,
                    openai_api_key=self.api_key,
                    temperature=0.1
                )
                
            elif self.model_type == "gemini":
                self.logger.info("Tentative d'initialisation du modèle Gemini...")
                if not GEMINI_AVAILABLE:
                    error_msg = "Le package langchain-google-genai n'est pas installé"
                    self.logger.error(error_msg)
                    raise ImportError(error_msg)
                
                if not self.api_key:
                    error_msg = "Aucune clé API Google n'a été fournie"
                    self.logger.error(error_msg)
                    raise ValueError(error_msg)
                
                self.logger.info(f"Clé API détectée (début): {self.api_key[:5]}...{self.api_key[-5:] if self.api_key else ''}")
                
                try:
                    # Configuration de l'API Google Generative AI
                    import google.generativeai as genai
                    genai.configure(api_key=self.api_key)
                    
                    # Vérification de la disponibilité du modèle
                    available_models = [m.name for m in genai.list_models()]
                    model_name = self.model_name
                    
                    if f"models/{model_name}" not in available_models:
                        self.logger.warning(f"Modèle {model_name} non trouvé, utilisation de gemini-2.5-pro par défaut")
                        model_name = "gemini-1.5-pro-latest"
                    
                    self.logger.info(f"Initialisation de ChatGoogleGenerativeAI avec le modèle: {model_name}")
                    try:
                        self.llm = ChatGoogleGenerativeAI(
                            model=model_name,
                            google_api_key=self.api_key,
                            temperature=0.2,
                            max_tokens=500,
                            convert_system_message_to_human=True
                        )
                        self.logger.info("ChatGoogleGenerativeAI initialisé avec succès")
                    except Exception as e:
                        self.logger.error(f"Erreur lors de l'initialisation de ChatGoogleGenerativeAI: {str(e)}")
                        raise
                    
                    # Tester la connexion
                    self.llm.invoke("Test de connexion")
                    self.logger.info(f"Modèle Gemini {model_name} initialisé avec succès")
                    
                except Exception as e:
                    self.logger.error(f"Erreur lors de l'initialisation de Gemini: {str(e)}")
                    # Afficher les modèles disponibles pour le débogage
                    try:
                        import google.generativeai as genai
                        genai.configure(api_key=self.api_key)
                        models = [m.name for m in genai.list_models()]
                        self.logger.info(f"Modèles disponibles: {models}")
                    except Exception as debug_e:
                        self.logger.error(f"Impossible de récupérer la liste des modèles: {str(debug_e)}")
                    raise
                
            elif self.model_type == "ollama":
                if not OLLAMA_AVAILABLE:
                    raise ImportError("langchain-community non installé")
                
                self.llm = Ollama(
                    model=self.model_name,
                    temperature=0.1
                )
            
            else:
                raise ValueError(f"Type de modèle non supporté: {self.model_type}")
                
        except Exception as e:
            self.logger.error(f"Erreur initialisation LLM: {str(e)}")
            self.llm = None
    
    def _initialize_embeddings(self):
        """Initialise les embeddings selon le type choisi"""
        try:
            if self.embedding_type == "openai":
                if not OPENAI_AVAILABLE:
                    raise ImportError("langchain-openai non installé")
                if not self.api_key:
                    raise ValueError("Clé API OpenAI requise")
                
                self.embeddings = OpenAIEmbeddings(openai_api_key=self.api_key)
                
            elif self.embedding_type == "gemini":
                if not GEMINI_AVAILABLE:
                    raise ImportError("langchain-google-genai non installé")
                if not self.api_key:
                    raise ValueError("Clé API Google requise")
                
                self.embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/embedding-001",
                    google_api_key=self.api_key
                )
                
            elif self.embedding_type == "local":
                if not LOCAL_EMBEDDINGS_AVAILABLE:
                    raise ImportError("Module embeddings local non disponible")
                
                # Utilisation du gestionnaire d'embeddings local
                self.embeddings_manager = EmbeddingsManager()
                
                # Wrapper pour compatibilité LangChain
                class LocalEmbeddings:
                    def __init__(self, manager):
                        self.manager = manager
                    
                    def embed_documents(self, texts):
                        if not isinstance(texts, list):
                            texts = [texts]
                        return self.manager.create_embeddings(texts).tolist()
                    
                    def embed_query(self, text):
                        return self.manager.create_single_embedding(text).tolist()
                    
                    def __call__(self, text):
                        return self.embed_query(text)
                
                self.embeddings = LocalEmbeddings(self.embeddings_manager)
                
            else:
                raise ValueError(f"Type d'embeddings non supporté: {self.embedding_type}")
                
        except Exception as e:
            self.logger.error(f"Erreur initialisation embeddings: {str(e)}")
            self.embeddings = None
    
    def load_document(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> Dict[str, Any]:
        """
        Charge un document pour le système QA
        
        Args:
            text: Contenu du document
            chunk_size: Taille des chunks
            chunk_overlap: Chevauchement entre chunks
            
        Returns:
            Résultat du chargement
        """
        if not text or not text.strip():
            return {
                "success": False,
                "error": "Texte vide",
                "chunks_count": 0
            }
        
        try:
            # Découpage du document en chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len
            )
            
            chunks = text_splitter.split_text(text)
            documents = [Document(page_content=chunk) for chunk in chunks]
            
            # Création du vectorstore
            if self.embeddings and self.llm:
                self.vectorstore = FAISS.from_documents(documents, self.embeddings)
                
                # Création de la chaîne QA
                self.qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",
                    retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
                    return_source_documents=True
                )
                
                return {
                    "success": True,
                    "chunks_count": len(chunks),
                    "vectorstore_created": True
                }
            else:
                # Fallback sans embeddings
                self.documents = documents
                return {
                    "success": True,
                    "chunks_count": len(chunks),
                    "vectorstore_created": False,
                    "fallback_mode": True
                }
                
        except Exception as e:
            self.logger.error(f"Erreur chargement document: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "chunks_count": 0
            }
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Pose une question sur le document chargé
        
        Args:
            question: Question à poser
            
        Returns:
            Réponse et métadonnées
        """
        if not question or not question.strip():
            return {
                "answer": "",
                "success": False,
                "error": "Question vide"
            }
        
        try:
            if self.qa_chain:
                # Mode avec RAG
                result = self.qa_chain({"query": question})
                
                return {
                    "answer": result.get("result", ""),
                    "source_documents": [
                        doc.page_content for doc in result.get("source_documents", [])
                    ],
                    "success": True,
                    "method": "rag"
                }
            
            elif hasattr(self, 'documents'):
                # Mode fallback - recherche simple
                return self._fallback_qa(question)
            
            else:
                return {
                    "answer": "Aucun document n'a été chargé.",
                    "success": False,
                    "error": "Document non chargé"
                }
                
        except Exception as e:
            self.logger.error(f"Erreur traitement question: {str(e)}")
            return {
                "answer": f"Erreur lors du traitement: {str(e)}",
                "success": False,
                "error": str(e)
            }
    
    def _fallback_qa(self, question: str) -> Dict[str, Any]:
        """Mode fallback QA sans embeddings"""
        try:
            # Recherche de mots-clés dans les documents
            question_words = set(re.findall(r'\w+', question.lower()))
            best_chunk = None
            best_score = 0
            
            for doc in self.documents:
                doc_words = set(re.findall(r'\w+', doc.page_content.lower()))
                common_words = question_words.intersection(doc_words)
                score = len(common_words)
                
                if score > best_score:
                    best_score = score
                    best_chunk = doc.page_content
            
            if best_chunk:
                answer = f"Basé sur une recherche par mots-clés, voici un extrait pertinent:\n\n{best_chunk[:500]}..."
            else:
                answer = "Aucun extrait pertinent trouvé pour cette question."
            
            return {
                "answer": answer,
                "source_documents": [best_chunk] if best_chunk else [],
                "success": True,
                "method": "keyword_search",
                "match_score": best_score
            }
            
        except Exception as e:
            return {
                "answer": "Erreur dans le mode fallback.",
                "success": False,
                "error": str(e)
            }
    
    def ask_multiple_questions(self, questions: List[str]) -> Dict[str, Any]:
        """
        Pose plusieurs questions en lot
        
        Args:
            questions: Liste des questions
            
        Returns:
            Liste des réponses
        """
        results = []
        
        for question in questions:
            result = self.ask_question(question)
            result["question"] = question
            results.append(result)
        
        return {
            "results": results,
            "total_questions": len(questions),
            "successful_answers": sum(1 for r in results if r["success"])
        }
    
    def get_document_summary_qa(self) -> Dict[str, Any]:
        """
        Génère un résumé QA du document
        
        Returns:
            Questions suggérées et réponses
        """
        if not hasattr(self, 'documents') and not self.vectorstore:
            return {
                "success": False,
                "error": "Aucun document chargé"
            }
        
        # Questions génériques suggérées
        suggested_questions = [
            "Quel est le sujet principal de ce document ?",
            "Quelles sont les conclusions principales ?",
            "Quels sont les points clés à retenir ?",
            "Quelles recommandations sont faites ?",
            "Quel est le contexte de ce document ?"
        ]
        
        results = []
        for question in suggested_questions:
            result = self.ask_question(question)
            result["suggested"] = True
            results.append(result)
        
        return {
            "suggested_qa": results,
            "success": True
        }
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Retourne des informations sur le système QA
        
        Returns:
            Dictionnaire d'informations
        """
        return {
            "model_type": self.model_type,
            "model_name": self.model_name,
            "embedding_type": self.embedding_type,
            "llm_available": self.llm is not None,
            "embeddings_available": self.embeddings is not None,
            "vectorstore_ready": self.vectorstore is not None,
            "qa_chain_ready": self.qa_chain is not None,
            "api_key_configured": bool(self.api_key) if self.model_type in ["openai", "gemini"] else None
        }


# Fonctions utilitaires
def preprocess_question(question: str) -> str:
    """
    Prétraite une question pour améliorer les résultats
    
    Args:
        question: Question brute
        
    Returns:
        Question prétraitée
    """
    if not question:
        return ""
    
    # Nettoyage de base
    question = question.strip()
    
    # Ajout de contexte si question trop courte
    if len(question.split()) < 3:
        question = f"Selon le document, {question.lower()}"
    
    return question


def extract_answer_confidence(answer: str) -> Tuple[str, float]:
    """
    Extrait une réponse et un niveau de confiance
    
    Args:
        answer: Réponse brute
        
    Returns:
        Tuple (réponse_nettoyée, confiance)
    """
    if not answer:
        return "", 0.0
    
    # Indicateurs de confiance
    confidence_indicators = {
        "certainement": 0.9,
        "clairement": 0.85,
        "évidemment": 0.9,
        "probablement": 0.7,
        "peut-être": 0.5,
        "possible": 0.6,
        "incertain": 0.3,
        "je ne sais pas": 0.1,
        "aucune information": 0.2
    }
    
    answer_lower = answer.lower()
    confidence = 0.5  # Par défaut
    
    for indicator, score in confidence_indicators.items():
        if indicator in answer_lower:
            confidence = score
            break
    
    return answer.strip(), confidence


if __name__ == "__main__":
    # Test du module
    logging.basicConfig(level=logging.INFO)
    
    print("Test du module Q&A")
    
    # Test avec un texte d'exemple
    test_text = """
    L'intelligence artificielle (IA) est une branche de l'informatique qui vise à créer des machines 
    intelligentes capables d'effectuer des tâches qui nécessitent normalement l'intelligence humaine. 
    Les domaines d'application incluent le traitement du langage naturel, la vision par ordinateur, 
    l'apprentissage automatique et la robotique. L'IA peut être classée en trois types principaux: 
    l'IA faible (spécialisée dans une tâche), l'IA générale (comparable à l'intelligence humaine) 
    et l'IA superintelligente (dépassant l'intelligence humaine). Les défis éthiques incluent 
    les biais algorithmiques, la confidentialité des données et l'impact sur l'emploi.
    """
    
    # Test système QA
    qa_system = DocumentQA(model_type="openai", embedding_type="local")
    
    # Chargement du document
    load_result = qa_system.load_document(test_text)
    print(f"Chargement: {load_result['success']}")
    print(f"Chunks: {load_result['chunks_count']}")
    
    # Test questions
    test_questions = [
        "Qu'est-ce que l'intelligence artificielle ?",
        "Quels sont les types d'IA ?",
        "Quels sont les défis éthiques de l'IA ?"
    ]
    
    for question in test_questions:
        result = qa_system.ask_question(question)
        print(f"\nQuestion: {question}")
        print(f"Réponse: {result['answer'][:200]}...")
        print(f"Succès: {result['success']}")
    
    print("\nModule Q&A testé avec succès")
