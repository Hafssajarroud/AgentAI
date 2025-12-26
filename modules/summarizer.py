"""
Module pour la génération automatique de résumés de documents
Utilise LangChain avec différents modèles LLM
"""

import logging
import os
from typing import Dict, Any, Optional, List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain.schema import Document
from langchain.prompts import PromptTemplate
import re

# Import conditionnel selon la disponibilité
try:
    from langchain_openai import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from langchain_community.llms import Ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


class DocumentSummarizer:
    """
    Classe pour générer des résumés automatiques de documents
    """
    
    def __init__(self, model_type: str = "openai", model_name: str = None, api_key: str = None):
        """
        Initialise le résumeur de documents
        
        Args:
            model_type: Type de modèle ("openai", "gemini", "ollama")
            model_name: Nom spécifique du modèle
            api_key: Clé API pour les modèles cloud
        """
        self.model_type = model_type.lower()
        self.model_name = model_name or self._get_default_model_name(model_type)
        self.api_key = api_key or os.getenv(self._get_api_key_env())
        self.llm = None
        self.logger = logging.getLogger(__name__)
        self._initialize_llm()
    
    def _get_default_model_name(self, model_type: str) -> str:
        """Retourne le nom de modèle par défaut selon le type"""
        defaults = {
            "openai": "gpt-3.5-turbo",
            "gemini": "gemini-1.5-pro-latest",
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
    
    def _initialize_llm(self):
        """Initialise le LLM selon le type choisi"""
        try:
            if self.model_type == "openai":
                if not OPENAI_AVAILABLE:
                    raise ImportError("langchain-openai non installé")
                if not self.api_key:
                    raise ValueError("Clé API OpenAI requise")
                
                self.llm = ChatOpenAI(
                    model=self.model_name,
                    openai_api_key=self.api_key,
                    temperature=0.3
                )
                
            elif self.model_type == "gemini":
                if not GEMINI_AVAILABLE:
                    raise ImportError("langchain-google-genai non installé")
                if not self.api_key:
                    raise ValueError("Clé API Google requise")
                
                self.llm = ChatGoogleGenerativeAI(
                    model=self.model_name,
                    google_api_key=self.api_key,
                    temperature=0.2,
                    max_tokens=500,
                    convert_system_message_to_human=True
                )
                
            elif self.model_type == "ollama":
                if not OLLAMA_AVAILABLE:
                    raise ImportError("langchain-community non installé")
                
                self.llm = Ollama(
                    model=self.model_name,
                    temperature=0.3
                )
            
            else:
                raise ValueError(f"Type de modèle non supporté: {self.model_type}")
            
            self.logger.info(f"LLM initialisé: {self.model_type}/{self.model_name}")
            
        except Exception as e:
            self.logger.error(f"Erreur initialisation LLM: {str(e)}")
            # Fallback vers un résumeur basique si LLM indisponible
            self.llm = None
    
    def summarize_text(self, text: str, max_length: int = 300) -> Dict[str, Any]:
        """
        Génère un résumé du texte fourni
        
        Args:
            text: Texte à résumer
            max_length: Longueur maximale du résumé
            
        Returns:
            Dictionnaire contenant le résumé et métadonnées
        """
        if not text or not text.strip():
            return {
                "summary": "",
                "success": False,
                "error": "Texte vide",
                "original_length": 0,
                "summary_length": 0
            }
        
        try:
            if self.llm:
                return self._summarize_with_llm(text, max_length)
            else:
                return self._summarize_extractive(text, max_length)
                
        except Exception as e:
            self.logger.error(f"Erreur génération résumé: {str(e)}")
            return {
                "summary": "",
                "success": False,
                "error": str(e),
                "original_length": len(text),
                "summary_length": 0
            }
    
    def _summarize_with_llm(self, text: str, max_length: int) -> Dict[str, Any]:
        """Génère un résumé avec un LLM"""
        try:
            # Découpage du texte en chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=4000,
                chunk_overlap=200,
                length_function=len
            )
            
            chunks = text_splitter.split_text(text)
            
            if len(chunks) == 1:
                # Texte court - résumé direct
                summary = self._single_chunk_summary(chunks[0], max_length)
            else:
                # Texte long - résumé map-reduce
                summary = self._map_reduce_summary(chunks, max_length)
            
            return {
                "summary": summary,
                "success": True,
                "error": None,
                "original_length": len(text),
                "summary_length": len(summary),
                "compression_ratio": round(len(summary) / len(text), 3),
                "method": "llm"
            }
            
        except Exception as e:
            self.logger.error(f"Erreur résumé LLM: {str(e)}")
            # Fallback vers méthode extractive
            return self._summarize_extractive(text, max_length)
    
    def _single_chunk_summary(self, text: str, max_length: int) -> str:
        """Génère un résumé pour un seul chunk de texte"""
        prompt_template = """
        Génère un résumé clair et concis du texte suivant en français.
        Le résumé doit faire environ {max_length} mots maximum.
        Conserve les informations essentielles et la structure logique.
        
        Texte à résumer:
        {text}
        
        Résumé:
        """
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["text", "max_length"]
        )
        
        chain = load_summarize_chain(
            self.llm,
            chain_type="stuff",
            prompt=prompt,
            input_key="input_documents",
            verbose=True
        )
        
        docs = [Document(page_content=text)]
        result = chain({"input_documents": docs, "max_length": max_length})
        
        return self._clean_summary(result, max_length)
    
    def _map_reduce_summary(self, chunks: List[str], max_length: int) -> str:
        """Génère un résumé avec la méthode map-reduce"""
        # Map step - résumé de chaque chunk
        map_prompt = """
        Résume ce texte en conservant les points clés:
        {text}
        
        Résumé:
        """
        
        map_prompt_template = PromptTemplate(
            template=map_prompt,
            input_variables=["text"]
        )
        
        # Reduce step - combinaison des résumés
        reduce_prompt = """
        Combine les résumés suivants en un seul résumé cohérent et structuré.
        Le résumé final doit faire environ {max_length} mots maximum.
        
        Résumés à combiner:
        {text}
        
        Résumé final:
        """
        
        reduce_prompt_template = PromptTemplate(
            template=reduce_prompt,
            input_variables=["text", "max_length"]
        )
        
        chain = load_summarize_chain(
            self.llm,
            chain_type="map_reduce",
            map_prompt=map_prompt_template,
            combine_prompt=reduce_prompt_template
        )
        
        docs = [Document(page_content=chunk) for chunk in chunks]
        result = chain.run(docs, max_length=max_length)
        
        return self._clean_summary(result, max_length)
    
    def _summarize_extractive(self, text: str, max_length: int) -> Dict[str, Any]:
        """Génère un résumé extractif basique (fallback)"""
        try:
            # Découpage en phrases
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                return {
                    "summary": "",
                    "success": False,
                    "error": "Impossible d'extraire des phrases",
                    "original_length": len(text),
                    "summary_length": 0
                }
            
            # Sélection des phrases les plus longges (simple heuristique)
            sentences_sorted = sorted(sentences, key=len, reverse=True)
            
            # Construction du résumé
            summary_sentences = []
            current_length = 0
            
            for sentence in sentences_sorted:
                if current_length + len(sentence) <= max_length * 5:  # Approximation
                    summary_sentences.append(sentence)
                    current_length += len(sentence)
                else:
                    break
            
            summary = '. '.join(summary_sentences[:3])  # Max 3 phrases
            
            return {
                "summary": summary,
                "success": True,
                "error": None,
                "original_length": len(text),
                "summary_length": len(summary),
                "compression_ratio": round(len(summary) / len(text), 3),
                "method": "extractive"
            }
            
        except Exception as e:
            self.logger.error(f"Erreur résumé extractif: {str(e)}")
            return {
                "summary": text[:max_length] + "..." if len(text) > max_length else text,
                "success": True,
                "error": "Méthode de résumé basique utilisée",
                "original_length": len(text),
                "summary_length": min(len(text), max_length),
                "method": "truncate"
            }
    
    def _clean_summary(self, summary: str, max_length: int) -> str:
        """Nettoie et limite la longueur du résumé"""
        if not summary:
            return ""
        
        # Nettoyage
        summary = summary.strip()
        summary = re.sub(r'\s+', ' ', summary)
        
        # Limitation de longueur
        if len(summary) > max_length * 5:  # Approximation mots vers caractères
            summary = summary[:max_length * 5] + "..."
        
        return summary
    
    def summarize_multiple_documents(self, texts: List[str], titles: List[str] = None) -> Dict[str, Any]:
        """
        Génère des résumés pour plusieurs documents
        
        Args:
            texts: Liste des textes à résumer
            titles: Liste des titres (optionnel)
            
        Returns:
            Dictionnaire avec tous les résumés
        """
        if not texts:
            return {
                "summaries": [],
                "success": False,
                "error": "Aucun texte fourni"
            }
        
        summaries = []
        
        for i, text in enumerate(texts):
            title = titles[i] if titles and i < len(titles) else f"Document {i+1}"
            
            result = self.summarize_text(text)
            result["title"] = title
            result["document_index"] = i
            
            summaries.append(result)
        
        return {
            "summaries": summaries,
            "success": True,
            "total_documents": len(texts),
            "successful_summaries": sum(1 for s in summaries if s["success"])
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Retourne des informations sur le modèle utilisé
        
        Returns:
            Dictionnaire d'informations
        """
        return {
            "model_type": self.model_type,
            "model_name": self.model_name,
            "llm_available": self.llm is not None,
            "api_key_configured": bool(self.api_key) if self.model_type in ["openai", "gemini"] else None
        }


# Fonctions utilitaires
def extract_key_sentences(text: str, num_sentences: int = 5) -> List[str]:
    """
    Extrait les phrases clés d'un texte
    
    Args:
        text: Texte d'entrée
        num_sentences: Nombre de phrases à extraire
        
    Returns:
        Liste des phrases clés
    """
    if not text:
        return []
    
    # Découpage en phrases
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) <= num_sentences:
        return sentences
    
    # Simple heuristique: phrases les plus longues
    sentences_sorted = sorted(sentences, key=len, reverse=True)
    return sentences_sorted[:num_sentences]


if __name__ == "__main__":
    # Test du module
    logging.basicConfig(level=logging.INFO)
    
    print("Test du module summarizer")
    
    # Test avec un texte d'exemple
    test_text = """
    L'intelligence artificielle (IA) est un domaine de l'informatique qui vise à créer des machines 
    capables d'imiter l'intelligence humaine. Elle englobe diverses sous-disciplines comme l'apprentissage 
    automatique, le traitement du langage naturel et la vision par ordinateur. Les applications de l'IA 
    sont nombreuses: diagnostics médicaux, voitures autonomes, assistants virtuels, et bien plus encore. 
    Cependant, l'IA soulève également des questions éthiques importantes concernant la confidentialité des 
    données, les biais algorithmiques et l'impact sur l'emploi. Le développement de l'IA continue d'évoluer 
    rapidement, avec des avancées constantes dans les modèles de langage et les réseaux de neurones.
    """
    
    # Test résumeur
    summarizer = DocumentSummarizer(model_type="openai")
    
    # Si pas de clé API, testera la méthode extractive
    result = summarizer.summarize_text(test_text, max_length=50)
    
    print(f"Modèle: {summarizer.get_model_info()}")
    print(f"Succès: {result['success']}")
    print(f"Méthode: {result.get('method', 'N/A')}")
    print(f"Résumé: {result['summary']}")
    print(f"Longueur originale: {result['original_length']}")
    print(f"Longueur résumé: {result['summary_length']}")
    
    print("Module summarizer testé avec succès")
