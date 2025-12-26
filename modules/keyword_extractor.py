"""
Module pour l'extraction automatique de mots-clés et concepts
Utilise différentes techniques: TF-IDF, NLP, et embeddings
"""

import logging
import re
from typing import Dict, Any, List, Tuple, Optional
from collections import Counter
import numpy as np

# Import conditionnel selon la disponibilité
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Import du module embeddings local
try:
    from .embeddings import EmbeddingsManager
    LOCAL_EMBEDDINGS_AVAILABLE = True
except ImportError:
    LOCAL_EMBEDDINGS_AVAILABLE = False


class KeywordExtractor:
    """
    Extracteur de mots-clés utilisant plusieurs approches
    """
    
    def __init__(self, method: str = "hybrid", language: str = "fr"):
        """
        Initialise l'extracteur de mots-clés
        
        Args:
            method: Méthode d'extraction ("tfidf", "spacy", "embeddings", "hybrid")
            language: Langue du texte ("fr", "en")
        """
        self.method = method.lower()
        self.language = language
        self.logger = logging.getLogger(__name__)
        
        # Initialisation des composants
        self.tfidf_vectorizer = None
        self.nlp = None
        self.embeddings_manager = None
        self.keyword_pipeline = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialise les composants selon la méthode choisie"""
        try:
            if self.method in ["tfidf", "hybrid"] and SKLEARN_AVAILABLE:
                self.tfidf_vectorizer = TfidfVectorizer(
                    max_features=1000,
                    stop_words=self._get_stop_words(),
                    ngram_range=(1, 2),
                    lowercase=True
                )
            
            if self.method in ["spacy", "hybrid"] and SPACY_AVAILABLE:
                try:
                    # Chargement du modèle spacy selon la langue
                    if self.language == "fr":
                        self.nlp = spacy.load("fr_core_news_sm")
                    else:
                        self.nlp = spacy.load("en_core_web_sm")
                except OSError:
                    self.logger.warning(f"Modèle spacy non trouvé pour la langue {self.language}")
                    self.nlp = None
            
            if self.method in ["embeddings", "hybrid"] and LOCAL_EMBEDDINGS_AVAILABLE:
                self.embeddings_manager = EmbeddingsManager()
            
            if self.method in ["transformers", "hybrid"] and TRANSFORMERS_AVAILABLE:
                try:
                    # Pipeline pour l'extraction de mots-clés avec transformers
                    model_name = "ml6team/keyphrase-extraction-kbir-inspec"
                    self.keyword_pipeline = pipeline(
                        "keyphrase-extraction",
                        model=model_name,
                        tokenizer=model_name
                    )
                except Exception as e:
                    self.logger.warning(f"Pipeline transformers non disponible: {str(e)}")
                    self.keyword_pipeline = None
            
            self.logger.info(f"Extracteur initialisé avec méthode: {self.method}")
            
        except Exception as e:
            self.logger.error(f"Erreur initialisation composants: {str(e)}")
    
    def _get_stop_words(self) -> List[str]:
        """Retourne les stop words selon la langue"""
        if self.language == "fr":
            return [
                "le", "la", "les", "de", "du", "des", "à", "au", "aux", "et", "est", "dans",
                "pour", "que", "qui", "ce", "se", "en", "il", "elle", "nous", "vous", "ils",
                "elles", "on", "avec", "par", "sur", "pour", "dans", "vers", "avec", "sans",
                "mais", "où", "quand", "comme", "si", "ne", "pas", "plus", "moins", "très",
                "aussi", "bien", "mal", "trop", "peu", "beaucoup", "encore", "déjà", "alors",
                "donc", "car", "ainsi", "donc", "or", "ni", "soit", "votre", "nos", "mon"
            ]
        else:
            return [
                "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
                "by", "from", "up", "about", "into", "through", "during", "before", "after",
                "above", "below", "between", "among", "this", "that", "these", "those",
                "i", "you", "he", "she", "it", "we", "they", "what", "which", "who",
                "when", "where", "why", "how", "all", "each", "every", "both", "few", "more"
            ]
    
    def extract_keywords(self, text: str, max_keywords: int = 20) -> Dict[str, Any]:
        """
        Extrait les mots-clés du texte
        
        Args:
            text: Texte d'entrée
            max_keywords: Nombre maximum de mots-clés à extraire
            
        Returns:
            Dictionnaire avec les mots-clés et scores
        """
        if not text or not text.strip():
            return {
                "keywords": [],
                "success": False,
                "error": "Texte vide"
            }
        
        try:
            if self.method == "tfidf":
                return self._extract_tfidf(text, max_keywords)
            elif self.method == "spacy":
                return self._extract_spacy(text, max_keywords)
            elif self.method == "embeddings":
                return self._extract_embeddings(text, max_keywords)
            elif self.method == "transformers":
                return self._extract_transformers(text, max_keywords)
            elif self.method == "hybrid":
                return self._extract_hybrid(text, max_keywords)
            else:
                return self._extract_basic(text, max_keywords)
                
        except Exception as e:
            self.logger.error(f"Erreur extraction mots-clés: {str(e)}")
            return self._extract_basic(text, max_keywords)
    
    def _extract_tfidf(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extraction avec TF-IDF"""
        if not self.tfidf_vectorizer:
            return self._extract_basic(text, max_keywords)
        
        try:
            # Prétraitement du texte
            text_clean = self._preprocess_text(text)
            
            # Calcul TF-IDF
            tfidf_matrix = self.tfidf_vectorizer.fit_transform([text_clean])
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            tfidf_scores = tfidf_matrix.toarray()[0]
            
            # Création de la liste de mots-clés
            keywords_scores = list(zip(feature_names, tfidf_scores))
            keywords_scores.sort(key=lambda x: x[1], reverse=True)
            
            keywords = [
                {"keyword": kw, "score": float(score), "method": "tfidf"}
                for kw, score in keywords_scores[:max_keywords] if score > 0
            ]
            
            return {
                "keywords": keywords,
                "success": True,
                "method": "tfidf",
                "total_candidates": len(keywords_scores)
            }
            
        except Exception as e:
            self.logger.error(f"Erreur TF-IDF: {str(e)}")
            return self._extract_basic(text, max_keywords)
    
    def _extract_spacy(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extraction avec spaCy"""
        if not self.nlp:
            return self._extract_basic(text, max_keywords)
        
        try:
            doc = self.nlp(text)
            
            # Extraction des entités nommées et des chunks nominaux
            keywords = []
            
            # Entités nommées
            for ent in doc.ents:
                if len(ent.text.strip()) > 2 and ent.label_ in ["PERSON", "ORG", "GPE", "PRODUCT", "EVENT"]:
                    keywords.append({
                        "keyword": ent.text.strip(),
                        "score": 0.8,
                        "method": "spacy_entity",
                        "type": ent.label_
                    })
            
            # Chunks nominaux
            for chunk in doc.noun_chunks:
                if len(chunk.text.strip()) > 2:
                    # Filtrage des stop words
                    if not any(token.is_stop for token in chunk):
                        keywords.append({
                            "keyword": chunk.text.strip(),
                            "score": 0.6,
                            "method": "spacy_noun_chunk"
                        })
            
            # Déduplication et tri
            unique_keywords = {}
            for kw in keywords:
                key = kw["keyword"].lower()
                if key not in unique_keywords or kw["score"] > unique_keywords[key]["score"]:
                    unique_keywords[key] = kw
            
            result = list(unique_keywords.values())
            result.sort(key=lambda x: x["score"], reverse=True)
            
            return {
                "keywords": result[:max_keywords],
                "success": True,
                "method": "spacy",
                "total_candidates": len(result)
            }
            
        except Exception as e:
            self.logger.error(f"Erreur spaCy: {str(e)}")
            return self._extract_basic(text, max_keywords)
    
    def _extract_embeddings(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extraction basée sur les embeddings"""
        if not self.embeddings_manager:
            return self._extract_basic(text, max_keywords)
        
        try:
            # Découpage en phrases
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                return self._extract_basic(text, max_keywords)
            
            # Création des embeddings pour les phrases
            sentence_embeddings = self.embeddings_manager.create_embeddings(sentences)
            
            # Calcul de la similarité avec le texte global
            text_embedding = self.embeddings_manager.create_single_embedding(text)
            
            sentence_scores = []
            for i, (sentence, embedding) in enumerate(zip(sentences, sentence_embeddings)):
                if embedding.size > 0:
                    similarity = self.embeddings_manager.calculate_cosine_similarity(
                        text_embedding, embedding
                    )
                    sentence_scores.append((sentence, similarity))
            
            # Tri par similarité
            sentence_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Extraction des mots-clés des phrases les plus pertinentes
            keywords = []
            for sentence, score in sentence_scores[:max_keywords]:
                # Extraction des noms et adjectifs
                words = re.findall(r'\b\w+\b', sentence.lower())
                filtered_words = [
                    word for word in words 
                    if len(word) > 2 and word not in self._get_stop_words()
                ]
                
                for word in filtered_words[:3]:  # Max 3 mots par phrase
                    keywords.append({
                        "keyword": word,
                        "score": float(score),
                        "method": "embeddings",
                        "context": sentence[:100] + "..."
                    })
            
            # Déduplication
            unique_keywords = {}
            for kw in keywords:
                key = kw["keyword"].lower()
                if key not in unique_keywords or kw["score"] > unique_keywords[key]["score"]:
                    unique_keywords[key] = kw
            
            result = list(unique_keywords.values())
            result.sort(key=lambda x: x["score"], reverse=True)
            
            return {
                "keywords": result[:max_keywords],
                "success": True,
                "method": "embeddings",
                "total_candidates": len(result)
            }
            
        except Exception as e:
            self.logger.error(f"Erreur embeddings: {str(e)}")
            return self._extract_basic(text, max_keywords)
    
    def _extract_transformers(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extraction avec transformers"""
        if not self.keyword_pipeline:
            return self._extract_basic(text, max_keywords)
        
        try:
            # Limiter la longueur du texte pour les transformers
            text_limited = text[:1024]
            
            # Extraction des keyphrases
            keyphrases = self.keyword_pipeline(text_limited)
            
            keywords = []
            for phrase in keyphrases[:max_keywords]:
                if isinstance(phrase, dict) and "keyphrase" in phrase:
                    keywords.append({
                        "keyword": phrase["keyphrase"],
                        "score": phrase.get("score", 0.5),
                        "method": "transformers"
                    })
                elif isinstance(phrase, str):
                    keywords.append({
                        "keyword": phrase,
                        "score": 0.5,
                        "method": "transformers"
                    })
            
            return {
                "keywords": keywords,
                "success": True,
                "method": "transformers",
                "total_candidates": len(keywords)
            }
            
        except Exception as e:
            self.logger.error(f"Erreur transformers: {str(e)}")
            return self._extract_basic(text, max_keywords)
    
    def _extract_hybrid(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extraction hybride combinant plusieurs méthodes"""
        all_keywords = []
        
        # TF-IDF
        if self.tfidf_vectorizer:
            tfidf_result = self._extract_tfidf(text, max_keywords // 2)
            if tfidf_result["success"]:
                all_keywords.extend(tfidf_result["keywords"])
        
        # spaCy
        if self.nlp:
            spacy_result = self._extract_spacy(text, max_keywords // 2)
            if spacy_result["success"]:
                all_keywords.extend(spacy_result["keywords"])
        
        # Embeddings si les autres méthodes échouent
        if not all_keywords and self.embeddings_manager:
            embeddings_result = self._extract_embeddings(text, max_keywords)
            if embeddings_result["success"]:
                all_keywords.extend(embeddings_result["keywords"])
        
        # Fusion et déduplication
        unique_keywords = {}
        for kw in all_keywords:
            key = kw["keyword"].lower()
            if key in unique_keywords:
                # Moyenne des scores
                unique_keywords[key]["score"] = (unique_keywords[key]["score"] + kw["score"]) / 2
                unique_keywords[key]["method"] += f"+{kw['method']}"
            else:
                unique_keywords[key] = kw
        
        result = list(unique_keywords.values())
        result.sort(key=lambda x: x["score"], reverse=True)
        
        return {
            "keywords": result[:max_keywords],
            "success": True,
            "method": "hybrid",
            "total_candidates": len(result)
        }
    
    def _extract_basic(self, text: str, max_keywords: int) -> Dict[str, Any]:
        """Extraction basique par fréquence"""
        try:
            # Nettoyage et tokenisation
            text_clean = self._preprocess_text(text)
            words = re.findall(r'\b\w+\b', text_clean.lower())
            
            # Filtrage
            stop_words = set(self._get_stop_words())
            filtered_words = [
                word for word in words 
                if len(word) > 2 and word not in stop_words and word.isalpha()
            ]
            
            # Comptage de fréquence
            word_freq = Counter(filtered_words)
            
            # Création de la liste de mots-clés
            keywords = [
                {"keyword": word, "score": freq / len(filtered_words), "method": "frequency"}
                for word, freq in word_freq.most_common(max_keywords)
            ]
            
            return {
                "keywords": keywords,
                "success": True,
                "method": "frequency",
                "total_candidates": len(word_freq)
            }
            
        except Exception as e:
            self.logger.error(f"Erreur extraction basique: {str(e)}")
            return {
                "keywords": [],
                "success": False,
                "error": str(e)
            }
    
    def _preprocess_text(self, text: str) -> str:
        """Prétraite le texte pour l'extraction"""
        if not text:
            return ""
        
        # Nettoyage de base
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)  # Suppression ponctuation
        text = re.sub(r'\s+', ' ', text)  # Normalisation espaces
        
        return text.strip()
    
    def extract_key_phrases(self, text: str, max_phrases: int = 10) -> Dict[str, Any]:
        """
        Extrait des phrases clés (n-grams)
        
        Args:
            text: Texte d'entrée
            max_phrases: Nombre maximum de phrases
            
        Returns:
            Dictionnaire avec les phrases clés
        """
        if not text:
            return {"phrases": [], "success": False}
        
        try:
            # Prétraitement
            text_clean = self._preprocess_text(text)
            
            # Extraction des n-grams (2-3 mots)
            if SKLEARN_AVAILABLE:
                vectorizer = TfidfVectorizer(
                    ngram_range=(2, 3),
                    stop_words=self._get_stop_words(),
                    max_features=max_phrases * 2
                )
                
                tfidf_matrix = vectorizer.fit_transform([text_clean])
                feature_names = vectorizer.get_feature_names_out()
                scores = tfidf_matrix.toarray()[0]
                
                phrases = [
                    {"phrase": phrase, "score": float(score)}
                    for phrase, score in zip(feature_names, scores) if score > 0
                ]
                
                phrases.sort(key=lambda x: x["score"], reverse=True)
                
                return {
                    "phrases": phrases[:max_phrases],
                    "success": True,
                    "method": "tfidf_ngrams"
                }
            else:
                # Méthode basique
                words = text_clean.split()
                phrases = []
                
                for i in range(len(words) - 1):
                    # Bigrammes
                    bigram = f"{words[i]} {words[i+1]}"
                    if len(bigram) > 5:
                        phrases.append({"phrase": bigram, "score": 0.5})
                
                return {
                    "phrases": phrases[:max_phrases],
                    "success": True,
                    "method": "basic"
                }
                
        except Exception as e:
            self.logger.error(f"Erreur extraction phrases: {str(e)}")
            return {"phrases": [], "success": False, "error": str(e)}
    
    def get_extractor_info(self) -> Dict[str, Any]:
        """
        Retourne des informations sur l'extracteur
        
        Returns:
            Dictionnaire d'informations
        """
        return {
            "method": self.method,
            "language": self.language,
            "tfidf_available": self.tfidf_vectorizer is not None,
            "spacy_available": self.nlp is not None,
            "embeddings_available": self.embeddings_manager is not None,
            "transformers_available": self.keyword_pipeline is not None
        }


# Fonctions utilitaires
def filter_keywords_by_relevance(keywords: List[Dict], min_score: float = 0.1) -> List[Dict]:
    """
    Filtre les mots-clés par score minimum
    
    Args:
        keywords: Liste des mots-clés
        min_score: Score minimum
        
    Returns:
        Liste filtrée
    """
    return [kw for kw in keywords if kw.get("score", 0) >= min_score]


def group_keywords_by_category(keywords: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Regroupe les mots-clés par catégorie/méthode
    
    Args:
        keywords: Liste des mots-clés
        
    Returns:
        Dictionnaire groupé par catégorie
    """
    grouped = {}
    for kw in keywords:
        method = kw.get("method", "unknown")
        if method not in grouped:
            grouped[method] = []
        grouped[method].append(kw)
    
    return grouped


if __name__ == "__main__":
    # Test du module
    logging.basicConfig(level=logging.INFO)
    
    print("Test du module keyword_extractor")
    
    # Test avec un texte d'exemple
    test_text = """
    L'intelligence artificielle transforme radicalement le paysage technologique moderne. 
    Les algorithmes d'apprentissage automatique permettent aux machines d'apprendre 
    à partir de données volumineuses. Le deep learning, une sous-catégorie du machine learning, 
    utilise des réseaux de neurones artificiels pour résoudre des problèmes complexes. 
    Les applications incluent la reconnaissance vocale, la vision par ordinateur, 
    et le traitement du langage naturel. Les entreprises technologiques investissent 
    massivement dans la recherche et développement de nouvelles solutions d'IA.
    """
    
    # Test extracteur
    extractor = KeywordExtractor(method="hybrid", language="fr")
    
    print(f"Info extracteur: {extractor.get_extractor_info()}")
    
    # Test extraction mots-clés
    result = extractor.extract_keywords(test_text, max_keywords=15)
    
    print(f"\nExtraction réussie: {result['success']}")
    print(f"Méthode: {result['method']}")
    print(f"Total candidats: {result['total_candidates']}")
    
    print("\nTop 10 mots-clés:")
    for i, kw in enumerate(result["keywords"][:10], 1):
        print(f"{i}. {kw['keyword']} (score: {kw['score']:.3f}, méthode: {kw['method']})")
    
    # Test phrases clés
    phrases_result = extractor.extract_key_phrases(test_text, max_phrases=5)
    print(f"\nPhrases clés ({phrases_result['method']}):")
    for i, phrase in enumerate(phrases_result["phrases"], 1):
        print(f"{i}. {phrase['phrase']} (score: {phrase['score']:.3f})")
    
    print("\nModule keyword_extractor testé avec succès")
