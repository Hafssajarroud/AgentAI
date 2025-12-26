"""
Module pour la création d'embeddings et le calcul de similarité
Utilise sentence-transformers avec HuggingFace
"""

import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
from pathlib import Path


class EmbeddingsManager:
    """
    Gère la création d'embeddings et le calcul de similarité cosinus
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialise le gestionnaire d'embeddings
        
        Args:
            model_name: Nom du modèle HuggingFace à utiliser
        """
        self.model_name = model_name
        self.model = None
        self.logger = logging.getLogger(__name__)
        self._load_model()
    
    def _load_model(self):
        """Charge le modèle de embeddings"""
        try:
            self.logger.info(f"Chargement du modèle: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.logger.info("Modèle chargé avec succès")
        except Exception as e:
            self.logger.error(f"Erreur chargement modèle: {str(e)}")
            raise
    
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Crée des embeddings pour une liste de textes
        
        Args:
            texts: Liste des textes à encoder
            
        Returns:
            Array numpy des embeddings
        """
        if not self.model:
            raise RuntimeError("Modèle non chargé")
        
        if not texts:
            return np.array([])
        
        # Nettoyage des textes
        cleaned_texts = [text.strip() if text and text.strip() else "" for text in texts]
        
        try:
            embeddings = self.model.encode(
                cleaned_texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            return embeddings
        except Exception as e:
            self.logger.error(f"Erreur création embeddings: {str(e)}")
            raise
    
    def create_single_embedding(self, text: str) -> np.ndarray:
        """
        Crée un embedding pour un seul texte
        
        Args:
            text: Texte à encoder
            
        Returns:
            Array numpy de l'embedding
        """
        if not text or not text.strip():
            return np.array([])
        
        return self.create_embeddings([text])[0]
    
    def calculate_cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calcule la similarité cosinus entre deux embeddings
        
        Args:
            embedding1: Premier embedding
            embedding2: Second embedding
            
        Returns:
            Score de similarité cosinus (0-1)
        """
        if embedding1.size == 0 or embedding2.size == 0:
            return 0.0
        
        try:
            # Reshape pour sklearn
            emb1 = embedding1.reshape(1, -1)
            emb2 = embedding2.reshape(1, -1)
            
            similarity = cosine_similarity(emb1, emb2)[0][0]
            return float(similarity)
        except Exception as e:
            self.logger.error(f"Erreur calcul similarité: {str(e)}")
            return 0.0
    
    def calculate_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Calcule la matrice de similarité pour plusieurs embeddings
        
        Args:
            embeddings: Array des embeddings
            
        Returns:
            Matrice de similarité cosinus
        """
        if embeddings.size == 0:
            return np.array([])
        
        try:
            similarity_matrix = cosine_similarity(embeddings)
            return similarity_matrix
        except Exception as e:
            self.logger.error(f"Erreur calcul matrice similarité: {str(e)}")
            return np.array([])
    
    def find_most_similar(self, query_embedding: np.ndarray, 
                         candidate_embeddings: List[np.ndarray],
                         texts: List[str] = None) -> List[Tuple[int, float, str]]:
        """
        Trouve les textes les plus similaires à une requête
        
        Args:
            query_embedding: Embedding de la requête
            candidate_embeddings: Liste des embeddings candidats
            texts: Textes correspondants (optionnel)
            
        Returns:
            Liste triée de (index, score, texte)
        """
        if not candidate_embeddings or query_embedding.size == 0:
            return []
        
        similarities = []
        for i, candidate_emb in enumerate(candidate_embeddings):
            if candidate_emb.size > 0:
                score = self.calculate_cosine_similarity(query_embedding, candidate_emb)
                text = texts[i] if texts and i < len(texts) else ""
                similarities.append((i, score, text))
        
        # Tri par score décroissant
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities
    
    def save_embeddings(self, embeddings: np.ndarray, file_path: str):
        """
        Sauvegarde les embeddings dans un fichier
        
        Args:
            embeddings: Embeddings à sauvegarder
            file_path: Chemin du fichier de sauvegarde
        """
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'wb') as f:
                pickle.dump(embeddings, f)
            self.logger.info(f"Embeddings sauvegardés dans: {file_path}")
        except Exception as e:
            self.logger.error(f"Erreur sauvegarde embeddings: {str(e)}")
            raise
    
    def load_embeddings(self, file_path: str) -> np.ndarray:
        """
        Charge les embeddings depuis un fichier
        
        Args:
            file_path: Chemin du fichier
            
        Returns:
            Array numpy des embeddings chargés
        """
        try:
            with open(file_path, 'rb') as f:
                embeddings = pickle.load(f)
            self.logger.info(f"Embeddings chargés depuis: {file_path}")
            return embeddings
        except Exception as e:
            self.logger.error(f"Erreur chargement embeddings: {str(e)}")
            return np.array([])
    
    def get_embedding_info(self) -> Dict[str, Any]:
        """
        Retourne des informations sur le modèle d'embeddings
        
        Returns:
            Dictionnaire d'informations
        """
        if not self.model:
            return {"error": "Modèle non chargé"}
        
        return {
            "model_name": self.model_name,
            "max_seq_length": getattr(self.model, 'max_seq_length', None),
            "embedding_dimension": self.model.get_sentence_embedding_dimension(),
            "device": str(self.model.device)
        }


class TextSimilarityCalculator:
    """
    Calculateur de similarité de texte utilisant les embeddings
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialise le calculateur"""
        self.embeddings_manager = EmbeddingsManager(model_name)
        self.logger = logging.getLogger(__name__)
    
    def compare_texts(self, text1: str, text2: str) -> Dict[str, Any]:
        """
        Compare deux textes et retourne leur similarité
        
        Args:
            text1: Premier texte
            text2: Second texte
            
        Returns:
            Dictionnaire avec les résultats de comparaison
        """
        try:
            emb1 = self.embeddings_manager.create_single_embedding(text1)
            emb2 = self.embeddings_manager.create_single_embedding(text2)
            
            similarity = self.embeddings_manager.calculate_cosine_similarity(emb1, emb2)
            
            return {
                "similarity_score": similarity,
                "similarity_percentage": round(similarity * 100, 2),
                "text1_length": len(text1),
                "text2_length": len(text2),
                "embedding_dimension": emb1.shape[0] if emb1.size > 0 else 0
            }
        except Exception as e:
            self.logger.error(f"Erreur comparaison textes: {str(e)}")
            return {
                "similarity_score": 0.0,
                "similarity_percentage": 0.0,
                "error": str(e)
            }
    
    def find_best_matches(self, query_text: str, 
                         candidate_texts: List[str],
                         top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Trouve les meilleurs textes correspondants à une requête
        
        Args:
            query_text: Texte de requête
            candidate_texts: Liste des textes candidats
            top_k: Nombre de résultats à retourner
            
        Returns:
            Liste des meilleurs matchs avec scores
        """
        try:
            query_embedding = self.embeddings_manager.create_single_embedding(query_text)
            candidate_embeddings = [
                self.embeddings_manager.create_single_embedding(text) 
                for text in candidate_texts
            ]
            
            matches = self.embeddings_manager.find_most_similar(
                query_embedding, 
                candidate_embeddings, 
                candidate_texts
            )
            
            results = []
            for idx, score, text in matches[:top_k]:
                results.append({
                    "index": idx,
                    "text": text,
                    "similarity_score": score,
                    "similarity_percentage": round(score * 100, 2)
                })
            
            return results
            
        except Exception as e:
            self.logger.error(f"Erreur recherche meilleurs matchs: {str(e)}")
            return []


# Fonctions utilitaires
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Découpe un long texte en chunks plus petits
    
    Args:
        text: Texte à découper
        chunk_size: Taille de chaque chunk en caractères
        overlap: Chevauchement entre chunks
        
    Returns:
        Liste des chunks de texte
    """
    if not text or len(text) <= chunk_size:
        return [text] if text else []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Éviter de couper au milieu d'un mot
        if end < len(text) and not text[end].isspace():
            last_space = chunk.rfind(' ')
            if last_space > 0:
                chunk = chunk[:last_space]
                end = start + last_space
        
        chunks.append(chunk.strip())
        
        if end >= len(text):
            break
        
        start = end - overlap
    
    return [chunk for chunk in chunks if chunk]


if __name__ == "__main__":
    # Test du module
    logging.basicConfig(level=logging.INFO)
    
    print("Test du module embeddings")
    
    # Test création embeddings
    manager = EmbeddingsManager()
    texts = [
        "Ceci est un test de texte.",
        "Un autre texte pour tester les embeddings.",
        "Les embeddings représentent le sens sémantique."
    ]
    
    embeddings = manager.create_embeddings(texts)
    print(f"Embeddings créés: {embeddings.shape}")
    
    # Test similarité
    similarity = manager.calculate_cosine_similarity(embeddings[0], embeddings[1])
    print(f"Similarité entre texte 1 et 2: {similarity:.3f}")
    
    # Test calculateur de similarité
    calculator = TextSimilarityCalculator()
    result = calculator.compare_texts(texts[0], texts[1])
    print(f"Résultat comparaison: {result}")
    
    print("Module embeddings testé avec succès")
