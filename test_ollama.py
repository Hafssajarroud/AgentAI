from langchain_ollama import OllamaLLM
from config import OLLAMA_BASE_URL, OLLAMA_MODEL

def test_ollama():
    print(f"Test de connexion à Ollama avec le modèle {OLLAMA_MODEL}...")
    
    try:
        # Initialisation du modèle
        llm = Ollama(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=0.2
        )
        
        # Test de génération de texte
        print("\nTest de génération de texte...")
        response = llm.invoke("Dis bonjour en français et présente-toi en 2 phrases.")
        print("\nRéponse du modèle :")
        print(response)
        
        # Test de résumé
        print("\nTest de résumé...")
        cv_text = """
        [CV Exemple]
        Développeur Python avec 3 ans d'expérience en machine learning.
        Compétences : Python, PyTorch, traitement du langage naturel.
        Formation : Master en Intelligence Artificielle.
        """
        
        summary = llm.invoke(f"Résume ce CV en une phrase : {cv_text}")
        print("\nRésumé généré :")
        print(summary)
        
        print("\n✅ Tous les tests ont réussi !")
        
    except Exception as e:
        print("\n❌ Erreur lors du test :")
        print(str(e))

if __name__ == "__main__":
    test_ollama()