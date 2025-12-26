from llm_wrapper import LLMWrapper

def main():
    # Initialisation
    llm = LLMWrapper()
    
    # Exemple de CV et offre d'emploi
    cv = """
    [CV]
    Développeur Python avec 3 ans d'expérience en machine learning.
    Compétences : Python, PyTorch, traitement du langage naturel, analyse de données.
    Formation : Master en Intelligence Artificielle.
    Projets : Classification d'images, chatbot IA, analyse de sentiments.
    """
    
    job = """
    [Offre d'emploi]
    Poste : Développeur IA
    Compétences requises : Python, Machine Learning, NLP
    Expérience : 2+ ans
    Mission : Développement de modèles d'IA pour le traitement automatique du langage.
    """
    
    # Test des fonctionnalités
    print("=== Test de résumé ===")
    summary = llm.generate_summary(cv)
    print(f"Résumé : {summary}\n")
    
    print("=== Test de Q/R ===")
    answer = llm.answer_question(cv, "Quelle est l'expérience du candidat ?")
    print(f"Réponse : {answer}\n")
    
    print("=== Test de compatibilité ===")
    compatibility = llm.calculate_compatibility(cv, job)
    print(f"Compatibilité : {compatibility['compatibility']}%")
    print(f"Explication : {compatibility['explanation']}")

if __name__ == "__main__":
    main()