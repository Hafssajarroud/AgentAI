from typing import Optional
from langchain_ollama import OllamaLLM
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS

class LLMWrapper:
    def __init__(self):
        self.llm = OllamaLLM(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_MAX_TOKENS
        )
    
    def generate_summary(self, text: str) -> str:
        """Génère un résumé du texte fourni"""
        prompt = f"Résume ce texte de manière concise : {text}"
        return self.llm.invoke(prompt)
    
    def answer_question(self, context: str, question: str) -> str:
        """Répond à une question basée sur le contexte fourni"""
        prompt = f"En te basant sur ce contexte : {context}\n\nQuestion : {question}\nRéponse :"
        return self.llm.invoke(prompt)
    
    def calculate_compatibility(self, cv_text: str, job_description: str) -> dict:
        """
        Calcule la compatibilité entre un CV et une offre d'emploi avec une évaluation équilibrée.
        Utilise une approche plus indulgente pour les correspondances partielles.
        """
        prompt = f"""
        Tu es un expert en recrutement qui évalue la correspondance entre un CV et une offre d'emploi.
        
        DIRECTIVES D'ÉVALUATION :
        1. Sois bienveillant dans ton évaluation - une expérience ou compétence partielle peut suffire
        2. Privilégie les compétences transférables et l'expérience équivalente
        3. Considère les synonymes et les compétences équivalentes
        
        CRITÈRES D'ÉVALUATION (25 points chacun) :
        1. Compétences techniques (25 points) :
           - 20-25 : Toutes les compétences requises sont présentes
           - 15-19 : La plupart des compétences principales sont présentes
           - 10-14 : Certaines compétences principales sont présentes
           - 5-9 : Peu de compétences correspondantes
           - 0-4 : Aucune compétence correspondante
        
        2. Expérience professionnelle (25 points) :
           - 20-25 : Expérience identique ou supérieure aux attentes
           - 15-19 : Expérience légèrement inférieure mais pertinente
           - 10-14 : Expérience partiellement pertinente
           - 5-9 : Peu d'expérience pertinente
           - 0-4 : Aucune expérience pertinente
        
        3. Formation et diplômes (25 points) :
           - 20-25 : Formation parfaitement adaptée
           - 15-19 : Formation dans un domaine connexe
           - 10-14 : Formation partiellement pertinente
           - 5-9 : Formation peu pertinente
           - 0-4 : Formation non pertinente
        
        4. Potentiel et adaptabilité (25 points) :
           - 20-25 : Fort potentiel d'adaptation et d'apprentissage
           - 15-19 : Bon potentiel avec un peu de formation
           - 10-14 : Potentiel modéré nécessitant une formation
           - 5-9 : Potentiel limité
           - 0-4 : Potentiel très limité
        
        CALCUL DU SCORE :
        - 85-100% : Correspondance excellente - Candidat idéal
        - 70-84% : Bonne correspondance - Très bon candidat
        - 55-69% : Correspondance moyenne - Candidat potentiel
        - 40-54% : Correspondance limitée - Candidat à considérer avec réserve
        - 0-39% : Faible correspondance - Peu adapté
        
        FORMAT DE RÉPONSE (JSON uniquement) :
        {{
            "compatibility": 0-100,
            "details": [
                {{"critere": "Compétences techniques", "score": 0-25, "commentaire": "..."}},
                {{"critere": "Expérience professionnelle", "score": 0-25, "commentaire": "..."}},
                {{"critere": "Formation et diplômes", "score": 0-25, "commentaire": "..."}},
                {{"critere": "Potentiel et adaptabilité", "score": 0-25, "commentaire": "..."}}
            ],
            "explication": "Analyse détaillée de la compatibilité...",
            "points_forts": ["...", "..."],
            "points_faibles": ["...", "..."],
            "recommandations": ["...", "..."]
        }}
        
        CV :
        {cv_text}
        
        OFFRE D'EMPLOI :
        {job_description}
        
        IMPORTANT : 
        - Sois précis mais bienveillant dans ton évaluation
        - Considère le potentiel d'apprentissage et d'adaptation
        - Mets en avant les points forts et les opportunités de développement
        - Réponds UNIQUEMENT en format JSON valide, sans texte supplémentaire
        """
        
        try:
            response = self.llm.invoke(prompt)
            result = self._parse_compatibility_response(response)
            
            # Formatage de l'explication pour l'affichage
            if 'details' in result and isinstance(result['details'], list):
                details = "\n".join(
                    f"- {item['critere']} : {item['score']}/25 - {item['commentaire']}"
                    for item in result['details']
                )
                points_forts = "\n".join(f"- {point}" for point in result.get('points_forts', []))
                points_faibles = "\n".join(f"- {point}" for point in result.get('points_faibles', []))
                
                result['explanation'] = (
                    f"## Score de compatibilité : {result.get('compatibility', 0)}%\n\n"
                    f"### Détail de l'évaluation :\n{details}\n\n"
                    f"### Points forts :\n{points_forts}\n\n"
                    f"### Points à améliorer :\n{points_faibles}\n\n"
                    f"### Analyse détaillée :\n{result.get('explication', '')}"
                )
                
            return result
            
        except Exception as e:
            return {
                "compatibility": 0,
                "explanation": f"Erreur lors du calcul de la compatibilité : {str(e)}"
            }
    
    def _parse_compatibility_response(self, response: str) -> dict:
        """
        Parse la réponse de compatibilité en JSON avec une meilleure gestion des erreurs
        et des réponses mal formatées.
        """
        import re
        import json
        
        # Nettoyage de la réponse
        cleaned_response = response.strip()
        
        # Si la réponse est vide
        if not cleaned_response:
            return {
                "compatibility": 0,
                "explanation": "La réponse du modèle est vide.",
                "raw_response": response
            }
        
        # Essai d'extraction du JSON
        try:
            # Essaye d'abord de parser directement la réponse
            return json.loads(cleaned_response)
        except json.JSONDecodeError:
            # Si échec, essaie d'extraire un bloc JSON
            try:
                json_match = re.search(r'(\{.*\})', cleaned_response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(1)
                    # Nettoie les éventuels problèmes de formatage
                    json_str = re.sub(r',\s*\}', '}', json_str)  # Enlève les virgules en fin d'objet
                    json_str = re.sub(r',\s*\]', ']', json_str)  # Enlève les virgules en fin de tableau
                    return json.loads(json_str)
                
                # Si on arrive ici, on n'a pas pu extraire de JSON valide
                return {
                    "compatibility": 0,
                    "explanation": "Impossible d'analyser la réponse du modèle.",
                    "raw_response": response,
                    "details": [
                        {"critere": "Erreur d'analyse", "score": 0, "commentaire": "Format de réponse invalide"}
                    ]
                }
                
            except Exception as e:
                # En cas d'erreur inattendue
                return {
                    "compatibility": 0,
                    "explanation": f"Erreur lors de l'analyse de la réponse : {str(e)}",
                    "raw_response": response,
                    "details": [
                        {"critere": "Erreur", "score": 0, "commentaire": str(e)[:200]}
                    ]
                }