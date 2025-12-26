"""
Module pour le matching intelligent CV-Offre d'emploi
Calcule les scores de correspondance et extrait les compétences
"""

import logging
import re
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np

# Import des modules locaux
try:
    from .document_reader import DocumentReader, clean_text
    from .embeddings import EmbeddingsManager, TextSimilarityCalculator
    from .keyword_extractor import KeywordExtractor
    from .summarizer import DocumentSummarizer
    LOCAL_MODULES_AVAILABLE = True
except ImportError:
    LOCAL_MODULES_AVAILABLE = False


@dataclass
class CVAnalysisResult:
    """Résultat d'analyse d'un CV"""
    cv_filename: str
    cv_content: str
    cv_summary: str
    extracted_skills: List[str]
    experience_years: float
    education_level: str
    keywords: List[Dict[str, Any]]


@dataclass
class JobOfferAnalysis:
    """Résultat d'analyse d'une offre d'emploi"""
    offer_content: str
    required_skills: List[str]
    experience_required: float
    education_required: str
    offer_summary: str
    keywords: List[Dict[str, Any]]


@dataclass
class MatchingResult:
    """Résultat du matching CV-Offre"""
    cv_analysis: CVAnalysisResult
    job_offer: JobOfferAnalysis
    overall_score: float
    skills_match_score: float
    experience_match_score: float
    education_match_score: float
    common_skills: List[str]
    missing_skills: List[str]
    additional_skills: List[str]
    recommendation: str
    detailed_analysis: Dict[str, Any]


class CVJobMatcher:
    """
    Système intelligent de matching CV-Offre d'emploi
    """
    
    def __init__(self, language: str = "fr"):
        """
        Initialise le système de matching
        
        Args:
            language: Langue du traitement ("fr", "en")
        """
        self.language = language
        self.logger = logging.getLogger(__name__)
        
        # Initialisation des composants
        self.document_reader = DocumentReader() if LOCAL_MODULES_AVAILABLE else None
        self.embeddings_manager = EmbeddingsManager() if LOCAL_MODULES_AVAILABLE else None
        self.similarity_calculator = TextSimilarityCalculator() if LOCAL_MODULES_AVAILABLE else None
        self.keyword_extractor = KeywordExtractor(method="hybrid", language=language) if LOCAL_MODULES_AVAILABLE else None
        self.summarizer = DocumentSummarizer(model_type="openai") if LOCAL_MODULES_AVAILABLE else None
        
        # Dictionnaires de compétences et termes
        self._initialize_skill_dictionaries()
    
    def _initialize_skill_dictionaries(self):
        """Initialise les dictionnaires de compétences"""
        if self.language == "fr":
            self.tech_skills = {
                "programmation": ["python", "java", "javascript", "c++", "c#", "php", "ruby", "go", "rust", "swift", "kotlin"],
                "web": ["html", "css", "react", "vue", "angular", "nodejs", "django", "flask", "spring", "laravel"],
                "data": ["sql", "nosql", "mongodb", "postgresql", "mysql", "oracle", "redis", "elasticsearch"],
                "cloud": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins"],
                "ai_ml": ["machine learning", "deep learning", "tensorflow", "pytorch", "nlp", "computer vision", "scikit-learn"],
                "tools": ["git", "jira", "confluence", "slack", "trello", "vscode", "intellij", "eclipse"]
            }
            
            self.soft_skills = [
                "communication", "leadership", "travail d'équipe", "résolution de problèmes",
                "créativité", "adaptabilité", "gestion du temps", "autonomie", "esprit analytique",
                "collaboration", "négociation", "présentation", "management", "organisation"
            ]
            
            self.education_terms = {
                "bac": 0,
                "bac+2": 2, "dut": 2, "bts": 2,
                "bac+3": 3, "licence": 3, "bachelor": 3,
                "bac+4": 4, "master1": 4,
                "bac+5": 5, "master": 5, "master2": 5,
                "doctorat": 8, "phd": 8, "thèse": 8
            }
        else:
            # Version anglaise
            self.tech_skills = {
                "programming": ["python", "java", "javascript", "c++", "c#", "php", "ruby", "go", "rust", "swift", "kotlin"],
                "web": ["html", "css", "react", "vue", "angular", "nodejs", "django", "flask", "spring", "laravel"],
                "data": ["sql", "nosql", "mongodb", "postgresql", "mysql", "oracle", "redis", "elasticsearch"],
                "cloud": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins"],
                "ai_ml": ["machine learning", "deep learning", "tensorflow", "pytorch", "nlp", "computer vision", "scikit-learn"],
                "tools": ["git", "jira", "confluence", "slack", "trello", "vscode", "intellij", "eclipse"]
            }
            
            self.soft_skills = [
                "communication", "leadership", "teamwork", "problem solving",
                "creativity", "adaptability", "time management", "autonomy", "analytical thinking",
                "collaboration", "negotiation", "presentation", "management", "organization"
            ]
            
            self.education_terms = {
                "high school": 0,
                "associate": 2, "bachelor": 3,
                "master": 5, "mba": 5,
                "phd": 8, "doctorate": 8
            }
    
    def analyze_cv(self, cv_content: str, cv_filename: str = "CV") -> CVAnalysisResult:
        """
        Analyse un CV et extrait les informations pertinentes
        
        Args:
            cv_content: Contenu du CV
            cv_filename: Nom du fichier CV
            
        Returns:
            CVAnalysisResult avec toutes les informations extraites
        """
        try:
            # Nettoyage du texte
            cleaned_content = clean_text(cv_content)
            
            # Résumé du CV
            if self.summarizer:
                summary_result = self.summarizer.summarize_text(cleaned_content, max_length=150)
                cv_summary = summary_result.get("summary", "")
            else:
                cv_summary = cleaned_content[:300] + "..." if len(cleaned_content) > 300 else cleaned_content
            
            # Extraction des mots-clés
            if self.keyword_extractor:
                keywords_result = self.keyword_extractor.extract_keywords(cleaned_content, max_keywords=20)
                keywords = keywords_result.get("keywords", [])
            else:
                keywords = []
            
            # Extraction des compétences techniques
            extracted_skills = self._extract_skills_from_text(cleaned_content)
            
            # Extraction de l'expérience
            experience_years = self._extract_experience(cleaned_content)
            
            # Extraction du niveau d'éducation
            education_level = self._extract_education(cleaned_content)
            
            return CVAnalysisResult(
                cv_filename=cv_filename,
                cv_content=cleaned_content,
                cv_summary=cv_summary,
                extracted_skills=extracted_skills,
                experience_years=experience_years,
                education_level=education_level,
                keywords=keywords
            )
            
        except Exception as e:
            self.logger.error(f"Erreur analyse CV: {str(e)}")
            return CVAnalysisResult(
                cv_filename=cv_filename,
                cv_content=cv_content,
                cv_summary="Erreur lors de l'analyse",
                extracted_skills=[],
                experience_years=0.0,
                education_level="Inconnu",
                keywords=[]
            )
    
    def analyze_job_offer(self, offer_content: str) -> JobOfferAnalysis:
        """
        Analyse une offre d'emploi
        
        Args:
            offer_content: Contenu de l'offre
            
        Returns:
            JobOfferAnalysis avec les informations extraites
        """
        try:
            # Nettoyage du texte
            cleaned_content = clean_text(offer_content)
            
            # Résumé de l'offre
            if self.summarizer:
                summary_result = self.summarizer.summarize_text(cleaned_content, max_length=150)
                offer_summary = summary_result.get("summary", "")
            else:
                offer_summary = cleaned_content[:300] + "..." if len(cleaned_content) > 300 else cleaned_content
            
            # Extraction des mots-clés
            if self.keyword_extractor:
                keywords_result = self.keyword_extractor.extract_keywords(cleaned_content, max_keywords=20)
                keywords = keywords_result.get("keywords", [])
            else:
                keywords = []
            
            # Extraction des compétences requises
            required_skills = self._extract_skills_from_text(cleaned_content)
            
            # Extraction de l'expérience requise
            experience_required = self._extract_experience(cleaned_content)
            
            # Extraction de l'éducation requise
            education_required = self._extract_education(cleaned_content)
            
            return JobOfferAnalysis(
                offer_content=cleaned_content,
                required_skills=required_skills,
                experience_required=experience_required,
                education_required=education_required,
                offer_summary=offer_summary,
                keywords=keywords
            )
            
        except Exception as e:
            self.logger.error(f"Erreur analyse offre: {str(e)}")
            return JobOfferAnalysis(
                offer_content=offer_content,
                required_skills=[],
                experience_required=0.0,
                education_required="Inconnu",
                offer_summary="Erreur lors de l'analyse",
                keywords=[]
            )
    
    def match_cv_to_job(self, cv_content: str, job_offer_content: str, 
                       cv_filename: str = "CV") -> MatchingResult:
        """
        Effectue le matching entre un CV et une offre d'emploi
        
        Args:
            cv_content: Contenu du CV
            job_offer_content: Contenu de l'offre
            cv_filename: Nom du fichier CV
            
        Returns:
            MatchingResult avec tous les scores et analyses
        """
        try:
            # Analyse du CV
            cv_analysis = self.analyze_cv(cv_content, cv_filename)
            
            # Analyse de l'offre
            job_offer = self.analyze_job_offer(job_offer_content)
            
            # Calcul des scores de matching
            skills_score, common_skills, missing_skills, additional_skills = self._calculate_skills_match(
                cv_analysis.extracted_skills, job_offer.required_skills
            )
            
            experience_score = self._calculate_experience_match(
                cv_analysis.experience_years, job_offer.experience_required
            )
            
            education_score = self._calculate_education_match(
                cv_analysis.education_level, job_offer.education_required
            )
            
            # Score global (pondération)
            overall_score = (skills_score * 0.5 + experience_score * 0.3 + education_score * 0.2)
            
            # Génération de la recommandation
            recommendation = self._generate_recommendation(overall_score, skills_score, experience_score, education_score)
            
            # Analyse détaillée
            detailed_analysis = self._perform_detailed_analysis(cv_analysis, job_offer)
            
            return MatchingResult(
                cv_analysis=cv_analysis,
                job_offer=job_offer,
                overall_score=overall_score,
                skills_match_score=skills_score,
                experience_match_score=experience_score,
                education_match_score=education_score,
                common_skills=common_skills,
                missing_skills=missing_skills,
                additional_skills=additional_skills,
                recommendation=recommendation,
                detailed_analysis=detailed_analysis
            )
            
        except Exception as e:
            self.logger.error(f"Erreur matching CV-offre: {str(e)}")
            # Retourner un résultat par défaut
            return self._create_default_matching_result(cv_content, job_offer_content, cv_filename, str(e))
    
    def match_multiple_cvs_to_job(self, cv_files: List[Tuple[str, str]], 
                                 job_offer_content: str) -> List[MatchingResult]:
        """
        Effectue le matching pour plusieurs CVs contre une seule offre
        
        Args:
            cv_files: Liste de (filename, content) pour les CVs
            job_offer_content: Contenu de l'offre d'emploi
            
        Returns:
            Liste des résultats de matching triés par score
        """
        results = []
        
        for cv_filename, cv_content in cv_files:
            try:
                result = self.match_cv_to_job(cv_content, job_offer_content, cv_filename)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Erreur matching CV {cv_filename}: {str(e)}")
                continue
        
        # Tri par score global décroissant
        results.sort(key=lambda x: x.overall_score, reverse=True)
        
        return results
    
    def _extract_skills_from_text(self, text: str) -> List[str]:
        """Extrait les compétences techniques d'un texte"""
        text_lower = text.lower()
        found_skills = set()
        
        # Recherche dans chaque catégorie
        for category, skills in self.tech_skills.items():
            for skill in skills:
                # Recherche exacte ou partielle
                if skill in text_lower or self._fuzzy_match(skill, text_lower):
                    found_skills.add(skill)
        
        # Ajout des soft skills trouvées
        for soft_skill in self.soft_skills:
            if soft_skill in text_lower:
                found_skills.add(soft_skill)
        
        return list(found_skills)
    
    def _fuzzy_match(self, skill: str, text: str, threshold: float = 0.8) -> bool:
        """Recherche floue simple"""
        # Division du skill en mots
        skill_words = skill.split()
        if len(skill_words) == 1:
            return skill in text
        
        # Vérification que tous les mots sont présents
        matches = sum(1 for word in skill_words if word in text)
        return matches / len(skill_words) >= threshold
    
    def _extract_experience(self, text: str) -> float:
        """Extrait le nombre d'années d'expérience"""
        text_lower = text.lower()
        
        # Patterns pour les années d'expérience
        patterns = [
            r'(\d+(?:\.\d+)?)\s*(?:ans?|years?)\s*d\'?\'?exp[ée]rience',
            r'exp[ée]rience\s*:?\s*(\d+(?:\.\d+)?)\s*(?:ans?|years?)',
            r'(\d+(?:\.\d+)?)\s*(?:ans?|years?)\s*de\s*pratique',
            r'senior\s*(\d+(?:\.\d+)?)',
            r'junior\s*(\d+(?:\.\d+)?)',
            r'(\d+)\s*\+\s*(?:ans?|years?)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                try:
                    return float(matches[0])
                except ValueError:
                    continue
        
        # Recherche de mots indicateurs
        if any(word in text_lower for word in ["débutant", "junior", "beginner", "entry level"]):
            return 0.5
        elif any(word in text_lower for word in ["senior", "expert", "lead", "principal"]):
            return 5.0
        
        return 2.0  # Valeur par défaut
    
    def _extract_education(self, text: str) -> str:
        """Extrait le niveau d'éducation"""
        text_lower = text.lower()
        
        for term, level in self.education_terms.items():
            if term in text_lower:
                return term
        
        # Recherche de diplômes spécifiques
        if any(word in text_lower for word in ["ingénieur", "engineer"]):
            return "bac+5"
        elif any(word in text_lower for word in ["master", "m2"]):
            return "bac+5"
        elif any(word in text_lower for word in ["licence", "bachelor", "b3"]):
            return "bac+3"
        elif any(word in text_lower for word in ["dut", "bts", "bac+2"]):
            return "bac+2"
        
        return "Non spécifié"
    
    def _calculate_skills_match(self, cv_skills: List[str], required_skills: List[str]) -> Tuple[float, List[str], List[str], List[str]]:
        """Calcule le score de matching des compétences"""
        cv_skills_set = set(skill.lower() for skill in cv_skills)
        required_skills_set = set(skill.lower() for skill in required_skills)
        
        common_skills = list(cv_skills_set.intersection(required_skills_set))
        missing_skills = list(required_skills_set - cv_skills_set)
        additional_skills = list(cv_skills_set - required_skills_set)
        
        if not required_skills:
            return 1.0, [], [], list(cv_skills_set)
        
        # Score basé sur le pourcentage de compétences requises trouvées
        score = len(common_skills) / len(required_skills_set)
        
        # Bonus pour compétences additionnelles pertinentes
        if additional_skills:
            score = min(1.0, score + (len(additional_skills) * 0.05))
        
        return score, common_skills, missing_skills, additional_skills
    
    def _calculate_experience_match(self, cv_experience: float, required_experience: float) -> float:
        """Calcule le score de matching de l'expérience"""
        if required_experience == 0:
            return 1.0
        
        if cv_experience >= required_experience:
            # Expérience suffisante
            excess = cv_experience - required_experience
            if excess > 5:
                return 1.0  # Trop d'expérience n'est pas pénalisant
            else:
                return 0.9 + (excess / required_experience) * 0.1
        else:
            # Expérience insuffisante
            ratio = cv_experience / required_experience
            return max(0.0, ratio * 0.8)  # Pénalité mais pas trop sévère
    
    def _calculate_education_match(self, cv_education: str, required_education: str) -> float:
        """Calcule le score de matching de l'éducation"""
        cv_level = self.education_terms.get(cv_education.lower(), 0)
        required_level = self.education_terms.get(required_education.lower(), 0)
        
        if required_level == 0:
            return 1.0
        
        if cv_level >= required_level:
            return 1.0
        else:
            # Pénalité selon l'écart
            gap = required_level - cv_level
            return max(0.0, 1.0 - (gap * 0.2))
    
    def _generate_recommendation(self, overall_score: float, skills_score: float, 
                                experience_score: float, education_score: float) -> str:
        """Génère une recommandation textuelle"""
        if overall_score >= 0.8:
            return "Excellent candidat - Très forte correspondance avec le profil recherché"
        elif overall_score >= 0.6:
            return "Bon candidat - Correspondance satisfaisante avec quelques points à vérifier"
        elif overall_score >= 0.4:
            return "Candidat acceptable - Certaines lacunes à combler mais potentiel intéressant"
        else:
            return "Candidat non recommandé - Faible correspondance avec les critères requis"
    
    def _perform_detailed_analysis(self, cv_analysis: CVAnalysisResult, 
                                 job_offer: JobOfferAnalysis) -> Dict[str, Any]:
        """Effectue une analyse détaillée supplémentaire"""
        analysis = {}
        
        # Similarité sémantique globale
        if self.similarity_calculator:
            similarity_result = self.similarity_calculator.compare_texts(
                cv_analysis.cv_content, job_offer.offer_content
            )
            analysis["semantic_similarity"] = similarity_result.get("similarity_percentage", 0)
        
        # Analyse des mots-clés communs
        cv_keywords = set(kw["keyword"].lower() for kw in cv_analysis.keywords)
        offer_keywords = set(kw["keyword"].lower() for kw in job_offer.keywords)
        common_keywords = cv_keywords.intersection(offer_keywords)
        
        analysis["common_keywords"] = list(common_keywords)
        analysis["common_keywords_count"] = len(common_keywords)
        analysis["cv_keywords_count"] = len(cv_keywords)
        analysis["offer_keywords_count"] = len(offer_keywords)
        
        # Score basé sur les mots-clés
        if len(offer_keywords) > 0:
            analysis["keyword_match_score"] = len(common_keywords) / len(offer_keywords)
        else:
            analysis["keyword_match_score"] = 0.0
        
        return analysis
    
    def _create_default_matching_result(self, cv_content: str, job_offer_content: str, 
                                       cv_filename: str, error_message: str) -> MatchingResult:
        """Crée un résultat par défaut en cas d'erreur"""
        cv_analysis = CVAnalysisResult(
            cv_filename=cv_filename,
            cv_content=cv_content,
            cv_summary="Erreur lors de l'analyse",
            extracted_skills=[],
            experience_years=0.0,
            education_level="Inconnu",
            keywords=[]
        )
        
        job_offer = JobOfferAnalysis(
            offer_content=job_offer_content,
            required_skills=[],
            experience_required=0.0,
            education_required="Inconnu",
            offer_summary="Erreur lors de l'analyse",
            keywords=[]
        )
        
        return MatchingResult(
            cv_analysis=cv_analysis,
            job_offer=job_offer,
            overall_score=0.0,
            skills_match_score=0.0,
            experience_match_score=0.0,
            education_match_score=0.0,
            common_skills=[],
            missing_skills=[],
            additional_skills=[],
            recommendation=f"Erreur lors de l'analyse: {error_message}",
            detailed_analysis={"error": error_message}
        )
    
    def get_system_info(self) -> Dict[str, Any]:
        """Retourne des informations sur le système de matching"""
        return {
            "language": self.language,
            "local_modules_available": LOCAL_MODULES_AVAILABLE,
            "document_reader_available": self.document_reader is not None,
            "embeddings_available": self.embeddings_manager is not None,
            "similarity_calculator_available": self.similarity_calculator is not None,
            "keyword_extractor_available": self.keyword_extractor is not None,
            "summarizer_available": self.summarizer is not None,
            "tech_skills_categories": list(self.tech_skills.keys()) if self.tech_skills else [],
            "soft_skills_count": len(self.soft_skills) if self.soft_skills else 0
        }


# Fonctions utilitaires
def format_matching_results_table(results: List[MatchingResult]) -> List[Dict[str, Any]]:
    """
    Formate les résultats de matching pour un affichage tableau
    
    Args:
        results: Liste des résultats de matching
        
    Returns:
        Liste formatée pour l'affichage
    """
    table_data = []
    
    for i, result in enumerate(results, 1):
        table_data.append({
            "rank": i,
            "cv_filename": result.cv_analysis.cv_filename,
            "overall_score": round(result.overall_score * 100, 1),
            "skills_score": round(result.skills_match_score * 100, 1),
            "experience_score": round(result.experience_match_score * 100, 1),
            "education_score": round(result.education_match_score * 100, 1),
            "common_skills_count": len(result.common_skills),
            "missing_skills_count": len(result.missing_skills),
            "recommendation": result.recommendation,
            "cv_summary": result.cv_analysis.cv_summary[:100] + "..." if len(result.cv_analysis.cv_summary) > 100 else result.cv_analysis.cv_summary
        })
    
    return table_data


def export_matching_results(results: List[MatchingResult], format: str = "dict") -> Any:
    """
    Exporte les résultats dans différents formats
    
    Args:
        results: Résultats de matching
        format: Format d'export ("dict", "json", "csv")
        
    Returns:
        Données exportées
    """
    if format == "dict":
        return [format_matching_results_table([result])[0] for result in results]
    elif format == "json":
        import json
        return json.dumps([format_matching_results_table([result])[0] for result in results], 
                         indent=2, ensure_ascii=False)
    elif format == "csv":
        import pandas as pd
        df = pd.DataFrame(format_matching_results_table(results))
        return df.to_csv(index=False)
    else:
        return results


if __name__ == "__main__":
    # Test du module
    logging.basicConfig(level=logging.INFO)
    
    print("Test du module CV-Job Matcher")
    
    # Test avec des exemples
    cv_example = """
    Jean Dupont
    Développeur Python Senior avec 5 ans d'expérience
    Compétences: Python, Django, PostgreSQL, Docker, AWS, Git
    Education: Master en Informatique (Bac+5)
    Expérience: Développement d'applications web, APIs REST, machine learning
    """
    
    job_example = """
    Poste: Développeur Python Full Stack
    Expérience requise: 3-5 ans
    Compétences requises: Python, Django, PostgreSQL, Docker, AWS
    Education: Bac+3 minimum
    Description: Développement d'applications web modernes avec Python et Django
    """
    
    # Test matching
    matcher = CVJobMatcher(language="fr")
    
    print(f"Info système: {matcher.get_system_info()}")
    
    result = matcher.match_cv_to_job(cv_example, job_example, "CV_Jean_Dupont.txt")
    
    print(f"\nScore global: {result.overall_score:.2f}")
    print(f"Score compétences: {result.skills_match_score:.2f}")
    print(f"Score expérience: {result.experience_match_score:.2f}")
    print(f"Score éducation: {result.education_match_score:.2f}")
    
    print(f"\nCompétences communes: {result.common_skills}")
    print(f"Compétences manquantes: {result.missing_skills}")
    print(f"Recommandation: {result.recommendation}")
    
    print("\nModule CV-Job Matcher testé avec succès")
