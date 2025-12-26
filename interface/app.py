"""
Interface Streamlit pour l'Agent IA de compréhension et synthèse de documents
Fonctionnalités : Analyse de documents, Q&A, et matching CV-Offre
"""

import streamlit as st
import sys
import os
import re
import time
from io import StringIO
import logging
import html
from dotenv import load_dotenv

# Charger les variables d'environnement depuis le fichier .env
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# Ajout du chemin des modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import du wrapper LLM
try:
    from llm_wrapper import LLMWrapper
    MODULES_AVAILABLE = True
except ImportError as e:
    st.error(f"Erreur d'import du wrapper LLM: {e}")
    MODULES_AVAILABLE = False

# Configuration de la page
st.set_page_config(
    page_title="🤖 Agent IA Document & CV Matching",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Styles CSS personnalisés
st.markdown("""
<style>
    /* En-tête principal */
    .main-header {
        font-size: 2.8rem;
        background: linear-gradient(90deg, #1a2980, #26d0ce);
        color: white;
        text-align: center;
        padding: 1.5rem 0;
        margin: -1rem -1rem 2rem -1rem;
        border-radius: 0 0 10px 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    /* Cartes */
    .card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 5px solid #1a2980;
    }
    
    /* Boutons */
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        background: linear-gradient(90deg, #1a2980, #26d0ce);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Barre de progression */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #1a2980, #26d0ce);
    }
    
    /* Onglets */
    .stTabs [data-baseweb="tab-list"] {
        gap: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0 !important;
        padding: 10px 20px;
        margin: 0 2px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #f0f2f6;
        color: #1a2980;
        font-weight: bold;
    }
    
    /* Zone de réponse */
    .response-box {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialise les variables de session"""
    if 'llm' not in st.session_state and MODULES_AVAILABLE:
        try:
            st.session_state.llm = LLMWrapper()
        except Exception as e:
            st.error(f"Erreur lors de l'initialisation du modèle: {str(e)}")
            st.session_state.llm = None

# Fonctions utilitaires
def extract_text_from_file(uploaded_file):
    """Extrait le texte d'un fichier uploadé"""
    try:
        if uploaded_file.type == "application/pdf":
            import PyPDF2
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            text = "\n".join([page.extract_text() for page in pdf_reader.pages])
        elif uploaded_file.type == "text/plain":
            text = str(uploaded_file.read(), "utf-8")
        else:
            text = "Format de fichier non supporté"
        return text
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier: {str(e)}")
        return ""

def display_summary(text):
    """Affiche le résumé d'un document"""
    if not text:
        return "Aucun contenu à résumer"
    
    with st.spinner("Génération du résumé en cours..."):
        try:
            return st.session_state.llm.generate_summary(text)
        except Exception as e:
            return f"Erreur lors de la génération du résumé: {str(e)}"

def answer_question(context, question):
    """Répond à une question sur le document"""
    if not context or not question:
        return "Veuillez fournir un contexte et une question"
    
    with st.spinner("Recherche de la réponse..."):
        try:
            return st.session_state.llm.answer_question(context, question)
        except Exception as e:
            return f"Erreur lors de la génération de la réponse: {str(e)}"

def calculate_compatibility(cv_text, job_desc):
    """Calcule la compatibilité CV-Offre"""
    if not cv_text or not job_desc:
        return {"compatibility": 0, "explanation": "Veuillez fournir un CV et une description de poste"}
    
    with st.spinner("Analyse de compatibilité en cours..."):
        try:
            return st.session_state.llm.calculate_compatibility(cv_text, job_desc)
        except Exception as e:
            return {"compatibility": 0, "explanation": f"Erreur lors du calcul de compatibilité: {str(e)}"}

# Page principale
def main():
    # En-tête personnalisé
    st.markdown("""
    <div class="main-header">
        🤖 Agent IA d'Analyse et de Matching de CV
        <div style="font-size: 1.2rem; margin-top: 0.5rem; opacity: 0.9;">
            Outil d'analyse avancée et d'évaluation de compatibilité CV-Offre
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation par onglets
    tab1, tab2, tab3 = st.tabs(["📋 Analyse de CV", "❓ Q&R sur CV", "🔍 Matching CV-Offre"])
    
    with tab1:  # Onglet Analyse de CV
        st.markdown("### Téléchargez un CV pour commencer l'analyse")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            uploaded_file = st.file_uploader("Sélectionnez un fichier (PDF ou DOCX)", 
                                          type=["pdf", "docx"],
                                          label_visibility="collapsed")
        
        with col2:
            st.markdown("""
            <div style="display: flex; flex-direction: column; gap: 10px; margin-top: 1.5rem;">
                <button onclick="document.querySelector('input[type=file]').click()" 
                        style="background: #4CAF50; color: white; border: none; padding: 10px; border-radius: 5px; cursor: pointer;">
                    📤 Parcourir les fichiers
                </button>
            </div>
            """, unsafe_allow_html=True)
        
        if uploaded_file:
            with st.spinner("Analyse du CV en cours..."):
                st.session_state.text = extract_text_from_file(uploaded_file)
                
                # Affichage des résultats dans une carte
                with st.container():
                    st.markdown("""
                    <div class="card">
                        <h3 style="color: #1a2980; margin-top: 0;">📋 Résumé du CV</h3>
                    """, unsafe_allow_html=True)
                    
                    # Vérifier si on a déjà un résumé généré
                    if 'generated_summary' not in st.session_state:
                        st.session_state.generated_summary = None
                    
                    # Afficher le résumé s'il existe déjà
                    if st.session_state.generated_summary:
                        st.markdown(f"""
                        <div style="margin: 1rem 0; padding: 1rem; background: #f8f9fa; border-radius: 5px; color: #000000;">
                            {st.session_state.generated_summary}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Bouton pour générer le résumé
                    if st.button("Générer un résumé", key="summarize_btn"):
                        with st.spinner("Génération du résumé en cours..."):
                            summary = display_summary(st.session_state.text)
                            st.session_state.generated_summary = summary
                            st.rerun()  # Recharge la page pour afficher le résumé
                    
                    # Afficher le bouton de téléchargement si un résumé existe
                    if st.session_state.generated_summary:
                        # Bouton de téléchargement
                        st.download_button(
                            label="💾 Télécharger le résumé",
                            data=st.session_state.generated_summary,
                            file_name="resume_summary.txt",
                            mime="text/plain",
                            use_container_width=True,
                            key="download_btn"
                        )
                    
                    st.markdown("</div>", unsafe_allow_html=True)
    
    with tab2:  # Onglet Question/Réponse
        st.markdown("### Posez des questions sur le CV analysé")
        
        if not st.session_state.get('text'):
            st.warning("Veuillez d'abord analyser un CV dans l'onglet 'Analyse de CV'.")
        else:
            question = st.text_input("Votre question :", 
                                   placeholder="Quelles sont les compétences techniques ?")
            
            if question:
                with st.spinner("Recherche de la réponse..."):
                    response = answer_question(st.session_state.text, question)
                    # Échapper les caractères HTML pour éviter les problèmes d'affichage
                    escaped_response = html.escape(response)
                    st.markdown(f"""
                    <div class="card">
                        <h4 style="margin-top: 0; color: #1a2980;">Réponse :</h4>
                        <div class="response-box">
                            <span style="color:#000000;">{escaped_response}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
    
    with tab3:  # Onglet Matching CV-Offre
        st.markdown("### Évaluez la compatibilité entre un CV et une offre d'emploi")
        
        col1, col2 = st.columns(2, gap="large")
        
        with col1:
            st.markdown("#### 📄 CV Candidat")
            cv_upload = st.file_uploader("Téléchargez un CV", 
                                       type=["pdf", "docx"], 
                                       key="cv_upload",
                                       label_visibility="collapsed")
            
            if cv_upload:
                cv_text = extract_text_from_file(cv_upload)
                st.session_state.cv_text = cv_text
                st.success("✅ CV analysé avec succès")
        
        with col2:
            st.markdown("#### 📋 Offre d'emploi")
            job_upload = st.file_uploader("Téléchargez l'offre d'emploi", 
                                        type=["pdf", "docx", "txt"], 
                                        key="job_upload",
                                        label_visibility="collapsed")
            
            if job_upload:
                job_text = extract_text_from_file(job_upload)
                st.session_state.job_text = job_text
                st.success("✅ Offre d'emploi analysée avec succès")
        
        # Bouton d'analyse
        if st.button("🔍 Analyser la compatibilité", 
                    type="primary",
                    use_container_width=True,
                    disabled=not (st.session_state.get('cv_text') and st.session_state.get('job_text'))):
            
            with st.spinner("🔍 Évaluation de la compatibilité en cours..."):
                result = calculate_compatibility(
                    st.session_state.cv_text, 
                    st.session_state.job_text
                )
                
                # Affichage des résultats
                st.markdown("## 📊 Résultats de l'analyse")
                
                # Score de compatibilité avec indicateur visuel
                compatibility = result.get('compatibility', 0)
                
                # Déterminer la couleur en fonction du score
                if compatibility >= 70:
                    color = "#4CAF50"  # Vert
                    emoji = "🎯"
                elif compatibility >= 40:
                    color = "#FFC107"  # Jaune
                    emoji = "🤔"
                else:
                    color = "#F44336"  # Rouge
                    emoji = "⚠️"
                
                # Afficher le score dans une carte
                st.markdown(f"""
                <div class="card" style="border-left: 5px solid {color};">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <h3 style="margin: 0;">Score de compatibilité</h3>
                        <div style="font-size: 2rem;">{emoji}</div>
                    </div>
                    <div style="font-size: 3rem; font-weight: bold; text-align: center; margin: 1rem 0; color: {color};">
                        {compatibility}%
                    </div>
                    <div style="height: 10px; background: #f0f0f0; border-radius: 5px; margin: 1rem 0;">
                        <div style="height: 100%; width: {compatibility}%; background: {color}; border-radius: 5px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Détails de l'évaluation
                col1, col2 = st.columns(2, gap="large")
                
                with col1:
                    st.markdown("### ✅ Points forts")
                    for point in result.get('points_forts', ["Aucun point fort identifié"]):
                        st.markdown(f"""
                        <div style="background:#E8F5E9; padding:0.8rem; border-radius:8px; margin-bottom:0.5rem;">
                            <span style="color:#000000;">✓ {point}</span>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("### 💡 Recommandations")
                    for rec in result.get('recommandations', ["Aucune recommandation spécifique"]):
                        st.markdown(f"""
                        <div style="background:#E3F2FD; padding:0.8rem; border-radius:8px; margin-bottom:0.5rem;">
                            <span style="color:#000000;">💡 {rec}</span>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### ⚠️ Points à améliorer")
                    for point in result.get('points_faibles', ["Aucun point faible critique"])[:3]:  # Limiter à 3 points max
                        st.markdown(f"""
                        <div style="background:#FFEBEE; padding:0.8rem; border-radius:8px; margin-bottom:0.5rem;">
                            <span style="color:#000000;">⚠️ {point}</span>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Explication détaillée
                with st.expander("📝 Voir l'analyse détaillée", expanded=False):
                    st.markdown(result.get('explanation', 'Aucune explication disponible'))
                    
                    # Stocker le contenu du rapport dans la session
                    if 'report_content' not in st.session_state:
                        st.session_state.report_content = f"""# Rapport d'analyse de compatibilité CV-Offre
                        
## 📊 Score de compatibilité
{compatibility}% - {emoji}

## ✅ Points forts
{chr(10).join(['• ' + point for point in result.get('points_forts', ['Aucun point fort identifié'])]).strip()}

## 💡 Recommandations
{chr(10).join(['• ' + rec for rec in result.get('recommandations', ['Aucune recommandation spécifique'])]).strip()}

## ⚠️ Points à améliorer
{chr(10).join(['• ' + point for point in result.get('points_faibles', ['Aucun point faible critique'])[:3]]).strip()}

## 📝 Analyse détaillée
{result.get('explanation', 'Aucune explication disponible')}
"""
                    
                    # Afficher le bouton de téléchargement
                    st.download_button(
                        label="📥 Télécharger le rapport complet",
                        data=st.session_state.report_content,
                        file_name="rapport_analyse.txt",
                        mime="text/plain",
                        use_container_width=True,
                        type="primary",
                        key="download_report_btn"
                    )

# Initialisation de l'application
if __name__ == "__main__":
    initialize_session_state()
    main()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Agent IA de traitement de CV - Projet PFA</p>
        <p>Technologies : Streamlit, Ollama, Mistral 7B</p>
    </div>
    """, unsafe_allow_html=True)