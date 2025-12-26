# Configuration pour l'agent IA de traitement de CV

# Configuration Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "mistral:7b-instruct-q4_0"  # ou "phi" pour un modèle plus léger

# Configuration des embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # Dimension du modèle all-MiniLM-L6-v2

# Configuration du LLM
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 500

# Configuration pour les CV
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Seuils de similarité
SIMILARITY_THRESHOLD = 0.7  # Seuil pour considérer un CV compatible

# Configuration des chemins
CV_FOLDER = "data/cv"
JOB_FOLDER = "data/jobs"
OUTPUT_FOLDER = "data/output"
