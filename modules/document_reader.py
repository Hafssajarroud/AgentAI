"""
Module pour la lecture et l'extraction de contenu de documents
Supporte les formats PDF, Word et fichiers texte
"""

import os
import logging
from typing import Optional, Dict, Any
from pathlib import Path

try:
    import pypdf
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False
    logging.warning("pypdf non installé. Lecture PDF indisponible.")

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    logging.warning("python-docx non installé. Lecture Word indisponible.")


class DocumentReader:
    """
    Classe pour lire et extraire le contenu de différents types de documents
    """
    
    def __init__(self):
        """Initialise le lecteur de documents"""
        self.supported_formats = ['.txt', '.pdf', '.docx']
        self.logger = logging.getLogger(__name__)
    
    def read_document(self, file_path: str) -> Dict[str, Any]:
        """
        Lit un document et extrait son contenu
        
        Args:
            file_path: Chemin vers le fichier document
            
        Returns:
            Dictionnaire contenant le contenu et métadonnées du document
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Fichier non trouvé: {file_path}")
        
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext not in self.supported_formats:
            raise ValueError(f"Format non supporté: {file_ext}")
        
        try:
            if file_ext == '.txt':
                content = self._read_text_file(file_path)
            elif file_ext == '.pdf':
                content = self._read_pdf_file(file_path)
            elif file_ext == '.docx':
                content = self._read_docx_file(file_path)
            
            # Métadonnées du document
            metadata = {
                'filename': os.path.basename(file_path),
                'file_path': file_path,
                'file_size': os.path.getsize(file_path),
                'file_type': file_ext,
                'page_count': self._count_pages(file_path, file_ext),
                'word_count': len(content.split()) if content else 0,
                'char_count': len(content) if content else 0
            }
            
            return {
                'content': content,
                'metadata': metadata,
                'success': True,
                'error': None
            }
            
        except Exception as e:
            self.logger.error(f"Erreur lecture fichier {file_path}: {str(e)}")
            return {
                'content': '',
                'metadata': {},
                'success': False,
                'error': str(e)
            }
    
    def _read_text_file(self, file_path: str) -> str:
        """Lit un fichier texte"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # Essai avec un autre encodage
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
    
    def _read_pdf_file(self, file_path: str) -> str:
        """Lit un fichier PDF"""
        if not PYPDF_AVAILABLE:
            raise ImportError("pypdf est requis pour lire les fichiers PDF")
        
        content = []
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():
                            content.append(page_text)
                    except Exception as e:
                        self.logger.warning(f"Erreur extraction page {page_num}: {str(e)}")
                        continue
            
            return '\n'.join(content)
            
        except Exception as e:
            raise Exception(f"Erreur lecture PDF: {str(e)}")
    
    def _read_docx_file(self, file_path: str) -> str:
        """Lit un fichier Word (.docx)"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx est requis pour lire les fichiers Word")
        
        try:
            doc = Document(file_path)
            content = []
            
            # Extraction des paragraphes
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content.append(paragraph.text)
            
            # Extraction des tableaux
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        content.append(' | '.join(row_text))
            
            return '\n'.join(content)
            
        except Exception as e:
            raise Exception(f"Erreur lecture Word: {str(e)}")
    
    def _count_pages(self, file_path: str, file_ext: str) -> int:
        """Compte le nombre de pages dans le document"""
        try:
            if file_ext == '.pdf':
                with open(file_path, 'rb') as file:
                    pdf_reader = pypdf.PdfReader(file)
                    return len(pdf_reader.pages)
            elif file_ext == '.docx':
                doc = Document(file_path)
                # Approximation basée sur les paragraphes
                return max(1, len(doc.paragraphs) // 15)
            else:
                return 1
        except:
            return 1
    
    def get_document_info(self, file_path: str) -> Dict[str, Any]:
        """
        Retourne les informations d'un document sans lire le contenu
        
        Args:
            file_path: Chemin vers le fichier
            
        Returns:
            Dictionnaire avec les métadonnées du document
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Fichier non trouvé: {file_path}")
        
        file_ext = Path(file_path).suffix.lower()
        
        return {
            'filename': os.path.basename(file_path),
            'file_path': file_path,
            'file_size': os.path.getsize(file_path),
            'file_type': file_ext,
            'is_supported': file_ext in self.supported_formats
        }
    
    def batch_read_documents(self, file_paths: list) -> list:
        """
        Lit plusieurs documents en lot
        
        Args:
            file_paths: Liste des chemins de fichiers
            
        Returns:
            Liste des résultats de lecture pour chaque document
        """
        results = []
        for file_path in file_paths:
            result = self.read_document(file_path)
            results.append(result)
        
        return results


# Fonctions utilitaires
def clean_text(text: str) -> str:
    """
    Nettoie le texte extrait en supprimant les caractères indésirables
    et en normalisant les espaces
    """
    if not text:
        return ""
    
    # Suppression des espaces multiples
    import re
    text = re.sub(r'\s+', ' ', text)
    
    # Suppression des caractères de contrôle
    text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
    
    return text.strip()


def validate_document(file_path: str) -> bool:
    """
    Vérifie si un document est valide et peut être lu
    """
    if not os.path.exists(file_path):
        return False
    
    file_ext = Path(file_path).suffix.lower()
    reader = DocumentReader()
    
    return file_ext in reader.supported_formats


if __name__ == "__main__":
    # Test du module
    logging.basicConfig(level=logging.INFO)
    
    reader = DocumentReader()
    
    # Exemple d'utilisation
    print("Lecteur de documents initialisé")
    print(f"Formats supportés: {reader.supported_formats}")
    
    # Test si un fichier est disponible
    test_file = "test.txt"
    if os.path.exists(test_file):
        result = reader.read_document(test_file)
        print(f"Résultat lecture: {result['success']}")
        if result['success']:
            print(f"Métadonnées: {result['metadata']}")
            print(f"Extrait contenu: {result['content'][:200]}...")
    else:
        print("Aucun fichier de test trouvé")
