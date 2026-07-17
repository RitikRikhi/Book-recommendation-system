"""
Utility functions for the Book Recommendation System.
Provides helper functions for common operations.
"""

import os
import json
import pickle
import joblib
from typing import Any, List, Dict, Optional
from pathlib import Path
import pandas as pd
from src.logger import get_logger


class Utils:
    """
    A class containing utility functions for the application.
    """
    
    @staticmethod
    def save_model(model: Any, filepath: str) -> None:
        """
        Save a model using joblib.
        
        Args:
            model: The model to save
            filepath: Path to save the model
        """
        logger = get_logger('utils')
        try:
            # Create directory if it doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            joblib.dump(model, filepath)
            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    @staticmethod
    def load_model(filepath: str) -> Any:
        """
        Load a model using joblib.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            The loaded model
        """
        logger = get_logger('utils')
        try:
            if not os.path.exists(filepath):
                logger.warning(f"Model file not found at {filepath}")
                return None
            
            model = joblib.load(filepath)
            logger.info(f"Model loaded from {filepath}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    @staticmethod
    def save_dataframe(df: pd.DataFrame, filepath: str, format: str = 'csv') -> None:
        """
        Save a DataFrame to file.
        
        Args:
            df: DataFrame to save
            filepath: Path to save the file
            format: File format ('csv', 'parquet', 'pickle')
        """
        logger = get_logger('utils')
        try:
            # Create directory if it doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            if format == 'csv':
                df.to_csv(filepath, index=False)
            elif format == 'parquet':
                df.to_parquet(filepath, index=False)
            elif format == 'pickle':
                df.to_pickle(filepath)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"DataFrame saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving DataFrame: {str(e)}")
            raise
    
    @staticmethod
    def load_dataframe(filepath: str, format: str = 'csv') -> pd.DataFrame:
        """
        Load a DataFrame from file.
        
        Args:
            filepath: Path to load the file from
            format: File format ('csv', 'parquet', 'pickle')
            
        Returns:
            Loaded DataFrame
        """
        logger = get_logger('utils')
        try:
            if not os.path.exists(filepath):
                logger.warning(f"File not found at {filepath}")
                return pd.DataFrame()
            
            if format == 'csv':
                df = pd.read_csv(filepath)
            elif format == 'parquet':
                df = pd.read_parquet(filepath)
            elif format == 'pickle':
                df = pd.read_pickle(filepath)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"DataFrame loaded from {filepath}")
            return df
        except Exception as e:
            logger.error(f"Error loading DataFrame: {str(e)}")
            raise
    
    @staticmethod
    def save_json(data: Dict, filepath: str) -> None:
        """
        Save data to JSON file.
        
        Args:
            data: Dictionary to save
            filepath: Path to save the file
        """
        logger = get_logger('utils')
        try:
            # Create directory if it doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"JSON saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving JSON: {str(e)}")
            raise
    
    @staticmethod
    def load_json(filepath: str) -> Dict:
        """
        Load data from JSON file.
        
        Args:
            filepath: Path to load the file from
            
        Returns:
            Loaded dictionary
        """
        logger = get_logger('utils')
        try:
            if not os.path.exists(filepath):
                logger.warning(f"JSON file not found at {filepath}")
                return {}
            
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"JSON loaded from {filepath}")
            return data
        except Exception as e:
            logger.error(f"Error loading JSON: {str(e)}")
            raise
    
    @staticmethod
    def format_number(num: float, decimals: int = 2) -> str:
        """
        Format a number for display.
        
        Args:
            num: Number to format
            decimals: Number of decimal places
            
        Returns:
            Formatted string
        """
        if num >= 1000000:
            return f"{num/1000000:.{decimals}f}M"
        elif num >= 1000:
            return f"{num/1000:.{decimals}f}K"
        else:
            return f"{num:.{decimals}f}"
    
    @staticmethod
    def get_book_cover_url(isbn: str, size: str = 'M') -> str:
        """
        Get book cover URL from ISBN.
        
        Args:
            isbn: Book ISBN
            size: Image size ('S', 'M', 'L')
            
        Returns:
            Image URL
        """
        # Using OpenLibrary API for book covers
        return f"https://covers.openlibrary.org/b/isbn/{isbn}-{size.lower()}.jpg"
    
    @staticmethod
    def truncate_text(text: str, max_length: int = 100) -> str:
        """
        Truncate text to maximum length.
        
        Args:
            text: Text to truncate
            max_length: Maximum length
            
        Returns:
            Truncated text
        """
        if not text or pd.isna(text):
            return ""
        
        if len(text) <= max_length:
            return text
        
        return text[:max_length-3] + "..."
    
    @staticmethod
    def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
        """
        Safely divide two numbers.
        
        Args:
            numerator: Numerator
            denominator: Denominator
            default: Default value if division fails
            
        Returns:
            Division result or default
        """
        try:
            if denominator == 0:
                return default
            return numerator / denominator
        except:
            return default
    
    @staticmethod
    def create_directory(directory: str) -> None:
        """
        Create a directory if it doesn't exist.
        
        Args:
            directory: Directory path
        """
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def file_exists(filepath: str) -> bool:
        """
        Check if a file exists.
        
        Args:
            filepath: File path
            
        Returns:
            True if file exists, False otherwise
        """
        return os.path.exists(filepath)
    
    @staticmethod
    def get_file_size(filepath: str) -> str:
        """
        Get human-readable file size.
        
        Args:
            filepath: File path
            
        Returns:
            Human-readable file size
        """
        if not os.path.exists(filepath):
            return "0 B"
        
        size_bytes = os.path.getsize(filepath)
        
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        
        return f"{size_bytes:.2f} TB"
    
    @staticmethod
    def list_files(directory: str, extension: Optional[str] = None) -> List[str]:
        """
        List files in a directory.
        
        Args:
            directory: Directory path
            extension: Optional file extension filter
            
        Returns:
            List of file paths
        """
        if not os.path.exists(directory):
            return []
        
        files = []
        for file in os.listdir(directory):
            filepath = os.path.join(directory, file)
            if os.path.isfile(filepath):
                if extension is None or file.endswith(extension):
                    files.append(filepath)
        
        return sorted(files)
    
    @staticmethod
    def clean_isbn(isbn: str) -> str:
        """
        Clean ISBN by removing hyphens and spaces.
        
        Args:
            isbn: ISBN string
            
        Returns:
            Cleaned ISBN
        """
        if pd.isna(isbn):
            return ""
        return str(isbn).replace('-', '').replace(' ', '').strip()
    
    @staticmethod
    def validate_isbn(isbn: str) -> bool:
        """
        Validate ISBN format.
        
        Args:
            isbn: ISBN string
            
        Returns:
            True if valid, False otherwise
        """
        isbn = Utils.clean_isbn(isbn)
        if not isbn:
            return False
        
        # ISBN-10 or ISBN-13
        return len(isbn) in [10, 13] and isbn.isdigit()
    
    @staticmethod
    def get_color_palette() -> Dict[str, str]:
        """
        Get the application color palette.
        
        Returns:
            Dictionary of color codes
        """
        return {
            'primary': '#2563EB',
            'background': '#0F172A',
            'card': '#1E293B',
            'success': '#22C55E',
            'warning': '#F59E0B',
            'danger': '#EF4444',
            'text': '#F8FAFC',
            'text_secondary': '#94A3B8'
        }
    
    @staticmethod
    def get_rating_color(rating: float) -> str:
        """
        Get color based on rating.
        
        Args:
            rating: Rating value (0-10)
            
        Returns:
            Color code
        """
        if rating >= 8:
            return '#22C55E'  # Green
        elif rating >= 6:
            return '#F59E0B'  # Orange
        elif rating >= 4:
            return '#EAB308'  # Yellow
        else:
            return '#EF4444'  # Red
