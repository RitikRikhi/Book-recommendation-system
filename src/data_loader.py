"""
Data loader module for the Book Recommendation System.
Handles loading and initial validation of the book dataset.
"""

import os
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
from src.logger import get_logger


class DataLoader:
    """
    A class to load and validate book recommendation datasets.
    """
    
    def __init__(self, data_dir: str = 'dataset'):
        """
        Initialize the DataLoader.
        
        Args:
            data_dir: Directory containing the dataset files
        """
        self.data_dir = data_dir
        self.logger = get_logger('data_loader')
        self.books_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.users_df: Optional[pd.DataFrame] = None
    
    def load_books(self, filename: str = 'Books.csv') -> pd.DataFrame:
        """
        Load the books dataset.
        
        Args:
            filename: Name of the books CSV file
            
        Returns:
            DataFrame containing books data
        """
        try:
            file_path = os.path.join(self.data_dir, filename)
            self.logger.info(f"Loading books from {file_path}")
            
            if not os.path.exists(file_path):
                self.logger.warning(f"Books file not found at {file_path}")
                # Return empty DataFrame with expected columns
                return pd.DataFrame(columns=[
                    'ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication',
                    'Publisher', 'Image-URL-S', 'Image-URL-M', 'Image-URL-L'
                ])
            
            self.books_df = pd.read_csv(
                file_path,
                encoding='latin-1',
                low_memory=False,
                on_bad_lines='warn'
            )
            
            self.logger.info(f"Loaded {len(self.books_df)} books")
            return self.books_df
            
        except Exception as e:
            self.logger.error(f"Error loading books: {str(e)}")
            raise
    
    def load_ratings(self, filename: str = 'Ratings.csv') -> pd.DataFrame:
        """
        Load the ratings dataset.
        
        Args:
            filename: Name of the ratings CSV file
            
        Returns:
            DataFrame containing ratings data
        """
        try:
            file_path = os.path.join(self.data_dir, filename)
            self.logger.info(f"Loading ratings from {file_path}")
            
            if not os.path.exists(file_path):
                self.logger.warning(f"Ratings file not found at {file_path}")
                # Return empty DataFrame with expected columns
                return pd.DataFrame(columns=['User-ID', 'ISBN', 'Book-Rating'])
            
            self.ratings_df = pd.read_csv(
                file_path,
                encoding='latin-1',
                low_memory=False,
                on_bad_lines='warn'
            )
            
            self.logger.info(f"Loaded {len(self.ratings_df)} ratings")
            return self.ratings_df
            
        except Exception as e:
            self.logger.error(f"Error loading ratings: {str(e)}")
            raise
    
    def load_users(self, filename: str = 'Users.csv') -> pd.DataFrame:
        """
        Load the users dataset.
        
        Args:
            filename: Name of the users CSV file
            
        Returns:
            DataFrame containing users data
        """
        try:
            file_path = os.path.join(self.data_dir, filename)
            self.logger.info(f"Loading users from {file_path}")
            
            if not os.path.exists(file_path):
                self.logger.warning(f"Users file not found at {file_path}")
                # Return empty DataFrame with expected columns
                return pd.DataFrame(columns=['User-ID', 'Location', 'Age'])
            
            self.users_df = pd.read_csv(
                file_path,
                encoding='latin-1',
                low_memory=False,
                on_bad_lines='warn'
            )
            
            self.logger.info(f"Loaded {len(self.users_df)} users")
            return self.users_df
            
        except Exception as e:
            self.logger.error(f"Error loading users: {str(e)}")
            raise
    
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all datasets at once.
        
        Returns:
            Tuple of (books_df, ratings_df, users_df)
        """
        self.logger.info("Loading all datasets")
        books = self.load_books()
        ratings = self.load_ratings()
        users = self.load_users()
        return books, ratings, users
    
    def validate_data(self) -> bool:
        """
        Validate that all required data is loaded.
        
        Returns:
            True if all data is loaded and valid, False otherwise
        """
        if self.books_df is None or self.books_df.empty:
            self.logger.warning("Books data is not loaded or empty")
            return False
        
        if self.ratings_df is None or self.ratings_df.empty:
            self.logger.warning("Ratings data is not loaded or empty")
            return False
        
        if self.users_df is None or self.users_df.empty:
            self.logger.warning("Users data is not loaded or empty")
            return False
        
        self.logger.info("All datasets loaded and validated successfully")
        return True
    
    def get_data_summary(self) -> dict:
        """
        Get a summary of the loaded data.
        
        Returns:
            Dictionary containing data statistics
        """
        summary = {
            'books_count': len(self.books_df) if self.books_df is not None else 0,
            'ratings_count': len(self.ratings_df) if self.ratings_df is not None else 0,
            'users_count': len(self.users_df) if self.users_df is not None else 0,
            'books_columns': list(self.books_df.columns) if self.books_df is not None else [],
            'ratings_columns': list(self.ratings_df.columns) if self.ratings_df is not None else [],
            'users_columns': list(self.users_df.columns) if self.users_df is not None else [],
        }
        return summary
