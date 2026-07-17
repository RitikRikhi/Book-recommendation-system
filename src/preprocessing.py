"""
Preprocessing module for the Book Recommendation System.
Handles data cleaning, feature engineering, and transformation.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
from src.logger import get_logger


class DataPreprocessor:
    """
    A class to preprocess book recommendation data.
    """
    
    def __init__(self):
        """Initialize the DataPreprocessor."""
        self.logger = get_logger('preprocessor')
        self.processed_books: Optional[pd.DataFrame] = None
        self.processed_ratings: Optional[pd.DataFrame] = None
        self.processed_users: Optional[pd.DataFrame] = None
        self.merged_df: Optional[pd.DataFrame] = None
    
    def clean_books(self, books_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the books dataset.
        
        Args:
            books_df: Raw books DataFrame
            
        Returns:
            Cleaned books DataFrame
        """
        self.logger.info("Cleaning books data")
        
        if books_df.empty:
            self.logger.warning("Books DataFrame is empty, returning as-is")
            return books_df
        
        # Create a copy to avoid modifying original
        books = books_df.copy()
        
        # Remove duplicates
        initial_count = len(books)
        books = books.drop_duplicates(subset=['ISBN', 'Book-Title'], keep='first')
        duplicates_removed = initial_count - len(books)
        self.logger.info(f"Removed {duplicates_removed} duplicate books")
        
        # Handle missing values
        books['Book-Author'].fillna('Unknown', inplace=True)
        books['Publisher'].fillna('Unknown', inplace=True)
        books['Year-Of-Publication'].fillna(0, inplace=True)
        
        # Clean year of publication (remove invalid years)
        books['Year-Of-Publication'] = pd.to_numeric(
            books['Year-Of-Publication'], errors='coerce'
        ).fillna(0).astype(int)
        
        # Filter out invalid years (before 1800 or after current year)
        current_year = pd.Timestamp.now().year
        books = books[
            (books['Year-Of-Publication'] >= 1800) & 
            (books['Year-Of-Publication'] <= current_year)
        ]
        
        # Clean book titles (strip whitespace)
        books['Book-Title'] = books['Book-Title'].str.strip()
        books['Book-Author'] = books['Book-Author'].str.strip()
        books['Publisher'] = books['Publisher'].str.strip()
        
        # Remove books with missing ISBN
        books = books[books['ISBN'].notna()]
        books = books[books['ISBN'] != '']
        
        self.logger.info(f"Books cleaned: {len(books)} books remaining")
        self.processed_books = books
        return books
    
    def clean_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the ratings dataset.
        
        Args:
            ratings_df: Raw ratings DataFrame
            
        Returns:
            Cleaned ratings DataFrame
        """
        self.logger.info("Cleaning ratings data")
        
        if ratings_df.empty:
            self.logger.warning("Ratings DataFrame is empty, returning as-is")
            return ratings_df
        
        # Create a copy to avoid modifying original
        ratings = ratings_df.copy()
        
        # Remove duplicates
        initial_count = len(ratings)
        ratings = ratings.drop_duplicates(subset=['User-ID', 'ISBN'], keep='first')
        duplicates_removed = initial_count - len(ratings)
        self.logger.info(f"Removed {duplicates_removed} duplicate ratings")
        
        # Remove implicit ratings (rating of 0)
        ratings = ratings[ratings['Book-Rating'] > 0]
        
        # Ensure rating is within valid range (1-10)
        ratings = ratings[(ratings['Book-Rating'] >= 1) & (ratings['Book-Rating'] <= 10)]
        
        # Handle missing values
        ratings = ratings.dropna(subset=['User-ID', 'ISBN', 'Book-Rating'])
        
        self.logger.info(f"Ratings cleaned: {len(ratings)} ratings remaining")
        self.processed_ratings = ratings
        return ratings
    
    def clean_users(self, users_df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the users dataset.
        
        Args:
            users_df: Raw users DataFrame
            
        Returns:
            Cleaned users DataFrame
        """
        self.logger.info("Cleaning users data")
        
        if users_df.empty:
            self.logger.warning("Users DataFrame is empty, returning as-is")
            return users_df
        
        # Create a copy to avoid modifying original
        users = users_df.copy()
        
        # Remove duplicates
        initial_count = len(users)
        users = users.drop_duplicates(subset=['User-ID'], keep='first')
        duplicates_removed = initial_count - len(users)
        self.logger.info(f"Removed {duplicates_removed} duplicate users")
        
        # Handle missing values
        users['Location'].fillna('Unknown', inplace=True)
        users['Age'].fillna(np.nan, inplace=True)
        
        # Clean age (remove invalid ages)
        users['Age'] = pd.to_numeric(users['Age'], errors='coerce')
        users = users[(users['Age'] >= 5) & (users['Age'] <= 100)]
        
        self.logger.info(f"Users cleaned: {len(users)} users remaining")
        self.processed_users = users
        return users
    
    def merge_datasets(
        self, 
        books_df: pd.DataFrame, 
        ratings_df: pd.DataFrame,
        users_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Merge books and ratings datasets.
        
        Args:
            books_df: Cleaned books DataFrame
            ratings_df: Cleaned ratings DataFrame
            users_df: Optional cleaned users DataFrame
            
        Returns:
            Merged DataFrame
        """
        self.logger.info("Merging datasets")
        
        # Merge ratings with books
        merged = ratings_df.merge(
            books_df[['ISBN', 'Book-Title', 'Book-Author', 'Publisher', 'Year-Of-Publication']],
            on='ISBN',
            how='inner'
        )
        
        # Merge with users if provided
        if users_df is not None and not users_df.empty:
            merged = merged.merge(
                users_df[['User-ID', 'Location', 'Age']],
                on='User-ID',
                how='left'
            )
        
        self.logger.info(f"Merged dataset created with {len(merged)} records")
        self.merged_df = merged
        return merged
    
    def create_user_item_matrix(
        self, 
        ratings_df: pd.DataFrame,
        min_ratings: int = 100
    ) -> pd.DataFrame:
        """
        Create a user-item matrix for collaborative filtering.
        
        Args:
            ratings_df: Cleaned ratings DataFrame
            min_ratings: Minimum number of ratings for a book to be included
            
        Returns:
            User-item matrix
        """
        self.logger.info("Creating user-item matrix")
        
        # Filter books with minimum ratings
        book_counts = ratings_df['ISBN'].value_counts()
        popular_books = book_counts[book_counts >= min_ratings].index
        filtered_ratings = ratings_df[ratings_df['ISBN'].isin(popular_books)]
        
        # Filter users with minimum ratings
        user_counts = filtered_ratings['User-ID'].value_counts()
        active_users = user_counts[user_counts >= 50].index
        filtered_ratings = filtered_ratings[filtered_ratings['User-ID'].isin(active_users)]
        
        # Create pivot table
        user_item_matrix = filtered_ratings.pivot_table(
            index='User-ID',
            columns='ISBN',
            values='Book-Rating',
            fill_value=0
        )
        
        self.logger.info(f"User-item matrix created: {user_item_matrix.shape}")
        return user_item_matrix
    
    def normalize_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize ratings to 0-1 scale.
        
        Args:
            ratings_df: Ratings DataFrame
            
        Returns:
            DataFrame with normalized ratings
        """
        self.logger.info("Normalizing ratings")
        
        ratings = ratings_df.copy()
        ratings['Normalized-Rating'] = ratings['Book-Rating'] / 10.0
        
        return ratings
    
    def calculate_book_statistics(
        self, 
        merged_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate statistics for each book.
        
        Args:
            merged_df: Merged DataFrame
            
        Returns:
            DataFrame with book statistics
        """
        self.logger.info("Calculating book statistics")
        
        book_stats = merged_df.groupby('ISBN').agg({
            'Book-Rating': ['count', 'mean', 'std'],
            'Book-Title': 'first',
            'Book-Author': 'first',
            'Publisher': 'first',
            'Year-Of-Publication': 'first'
        }).reset_index()
        
        # Flatten column names
        book_stats.columns = [
            'ISBN', 'Rating-Count', 'Mean-Rating', 'Std-Rating',
            'Book-Title', 'Book-Author', 'Publisher', 'Year-Of-Publication'
        ]
        
        # Fill NaN std with 0
        book_stats['Std-Rating'].fillna(0, inplace=True)
        
        # Calculate weighted rating (Bayesian average)
        C = book_stats['Mean-Rating'].mean()
        m = book_stats['Rating-Count'].quantile(0.5)
        
        def weighted_rating(row):
            v = row['Rating-Count']
            R = row['Mean-Rating']
            return (v / (v + m) * R) + (m / (v + m) * C)
        
        book_stats['Weighted-Rating'] = book_stats.apply(weighted_rating, axis=1)
        
        self.logger.info(f"Book statistics calculated for {len(book_stats)} books")
        return book_stats
    
    def create_content_features(
        self, 
        books_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create content-based features for books.
        
        Args:
            books_df: Cleaned books DataFrame
            
        Returns:
            DataFrame with content features
        """
        self.logger.info("Creating content features")
        
        books = books_df.copy()
        
        # Combine author and publisher for content similarity
        books['Content-Features'] = (
            books['Book-Author'] + ' ' + 
            books['Publisher'] + ' ' + 
            books['Year-Of-Publication'].astype(str)
        )
        
        # Clean the features
        books['Content-Features'] = books['Content-Features'].str.lower()
        books['Content-Features'] = books['Content-Features'].str.replace('[^\w\s]', ' ', regex=True)
        books['Content-Features'] = books['Content-Features'].str.replace('\s+', ' ', regex=True).str.strip()
        
        return books
    
    def preprocess_pipeline(
        self, 
        books_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        users_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run the complete preprocessing pipeline.
        
        Args:
            books_df: Raw books DataFrame
            ratings_df: Raw ratings DataFrame
            users_df: Raw users DataFrame
            
        Returns:
            Tuple of (cleaned_books, cleaned_ratings, cleaned_users, merged_df)
        """
        self.logger.info("Starting preprocessing pipeline")
        
        # Clean all datasets
        cleaned_books = self.clean_books(books_df)
        cleaned_ratings = self.clean_ratings(ratings_df)
        cleaned_users = self.clean_users(users_df)
        
        # Merge datasets
        merged_df = self.merge_datasets(cleaned_books, cleaned_ratings, cleaned_users)
        
        # Calculate book statistics
        book_stats = self.calculate_book_statistics(merged_df)
        
        self.logger.info("Preprocessing pipeline completed")
        return cleaned_books, cleaned_ratings, cleaned_users, merged_df
