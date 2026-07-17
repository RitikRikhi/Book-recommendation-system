"""
Content-based recommendation module for the Book Recommendation System.
Recommends books based on content similarity using TF-IDF and cosine similarity.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Optional, Tuple
from src.logger import get_logger
from src.utils import Utils


class ContentBasedRecommender:
    """
    A class to generate content-based book recommendations.
    """
    
    def __init__(self, books_df: pd.DataFrame):
        """
        Initialize the ContentBasedRecommender.
        
        Args:
            books_df: DataFrame containing books data with content features
        """
        self.books_df = books_df
        self.logger = get_logger('content_recommender')
        self.model_name = "Content-Based"
        self.tfidf_matrix = None
        self.tfidf_vectorizer = None
        self.similarity_matrix = None
        self.isbn_to_index = {}
        self.index_to_isbn = {}
    
    def create_tfidf_matrix(self, feature_column: str = 'Content-Features') -> None:
        """
        Create TF-IDF matrix from content features.
        
        Args:
            feature_column: Column name containing content features
        """
        self.logger.info("Creating TF-IDF matrix")
        
        if feature_column not in self.books_df.columns:
            self.logger.warning(f"Feature column '{feature_column}' not found")
            # Create content features if not present
            self.books_df['Content-Features'] = (
                self.books_df['Book-Author'] + ' ' + 
                self.books_df['Publisher'] + ' ' + 
                self.books_df['Year-Of-Publication'].astype(str)
            )
            feature_column = 'Content-Features'
        
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=5000,
            ngram_range=(1, 2)
        )
        
        # Create TF-IDF matrix
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.books_df[feature_column].fillna('')
        )
        
        # Create ISBN to index mapping
        self.isbn_to_index = {isbn: idx for idx, isbn in enumerate(self.books_df['ISBN'])}
        self.index_to_isbn = {idx: isbn for isbn, idx in self.isbn_to_index.items()}
        
        self.logger.info(f"TF-IDF matrix created with shape {self.tfidf_matrix.shape}")
    
    def create_similarity_matrix(self) -> None:
        """
        Create cosine similarity matrix from TF-IDF matrix.
        """
        self.logger.info("Creating similarity matrix")
        
        if self.tfidf_matrix is None:
            self.logger.warning("TF-IDF matrix not created, creating it first")
            self.create_tfidf_matrix()
        
        # Calculate cosine similarity
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        
        self.logger.info(f"Similarity matrix created with shape {self.similarity_matrix.shape}")
    
    def recommend_similar_books(
        self, 
        isbn: str, 
        n: int = 10,
        exclude_self: bool = True
    ) -> pd.DataFrame:
        """
        Recommend books similar to a given book.
        
        Args:
            isbn: ISBN of the book to find similar books for
            n: Number of recommendations
            exclude_self: Whether to exclude the input book from recommendations
            
        Returns:
            DataFrame of similar books with similarity scores
        """
        self.logger.info(f"Finding {n} similar books to ISBN: {isbn}")
        
        if isbn not in self.isbn_to_index:
            self.logger.warning(f"ISBN {isbn} not found in dataset")
            return pd.DataFrame()
        
        # Get index of the book
        book_idx = self.isbn_to_index[isbn]
        
        # Get similarity scores
        similarity_scores = list(enumerate(self.similarity_matrix[book_idx]))
        
        # Sort by similarity score (descending)
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get top n books
        if exclude_self:
            similarity_scores = similarity_scores[1:n+1]
        else:
            similarity_scores = similarity_scores[:n]
        
        # Get book indices and scores
        book_indices = [idx for idx, score in similarity_scores]
        scores = [score for idx, score in similarity_scores]
        
        # Get book details
        similar_books = self.books_df.iloc[book_indices].copy()
        similar_books['Similarity-Score'] = scores
        similar_books['Rank'] = range(1, len(similar_books) + 1)
        
        self.logger.info(f"Found {len(similar_books)} similar books")
        return similar_books
    
    def recommend_by_title(
        self, 
        title: str, 
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend books similar to a book with given title.
        
        Args:
            title: Book title
            n: Number of recommendations
            
        Returns:
            DataFrame of similar books
        """
        self.logger.info(f"Finding books similar to title: {title}")
        
        # Find book by title (case-insensitive)
        matching_books = self.books_df[
            self.books_df['Book-Title'].str.contains(title, case=False, na=False)
        ]
        
        if matching_books.empty:
            self.logger.warning(f"No books found with title: {title}")
            return pd.DataFrame()
        
        # Use the first matching book
        isbn = matching_books.iloc[0]['ISBN']
        
        return self.recommend_similar_books(isbn, n)
    
    def recommend_by_author(
        self, 
        author: str, 
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend books by the same author or similar authors.
        
        Args:
            author: Author name
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books
        """
        self.logger.info(f"Finding books by author: {author}")
        
        # Find books by author
        author_books = self.books_df[
            self.books_df['Book-Author'].str.contains(author, case=False, na=False)
        ]
        
        if author_books.empty:
            self.logger.warning(f"No books found for author: {author}")
            return pd.DataFrame()
        
        # If we have enough books by the author, return them sorted by rating
        if len(author_books) >= n:
            recommendations = author_books.head(n).copy()
            recommendations['Similarity-Score'] = 1.0
            recommendations['Rank'] = range(1, len(recommendations) + 1)
            return recommendations
        
        # Otherwise, use content-based similarity
        isbn = author_books.iloc[0]['ISBN']
        return self.recommend_similar_books(isbn, n)
    
    def recommend_by_features(
        self, 
        author: Optional[str] = None,
        publisher: Optional[str] = None,
        year: Optional[int] = None,
        n: int = 10
    ) -> pd.DataFrame:
        """
        Recommend books based on multiple features.
        
        Args:
            author: Optional author filter
            publisher: Optional publisher filter
            year: Optional year filter
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books
        """
        self.logger.info("Finding books by multiple features")
        
        filtered_books = self.books_df.copy()
        
        if author:
            filtered_books = filtered_books[
                filtered_books['Book-Author'].str.contains(author, case=False, na=False)
            ]
        
        if publisher:
            filtered_books = filtered_books[
                filtered_books['Publisher'].str.contains(publisher, case=False, na=False)
            ]
        
        if year:
            filtered_books = filtered_books[
                filtered_books['Year-Of-Publication'] == year
            ]
        
        if filtered_books.empty:
            self.logger.warning("No books found matching the criteria")
            return pd.DataFrame()
        
        recommendations = filtered_books.head(n).copy()
        recommendations['Similarity-Score'] = 1.0
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        self.logger.info(f"Found {len(recommendations)} books matching criteria")
        return recommendations
    
    def get_most_similar_pair(self) -> Tuple[str, str, float]:
        """
        Get the pair of books with highest similarity.
        
        Returns:
            Tuple of (isbn1, isbn2, similarity_score)
        """
        self.logger.info("Finding most similar book pair")
        
        if self.similarity_matrix is None:
            self.create_similarity_matrix()
        
        # Get upper triangle of similarity matrix (excluding diagonal)
        upper_triangle = np.triu(self.similarity_matrix, k=1)
        
        # Find maximum similarity
        max_idx = np.unravel_index(np.argmax(upper_triangle), upper_triangle.shape)
        max_similarity = upper_triangle[max_idx]
        
        isbn1 = self.index_to_isbn[max_idx[0]]
        isbn2 = self.index_to_isbn[max_idx[1]]
        
        self.logger.info(f"Most similar pair: {isbn1} and {isbn2} with similarity {max_similarity:.4f}")
        return isbn1, isbn2, max_similarity
    
    def get_book_similarity(self, isbn1: str, isbn2: str) -> float:
        """
        Get similarity score between two books.
        
        Args:
            isbn1: ISBN of first book
            isbn2: ISBN of second book
            
        Returns:
            Similarity score
        """
        if isbn1 not in self.isbn_to_index or isbn2 not in self.isbn_to_index:
            self.logger.warning("One or both ISBNs not found")
            return 0.0
        
        idx1 = self.isbn_to_index[isbn1]
        idx2 = self.isbn_to_index[isbn2]
        
        similarity = self.similarity_matrix[idx1][idx2]
        return similarity
    
    def save_model(self, filepath: str) -> None:
        """
        Save the content-based model.
        
        Args:
            filepath: Path to save the model
        """
        self.logger.info(f"Saving content-based model to {filepath}")
        
        model_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'similarity_matrix': self.similarity_matrix,
            'isbn_to_index': self.isbn_to_index,
            'index_to_isbn': self.index_to_isbn,
            'books_df': self.books_df
        }
        
        Utils.save_model(model_data, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'ContentBasedRecommender':
        """
        Load a content-based model.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            ContentBasedRecommender instance
        """
        logger = get_logger('content_recommender')
        logger.info(f"Loading content-based model from {filepath}")
        
        model_data = Utils.load_model(filepath)
        
        if model_data is None:
            logger.warning("Failed to load model data")
            return None
        
        # Create instance with books dataframe
        recommender = cls(model_data['books_df'])
        
        # Restore model components
        recommender.tfidf_vectorizer = model_data['tfidf_vectorizer']
        recommender.tfidf_matrix = model_data['tfidf_matrix']
        recommender.similarity_matrix = model_data['similarity_matrix']
        recommender.isbn_to_index = model_data['isbn_to_index']
        recommender.index_to_isbn = model_data['index_to_isbn']
        
        return recommender
