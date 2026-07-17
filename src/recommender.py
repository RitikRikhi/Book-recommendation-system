"""
Main recommender interface for the Book Recommendation System.
Provides a unified interface for all recommendation strategies.
"""

import pandas as pd
from typing import Optional, Dict, List
from src.logger import get_logger
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.popularity import PopularityRecommender
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender
from src.utils import Utils


class BookRecommender:
    """
    Main recommender class that integrates all recommendation strategies.
    """
    
    def __init__(self, data_dir: str = 'dataset'):
        """
        Initialize the BookRecommender.
        
        Args:
            data_dir: Directory containing the dataset
        """
        self.data_dir = data_dir
        self.logger = get_logger('book_recommender')
        
        # Initialize components
        self.data_loader = DataLoader(data_dir)
        self.preprocessor = DataPreprocessor()
        
        # Data containers
        self.books_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.users_df: Optional[pd.DataFrame] = None
        self.merged_df: Optional[pd.DataFrame] = None
        self.book_stats: Optional[pd.DataFrame] = None
        
        # Recommender instances
        self.popularity_recommender: Optional[PopularityRecommender] = None
        self.content_recommender: Optional[ContentBasedRecommender] = None
        self.collaborative_recommender: Optional[CollaborativeRecommender] = None
        self.hybrid_recommender: Optional[HybridRecommender] = None
        
        # System status
        self.is_initialized = False
        self.is_trained = False
    
    def initialize(self) -> bool:
        """
        Initialize the recommender system by loading and preprocessing data.
        
        Returns:
            True if initialization successful, False otherwise
        """
        self.logger.info("Initializing Book Recommender System")
        
        try:
            # Load data
            self.books_df, self.ratings_df, self.users_df = self.data_loader.load_all()
            
            # Check if data is available
            if self.books_df.empty and self.ratings_df.empty and self.users_df.empty:
                self.logger.warning("No data found. Creating sample data for demonstration.")
                self._create_sample_data()
            
            # Preprocess data
            self.books_df, self.ratings_df, self.users_df, self.merged_df = \
                self.preprocessor.preprocess_pipeline(
                    self.books_df, self.ratings_df, self.users_df
                )
            
            # Calculate book statistics
            if not self.merged_df.empty:
                self.book_stats = self.preprocessor.calculate_book_statistics(self.merged_df)
            
            # Create content features
            if not self.books_df.empty:
                self.books_df = self.preprocessor.create_content_features(self.books_df)
            
            self.is_initialized = True
            self.logger.info("Book Recommender System initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error initializing system: {str(e)}")
            return False
    
    def _create_sample_data(self) -> None:
        """Create sample data for demonstration when no dataset is available."""
        self.logger.info("Creating sample data")
        
        # Sample books
        self.books_df = pd.DataFrame({
            'ISBN': [
                '0000000001', '0000000002', '0000000003', '0000000004', '0000000005',
                '0000000006', '0000000007', '0000000008', '0000000009', '0000000010'
            ],
            'Book-Title': [
                'The Great Gatsby', 'To Kill a Mockingbird', '1984', 'Pride and Prejudice',
                'The Catcher in the Rye', 'The Hobbit', 'Fahrenheit 451', 'Moby Dick',
                'War and Peace', 'The Odyssey'
            ],
            'Book-Author': [
                'F. Scott Fitzgerald', 'Harper Lee', 'George Orwell', 'Jane Austen',
                'J.D. Salinger', 'J.R.R. Tolkien', 'Ray Bradbury', 'Herman Melville',
                'Leo Tolstoy', 'Homer'
            ],
            'Year-Of-Publication': [1925, 1960, 1949, 1813, 1951, 1937, 1953, 1851, 1869, -800],
            'Publisher': [
                'Scribner', 'J.B. Lippincott', 'Secker & Warburg', 'T. Egerton',
                'Little, Brown', 'George Allen', 'Ballantine', 'Harper & Brothers',
                'The Russian Messenger', 'Unknown'
            ],
            'Image-URL-S': [''] * 10,
            'Image-URL-M': [''] * 10,
            'Image-URL-L': [''] * 10
        })
        
        # Sample ratings
        self.ratings_df = pd.DataFrame({
            'User-ID': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
            'ISBN': [
                '0000000001', '0000000002', '0000000003',
                '0000000001', '0000000004', '0000000005',
                '0000000002', '0000000003', '0000000006',
                '0000000004', '0000000005', '0000000007',
                '0000000001', '0000000006', '0000000008'
            ],
            'Book-Rating': [9, 8, 10, 7, 9, 8, 8, 9, 10, 9, 7, 8, 10, 9, 7]
        })
        
        # Sample users
        self.users_df = pd.DataFrame({
            'User-ID': [1, 2, 3, 4, 5],
            'Location': ['New York', 'London', 'Paris', 'Tokyo', 'Sydney'],
            'Age': [25, 30, 35, 28, 32]
        })
    
    def train_models(self) -> Dict:
        """
        Train all recommendation models.
        
        Returns:
            Dictionary containing training results
        """
        self.logger.info("Training recommendation models")
        
        if not self.is_initialized:
            self.logger.warning("System not initialized. Initializing now...")
            if not self.initialize():
                return {'error': 'Failed to initialize system'}
        
        results = {}
        
        # Train popularity recommender
        try:
            if self.book_stats is not None and not self.book_stats.empty:
                self.popularity_recommender = PopularityRecommender(self.book_stats)
                results['popularity'] = {'status': 'success', 'message': 'Popularity recommender initialized'}
            else:
                results['popularity'] = {'status': 'skipped', 'message': 'No book statistics available'}
        except Exception as e:
            results['popularity'] = {'status': 'error', 'message': str(e)}
        
        # Train content-based recommender
        try:
            if self.books_df is not None and not self.books_df.empty:
                self.content_recommender = ContentBasedRecommender(self.books_df)
                self.content_recommender.create_tfidf_matrix()
                self.content_recommender.create_similarity_matrix()
                results['content'] = {'status': 'success', 'message': 'Content recommender trained'}
            else:
                results['content'] = {'status': 'skipped', 'message': 'No books data available'}
        except Exception as e:
            results['content'] = {'status': 'error', 'message': str(e)}
        
        # Train collaborative recommender
        try:
            if self.ratings_df is not None and not self.ratings_df.empty:
                self.collaborative_recommender = CollaborativeRecommender(
                    self.ratings_df, self.books_df
                )
                train_result = self.collaborative_recommender.train_svd()
                results['collaborative'] = {'status': 'success', 'message': 'Collaborative recommender trained', 'details': train_result}
            else:
                results['collaborative'] = {'status': 'skipped', 'message': 'No ratings data available'}
        except Exception as e:
            results['collaborative'] = {'status': 'error', 'message': str(e)}
        
        # Initialize hybrid recommender
        try:
            self.hybrid_recommender = HybridRecommender(
                self.popularity_recommender,
                self.content_recommender,
                self.collaborative_recommender
            )
            results['hybrid'] = {'status': 'success', 'message': 'Hybrid recommender initialized'}
        except Exception as e:
            results['hybrid'] = {'status': 'error', 'message': str(e)}
        
        self.is_trained = True
        self.logger.info("Model training completed")
        return results
    
    def recommend_popular(self, n: int = 10) -> pd.DataFrame:
        """
        Get popular book recommendations.
        
        Args:
            n: Number of recommendations
            
        Returns:
            DataFrame of popular books
        """
        if not self.is_trained:
            self.logger.warning("Models not trained. Training now...")
            self.train_models()
        
        if self.popularity_recommender:
            return self.popularity_recommender.recommend_top_books(n)
        return pd.DataFrame()
    
    def recommend_similar(self, isbn: str, n: int = 10) -> pd.DataFrame:
        """
        Get similar book recommendations.
        
        Args:
            isbn: ISBN of the book
            n: Number of recommendations
            
        Returns:
            DataFrame of similar books
        """
        if not self.is_trained:
            self.logger.warning("Models not trained. Training now...")
            self.train_models()
        
        if self.content_recommender:
            return self.content_recommender.recommend_similar_books(isbn, n)
        return pd.DataFrame()
    
    def recommend_for_user(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Get recommendations for a specific user.
        
        Args:
            user_id: User ID
            n: Number of recommendations
            
        Returns:
            DataFrame of recommended books
        """
        if not self.is_trained:
            self.logger.warning("Models not trained. Training now...")
            self.train_models()
        
        if self.collaborative_recommender:
            return self.collaborative_recommender.recommend_for_user(user_id, n)
        return pd.DataFrame()
    
    def recommend_hybrid(
        self,
        isbn: Optional[str] = None,
        user_id: Optional[int] = None,
        n: int = 10
    ) -> pd.DataFrame:
        """
        Get hybrid recommendations.
        
        Args:
            isbn: Optional ISBN for content-based
            user_id: Optional user ID for collaborative
            n: Number of recommendations
            
        Returns:
            DataFrame of hybrid recommendations
        """
        if not self.is_trained:
            self.logger.warning("Models not trained. Training now...")
            self.train_models()
        
        if self.hybrid_recommender:
            return self.hybrid_recommender.recommend(isbn=isbn, user_id=user_id, n=n)
        return pd.DataFrame()
    
    def search_books(
        self,
        query: str,
        search_by: str = 'title',
        n: int = 20
    ) -> pd.DataFrame:
        """
        Search for books.
        
        Args:
            query: Search query
            search_by: Field to search ('title', 'author', 'publisher')
            n: Number of results
            
        Returns:
            DataFrame of matching books
        """
        self.logger.info(f"Searching books by {search_by}: {query}")
        
        if self.books_df is None or self.books_df.empty:
            return pd.DataFrame()
        
        if search_by == 'title':
            results = self.books_df[
                self.books_df['Book-Title'].str.contains(query, case=False, na=False)
            ]
        elif search_by == 'author':
            results = self.books_df[
                self.books_df['Book-Author'].str.contains(query, case=False, na=False)
            ]
        elif search_by == 'publisher':
            results = self.books_df[
                self.books_df['Publisher'].str.contains(query, case=False, na=False)
            ]
        else:
            self.logger.warning(f"Invalid search field: {search_by}")
            return pd.DataFrame()
        
        return results.head(n)
    
    def get_book_details(self, isbn: str) -> Dict:
        """
        Get details for a specific book.
        
        Args:
            isbn: Book ISBN
            
        Returns:
            Dictionary containing book details
        """
        self.logger.info(f"Getting details for ISBN: {isbn}")
        
        if self.books_df is None or self.books_df.empty:
            return {}
        
        book = self.books_df[self.books_df['ISBN'] == isbn]
        
        if book.empty:
            return {}
        
        book_dict = book.iloc[0].to_dict()
        
        # Add rating statistics if available
        if self.book_stats is not None:
            stats = self.book_stats[self.book_stats['ISBN'] == isbn]
            if not stats.empty:
                book_dict.update({
                    'Rating-Count': stats.iloc[0]['Rating-Count'],
                    'Mean-Rating': stats.iloc[0]['Mean-Rating'],
                    'Weighted-Rating': stats.iloc[0]['Weighted-Rating']
                })
        
        return book_dict
    
    def get_statistics(self) -> Dict:
        """
        Get system statistics.
        
        Returns:
            Dictionary containing system statistics
        """
        stats = {
            'total_books': len(self.books_df) if self.books_df is not None else 0,
            'total_ratings': len(self.ratings_df) if self.ratings_df is not None else 0,
            'total_users': len(self.users_df) if self.users_df is not None else 0,
            'is_initialized': self.is_initialized,
            'is_trained': self.is_trained,
            'models_available': {
                'popularity': self.popularity_recommender is not None,
                'content': self.content_recommender is not None,
                'collaborative': self.collaborative_recommender is not None,
                'hybrid': self.hybrid_recommender is not None
            }
        }
        
        # Add rating statistics
        if self.book_stats is not None and not self.book_stats.empty:
            stats['average_rating'] = self.book_stats['Mean-Rating'].mean()
            stats['most_rated_book'] = self.book_stats.loc[self.book_stats['Rating-Count'].idxmax(), 'Book-Title']
        
        return stats
    
    def save_models(self, model_dir: str = 'models') -> None:
        """
        Save all trained models.
        
        Args:
            model_dir: Directory to save models
        """
        self.logger.info(f"Saving models to {model_dir}")
        
        Utils.create_directory(model_dir)
        
        if self.popularity_recommender:
            self.popularity_recommender.save_model(f'{model_dir}/popularity_model.pkl')
        
        if self.content_recommender:
            self.content_recommender.save_model(f'{model_dir}/content_model.pkl')
        
        if self.collaborative_recommender:
            self.collaborative_recommender.save_model(f'{model_dir}/collaborative_model.pkl')
        
        if self.hybrid_recommender:
            self.hybrid_recommender.save_model(f'{model_dir}/hybrid_model.json')
        
        # Save data
        if self.books_df is not None:
            Utils.save_dataframe(self.books_df, f'{model_dir}/books_df.csv')
        
        if self.book_stats is not None:
            Utils.save_dataframe(self.book_stats, f'{model_dir}/book_stats.csv')
        
        self.logger.info("Models saved successfully")
    
    def load_models(self, model_dir: str = 'models') -> None:
        """
        Load all trained models.
        
        Args:
            model_dir: Directory to load models from
        """
        self.logger.info(f"Loading models from {model_dir}")
        
        # Load data
        self.books_df = Utils.load_dataframe(f'{model_dir}/books_df.csv')
        self.book_stats = Utils.load_dataframe(f'{model_dir}/book_stats.csv')
        
        # Load recommenders
        self.popularity_recommender = PopularityRecommender.load_model(
            f'{model_dir}/popularity_model.pkl'
        )
        
        self.content_recommender = ContentBasedRecommender.load_model(
            f'{model_dir}/content_model.pkl'
        )
        
        self.collaborative_recommender = CollaborativeRecommender.load_model(
            f'{model_dir}/collaborative_model.pkl'
        )
        
        self.hybrid_recommender = HybridRecommender.load_model(
            f'{model_dir}/hybrid_model.json'
        )
        
        # Reinitialize hybrid with loaded recommenders
        if self.hybrid_recommender:
            self.hybrid_recommender = HybridRecommender(
                self.popularity_recommender,
                self.content_recommender,
                self.collaborative_recommender
            )
        
        self.is_initialized = True
        self.is_trained = True
        self.logger.info("Models loaded successfully")
