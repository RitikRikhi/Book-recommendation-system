"""
Collaborative filtering recommendation module for the Book Recommendation System.
Implements user-based and item-based collaborative filtering using Surprise library.
"""

import pandas as pd
import numpy as np
try:
    from surprise import Dataset, Reader, SVD, KNNBasic, KNNWithMeans, NMF
    from surprise.model_selection import train_test_split, cross_validate
except ImportError:
    from scikit_surprise import Dataset, Reader, SVD, KNNBasic, KNNWithMeans, NMF
    from scikit_surprise.model_selection import train_test_split, cross_validate
from typing import List, Dict, Optional, Tuple
from src.logger import get_logger
from src.utils import Utils


class CollaborativeRecommender:
    """
    A class to generate collaborative filtering recommendations.
    """
    
    def __init__(self, ratings_df: pd.DataFrame, books_df: Optional[pd.DataFrame] = None):
        """
        Initialize the CollaborativeRecommender.
        
        Args:
            ratings_df: DataFrame containing ratings data
            books_df: Optional DataFrame containing books data
        """
        self.ratings_df = ratings_df
        self.books_df = books_df
        self.logger = get_logger('collaborative_recommender')
        self.model_name = "Collaborative Filtering"
        self.model = None
        self.algorithm_name = None
        self.trainset = None
        self.testset = None
        self.predictions = None
        self.reader = Reader(rating_scale=(1, 10))
    
    def prepare_data(self, min_user_ratings: int = 50, min_book_ratings: int = 100) -> pd.DataFrame:
        """
        Prepare data for collaborative filtering by filtering active users and popular books.
        
        Args:
            min_user_ratings: Minimum number of ratings per user
            min_book_ratings: Minimum number of ratings per book
            
        Returns:
            Filtered ratings DataFrame
        """
        self.logger.info("Preparing data for collaborative filtering")
        
        if self.ratings_df is None or self.ratings_df.empty:
            self.logger.warning("Ratings data is empty")
            return pd.DataFrame()
        
        # Filter users with minimum ratings
        user_counts = self.ratings_df['User-ID'].value_counts()
        active_users = user_counts[user_counts >= min_user_ratings].index
        filtered_ratings = self.ratings_df[self.ratings_df['User-ID'].isin(active_users)]
        
        # Filter books with minimum ratings
        book_counts = filtered_ratings['ISBN'].value_counts()
        popular_books = book_counts[book_counts >= min_book_ratings].index
        filtered_ratings = filtered_ratings[filtered_ratings['ISBN'].isin(popular_books)]
        
        self.logger.info(f"Data prepared: {len(filtered_ratings)} ratings from {len(active_users)} users on {len(popular_books)} books")
        return filtered_ratings
    
    def create_surprise_dataset(self, ratings_df: Optional[pd.DataFrame] = None) -> Dataset:
        """
        Create a Surprise dataset from ratings DataFrame.
        
        Args:
            ratings_df: Ratings DataFrame (uses self.ratings_df if not provided)
            
        Returns:
            Surprise Dataset object
        """
        self.logger.info("Creating Surprise dataset")
        
        if ratings_df is None:
            ratings_df = self.ratings_df
        
        if ratings_df is None or ratings_df.empty:
            self.logger.warning("Ratings data is empty")
            return None
        
        # Create Surprise dataset
        data = Dataset.load_from_df(
            ratings_df[['User-ID', 'ISBN', 'Book-Rating']],
            self.reader
        )
        
        return data
    
    def train_svd(
        self, 
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02
    ) -> Dict:
        """
        Train SVD (Singular Value Decomposition) model.
        
        Args:
            n_factors: Number of latent factors
            n_epochs: Number of epochs
            lr_all: Learning rate
            reg_all: Regularization
            
        Returns:
            Dictionary containing training metrics
        """
        self.logger.info("Training SVD model")
        
        # Prepare data
        filtered_ratings = self.prepare_data()
        if filtered_ratings.empty:
            return {'error': 'No data available after filtering'}
        
        # Create dataset
        data = self.create_surprise_dataset(filtered_ratings)
        
        # Build full trainset
        trainset = data.build_full_trainset()
        
        # Initialize SVD algorithm
        self.model = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all
        )
        self.algorithm_name = 'SVD'
        
        # Train model
        self.model.fit(trainset)
        self.trainset = trainset
        
        self.logger.info("SVD model trained successfully")
        return {
            'algorithm': 'SVD',
            'n_factors': n_factors,
            'n_epochs': n_epochs,
            'train_size': len(trainset.all_ratings())
        }
    
    def train_knn(
        self, 
        k: int = 40,
        sim_options: Optional[Dict] = None,
        user_based: bool = True
    ) -> Dict:
        """
        Train KNN (K-Nearest Neighbors) model.
        
        Args:
            k: Number of neighbors
            sim_options: Similarity options
            user_based: True for user-based, False for item-based
            
        Returns:
            Dictionary containing training metrics
        """
        self.logger.info(f"Training KNN model (user_based={user_based})")
        
        # Prepare data
        filtered_ratings = self.prepare_data()
        if filtered_ratings.empty:
            return {'error': 'No data available after filtering'}
        
        # Create dataset
        data = self.create_surprise_dataset(filtered_ratings)
        
        # Build full trainset
        trainset = data.build_full_trainset()
        
        # Default similarity options
        if sim_options is None:
            sim_options = {
                'name': 'cosine',
                'user_based': user_based
            }
        
        # Initialize KNN algorithm
        self.model = KNNBasic(k=k, sim_options=sim_options)
        self.algorithm_name = 'KNN'
        
        # Train model
        self.model.fit(trainset)
        self.trainset = trainset
        
        self.logger.info("KNN model trained successfully")
        return {
            'algorithm': 'KNN',
            'k': k,
            'user_based': user_based,
            'train_size': len(trainset.all_ratings())
        }
    
    def train_knn_with_means(
        self, 
        k: int = 40,
        sim_options: Optional[Dict] = None,
        user_based: bool = True
    ) -> Dict:
        """
        Train KNN with means model.
        
        Args:
            k: Number of neighbors
            sim_options: Similarity options
            user_based: True for user-based, False for item-based
            
        Returns:
            Dictionary containing training metrics
        """
        self.logger.info(f"Training KNNWithMeans model (user_based={user_based})")
        
        # Prepare data
        filtered_ratings = self.prepare_data()
        if filtered_ratings.empty:
            return {'error': 'No data available after filtering'}
        
        # Create dataset
        data = self.create_surprise_dataset(filtered_ratings)
        
        # Build full trainset
        trainset = data.build_full_trainset()
        
        # Default similarity options
        if sim_options is None:
            sim_options = {
                'name': 'cosine',
                'user_based': user_based
            }
        
        # Initialize KNNWithMeans algorithm
        self.model = KNNWithMeans(k=k, sim_options=sim_options)
        self.algorithm_name = 'KNNWithMeans'
        
        # Train model
        self.model.fit(trainset)
        self.trainset = trainset
        
        self.logger.info("KNNWithMeans model trained successfully")
        return {
            'algorithm': 'KNNWithMeans',
            'k': k,
            'user_based': user_based,
            'train_size': len(trainset.all_ratings())
        }
    
    def train_nmf(
        self, 
        n_factors: int = 15,
        n_epochs: int = 50
    ) -> Dict:
        """
        Train NMF (Non-negative Matrix Factorization) model.
        
        Args:
            n_factors: Number of factors
            n_epochs: Number of epochs
            
        Returns:
            Dictionary containing training metrics
        """
        self.logger.info("Training NMF model")
        
        # Prepare data
        filtered_ratings = self.prepare_data()
        if filtered_ratings.empty:
            return {'error': 'No data available after filtering'}
        
        # Create dataset
        data = self.create_surprise_dataset(filtered_ratings)
        
        # Build full trainset
        trainset = data.build_full_trainset()
        
        # Initialize NMF algorithm
        self.model = NMF(n_factors=n_factors, n_epochs=n_epochs)
        self.algorithm_name = 'NMF'
        
        # Train model
        self.model.fit(trainset)
        self.trainset = trainset
        
        self.logger.info("NMF model trained successfully")
        return {
            'algorithm': 'NMF',
            'n_factors': n_factors,
            'n_epochs': n_epochs,
            'train_size': len(trainset.all_ratings())
        }
    
    def predict_rating(self, user_id: int, isbn: str) -> float:
        """
        Predict rating for a user-book pair.
        
        Args:
            user_id: User ID
            isbn: Book ISBN
            
        Returns:
            Predicted rating
        """
        if self.model is None:
            self.logger.warning("Model not trained")
            return 0.0
        
        try:
            prediction = self.model.predict(user_id, isbn)
            return prediction.est
        except Exception as e:
            self.logger.error(f"Error predicting rating: {str(e)}")
            return 0.0
    
    def recommend_for_user(
        self, 
        user_id: int, 
        n: int = 10,
        exclude_rated: bool = True
    ) -> pd.DataFrame:
        """
        Recommend books for a specific user.
        
        Args:
            user_id: User ID
            n: Number of recommendations
            exclude_rated: Whether to exclude already rated books
            
        Returns:
            DataFrame of recommended books with predicted ratings
        """
        self.logger.info(f"Generating {n} recommendations for user {user_id}")
        
        if self.model is None:
            self.logger.warning("Model not trained")
            return pd.DataFrame()
        
        if self.books_df is None or self.books_df.empty:
            self.logger.warning("Books data not available")
            return pd.DataFrame()
        
        # Get books already rated by user
        if exclude_rated:
            user_rated = self.ratings_df[self.ratings_df['User-ID'] == user_id]['ISBN'].tolist()
            candidate_books = self.books_df[~self.books_df['ISBN'].isin(user_rated)]
        else:
            candidate_books = self.books_df
        
        if candidate_books.empty:
            self.logger.warning("No candidate books available")
            return pd.DataFrame()
        
        # Predict ratings for candidate books
        predictions = []
        for _, book in candidate_books.head(1000).iterrows():  # Limit to 1000 for性能
            predicted_rating = self.predict_rating(user_id, book['ISBN'])
            predictions.append({
                'ISBN': book['ISBN'],
                'Book-Title': book['Book-Title'],
                'Book-Author': book['Book-Author'],
                'Publisher': book['Publisher'],
                'Year-Of-Publication': book['Year-Of-Publication'],
                'Predicted-Rating': predicted_rating
            })
        
        # Convert to DataFrame
        predictions_df = pd.DataFrame(predictions)
        
        # Sort by predicted rating
        recommendations = predictions_df.sort_values('Predicted-Rating', ascending=False).head(n)
        
        # Add rank
        recommendations['Rank'] = range(1, len(recommendations) + 1)
        
        self.logger.info(f"Generated {len(recommendations)} recommendations for user {user_id}")
        return recommendations
    
    def recommend_similar_users(
        self, 
        user_id: int, 
        n: int = 10
    ) -> List[int]:
        """
        Find users similar to a given user.
        
        Args:
            user_id: User ID
            n: Number of similar users
            
        Returns:
            List of similar user IDs
        """
        self.logger.info(f"Finding {n} users similar to user {user_id}")
        
        if self.model is None or not hasattr(self.model, 'get_neighbors'):
            self.logger.warning("Model does not support user similarity")
            return []
        
        try:
            # Get user inner ID
            user_inner_id = self.trainset.to_inner_uid(user_id)
            
            # Get similar users
            similar_users = self.model.get_neighbors(user_inner_id, n)
            
            # Convert back to raw IDs
            similar_user_ids = [self.trainset.to_raw_uid(inner_id) for inner_id in similar_users]
            
            self.logger.info(f"Found {len(similar_user_ids)} similar users")
            return similar_user_ids
        except Exception as e:
            self.logger.error(f"Error finding similar users: {str(e)}")
            return []
    
    def get_top_rated_books(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Get top-rated books for a user.
        
        Args:
            user_id: User ID
            n: Number of books
            
        Returns:
            DataFrame of top-rated books
        """
        self.logger.info(f"Getting top {n} rated books for user {user_id}")
        
        user_ratings = self.ratings_df[self.ratings_df['User-ID'] == user_id]
        
        if user_ratings.empty:
            self.logger.warning(f"No ratings found for user {user_id}")
            return pd.DataFrame()
        
        # Merge with books data
        if self.books_df is not None and not self.books_df.empty:
            user_ratings = user_ratings.merge(
                self.books_df[['ISBN', 'Book-Title', 'Book-Author', 'Publisher', 'Year-Of-Publication']],
                on='ISBN',
                how='left'
            )
        
        # Sort by rating
        top_rated = user_ratings.sort_values('Book-Rating', ascending=False).head(n)
        
        self.logger.info(f"Retrieved {len(top_rated)} top-rated books")
        return top_rated
    
    def evaluate_model(self, cv: int = 5) -> Dict:
        """
        Evaluate the model using cross-validation.
        
        Args:
            cv: Number of cross-validation folds
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info(f"Evaluating model with {cv}-fold cross-validation")
        
        # Prepare data
        filtered_ratings = self.prepare_data()
        if filtered_ratings.empty:
            return {'error': 'No data available after filtering'}
        
        # Create dataset
        data = self.create_surprise_dataset(filtered_ratings)
        
        # Perform cross-validation
        results = cross_validate(self.model, data, measures=['RMSE', 'MAE'], cv=cv, verbose=False)
        
        metrics = {
            'RMSE': {
                'mean': results['test_rmse'].mean(),
                'std': results['test_rmse'].std()
            },
            'MAE': {
                'mean': results['test_mae'].mean(),
                'std': results['test_mae'].std()
            },
            'fit_time': results['fit_time'].mean(),
            'test_time': results['test_time'].mean()
        }
        
        self.logger.info(f"Model evaluation completed: RMSE={metrics['RMSE']['mean']:.4f}, MAE={metrics['MAE']['mean']:.4f}")
        return metrics
    
    def save_model(self, filepath: str) -> None:
        """
        Save the collaborative filtering model.
        
        Args:
            filepath: Path to save the model
        """
        self.logger.info(f"Saving collaborative model to {filepath}")
        
        model_data = {
            'model': self.model,
            'algorithm_name': self.algorithm_name,
            'trainset': self.trainset,
            'ratings_df': self.ratings_df,
            'books_df': self.books_df
        }
        
        Utils.save_model(model_data, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'CollaborativeRecommender':
        """
        Load a collaborative filtering model.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            CollaborativeRecommender instance
        """
        logger = get_logger('collaborative_recommender')
        logger.info(f"Loading collaborative model from {filepath}")
        
        model_data = Utils.load_model(filepath)
        
        if model_data is None:
            logger.warning("Failed to load model data")
            return None
        
        # Create instance
        recommender = cls(model_data['ratings_df'], model_data['books_df'])
        
        # Restore model components
        recommender.model = model_data['model']
        recommender.algorithm_name = model_data['algorithm_name']
        recommender.trainset = model_data['trainset']
        
        return recommender
