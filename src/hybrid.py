"""
Hybrid recommendation module for the Book Recommendation System.
Combines multiple recommendation strategies for better results.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from src.logger import get_logger
from src.utils import Utils


class HybridRecommender:
    """
    A class to generate hybrid recommendations by combining multiple strategies.
    """
    
    def __init__(
        self,
        popularity_recommender,
        content_recommender,
        collaborative_recommender
    ):
        """
        Initialize the HybridRecommender.
        
        Args:
            popularity_recommender: PopularityRecommender instance
            content_recommender: ContentBasedRecommender instance
            collaborative_recommender: CollaborativeRecommender instance
        """
        self.popularity_recommender = popularity_recommender
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender
        self.logger = get_logger('hybrid_recommender')
        self.model_name = "Hybrid"
    
    def recommend(
        self,
        isbn: Optional[str] = None,
        user_id: Optional[int] = None,
        n: int = 10,
        weights: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Generate hybrid recommendations combining all strategies.
        
        Args:
            isbn: Optional ISBN for content-based recommendations
            user_id: Optional user ID for collaborative recommendations
            n: Number of recommendations
            weights: Dictionary of weights for each strategy
            
        Returns:
            DataFrame of hybrid recommendations
        """
        self.logger.info(f"Generating {n} hybrid recommendations")
        
        # Default weights
        if weights is None:
            weights = {
                'popularity': 0.3,
                'content': 0.4,
                'collaborative': 0.3
            }
        
        # Normalize weights
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # Get recommendations from each strategy
        recommendations = {}
        
        # Popularity-based
        if self.popularity_recommender:
            pop_recs = self.popularity_recommender.recommend_top_books(n * 2)
            if not pop_recs.empty:
                recommendations['popularity'] = pop_recs
        
        # Content-based
        if self.content_recommender and isbn:
            content_recs = self.content_recommender.recommend_similar_books(isbn, n * 2)
            if not content_recs.empty:
                recommendations['content'] = content_recs
        
        # Collaborative-based
        if self.collaborative_recommender and user_id:
            collab_recs = self.collaborative_recommender.recommend_for_user(user_id, n * 2)
            if not collab_recs.empty:
                recommendations['collaborative'] = collab_recs
        
        # Combine recommendations
        hybrid_recs = self._combine_recommendations(recommendations, weights, n)
        
        self.logger.info(f"Generated {len(hybrid_recs)} hybrid recommendations")
        return hybrid_recs
    
    def _combine_recommendations(
        self,
        recommendations: Dict[str, pd.DataFrame],
        weights: Dict[str, float],
        n: int
    ) -> pd.DataFrame:
        """
        Combine recommendations from multiple strategies.
        
        Args:
            recommendations: Dictionary of strategy name to recommendations DataFrame
            weights: Dictionary of weights for each strategy
            n: Number of final recommendations
            
        Returns:
            Combined recommendations DataFrame
        """
        self.logger.info("Combining recommendations from multiple strategies")
        
        # Score dictionary
        scores = {}
        
        # Process each strategy's recommendations
        for strategy, recs in recommendations.items():
            weight = weights.get(strategy, 0)
            
            for _, book in recs.iterrows():
                isbn = book['ISBN']
                
                if isbn not in scores:
                    scores[isbn] = {
                        'ISBN': isbn,
                        'Book-Title': book.get('Book-Title', ''),
                        'Book-Author': book.get('Book-Author', ''),
                        'Publisher': book.get('Publisher', ''),
                        'Year-Of-Publication': book.get('Year-Of-Publication', 0),
                        'total_score': 0,
                        'strategies': []
                    }
                
                # Calculate score based on rank
                if 'Rank' in book:
                    rank_score = 1.0 / book['Rank']
                elif 'Similarity-Score' in book:
                    rank_score = book['Similarity-Score']
                elif 'Predicted-Rating' in book:
                    rank_score = book['Predicted-Rating'] / 10.0
                elif 'Weighted-Rating' in book:
                    rank_score = book['Weighted-Rating'] / 10.0
                else:
                    rank_score = 0.5
                
                scores[isbn]['total_score'] += rank_score * weight
                scores[isbn]['strategies'].append(strategy)
        
        # Convert to DataFrame
        combined_df = pd.DataFrame(list(scores.values()))
        
        if combined_df.empty:
            self.logger.warning("No recommendations to combine")
            return pd.DataFrame()
        
        # Sort by total score
        combined_df = combined_df.sort_values('total_score', ascending=False)
        
        # Add rank and confidence
        combined_df['Rank'] = range(1, len(combined_df) + 1)
        combined_df['Confidence'] = combined_df['total_score']
        combined_df['Strategies-Used'] = combined_df['strategies'].apply(lambda x: ', '.join(x))
        
        # Get top n
        combined_df = combined_df.head(n)
        
        return combined_df
    
    def recommend_for_new_user(self, n: int = 10) -> pd.DataFrame:
        """
        Generate recommendations for a new user (no history).
        Uses popularity and content-based strategies.
        
        Args:
            n: Number of recommendations
            
        Returns:
            DataFrame of recommendations
        """
        self.logger.info(f"Generating {n} recommendations for new user")
        
        weights = {
            'popularity': 0.7,
            'content': 0.3,
            'collaborative': 0.0
        }
        
        return self.recommend(n=n, weights=weights)
    
    def recommend_for_existing_user(
        self,
        user_id: int,
        isbn: Optional[str] = None,
        n: int = 10
    ) -> pd.DataFrame:
        """
        Generate recommendations for an existing user.
        Uses all three strategies.
        
        Args:
            user_id: User ID
            isbn: Optional ISBN for content-based recommendations
            n: Number of recommendations
            
        Returns:
            DataFrame of recommendations
        """
        self.logger.info(f"Generating {n} recommendations for existing user {user_id}")
        
        weights = {
            'popularity': 0.2,
            'content': 0.4,
            'collaborative': 0.4
        }
        
        return self.recommend(isbn=isbn, user_id=user_id, n=n, weights=weights)
    
    def recommend_cold_start(self, preferences: Dict[str, str], n: int = 10) -> pd.DataFrame:
        """
        Generate recommendations for cold start scenario using user preferences.
        
        Args:
            preferences: Dictionary of user preferences (author, publisher, year)
            n: Number of recommendations
            
        Returns:
            DataFrame of recommendations
        """
        self.logger.info("Generating cold-start recommendations based on preferences")
        
        recommendations = []
        
        # Get popularity-based recommendations filtered by preferences
        if self.popularity_recommender:
            author = preferences.get('author')
            publisher = preferences.get('publisher')
            year = preferences.get('year')
            
            if author:
                author_recs = self.popularity_recommender.recommend_by_author(author, n)
                if not author_recs.empty:
                    recommendations.append(('popularity_author', author_recs))
            
            if publisher:
                pub_recs = self.popularity_recommender.recommend_by_publisher(publisher, n)
                if not pub_recs.empty:
                    recommendations.append(('popularity_publisher', pub_recs))
            
            if year:
                year_recs = self.popularity_recommender.recommend_by_year(year, n)
                if not year_recs.empty:
                    recommendations.append(('popularity_year', year_recs))
        
        # If no specific preferences, get general popular books
        if not recommendations and self.popularity_recommender:
            general_recs = self.popularity_recommender.recommend_top_books(n)
            if not general_recs.empty:
                recommendations.append(('popularity_general', general_recs))
        
        # Combine recommendations
        if recommendations:
            weights = {f'{name}': 1.0 for name, _ in recommendations}
            rec_dict = {name: recs for name, recs in recommendations}
            combined = self._combine_recommendations(rec_dict, weights, n)
            return combined
        
        return pd.DataFrame()
    
    def switch_strategy(
        self,
        strategy: str,
        **kwargs
    ) -> pd.DataFrame:
        """
        Switch to a specific recommendation strategy.
        
        Args:
            strategy: Strategy name ('popularity', 'content', 'collaborative')
            **kwargs: Additional arguments for the strategy
            
        Returns:
            DataFrame of recommendations
        """
        self.logger.info(f"Switching to {strategy} strategy")
        
        if strategy == 'popularity' and self.popularity_recommender:
            return self.popularity_recommender.recommend_top_books(**kwargs)
        elif strategy == 'content' and self.content_recommender:
            return self.content_recommender.recommend_similar_books(**kwargs)
        elif strategy == 'collaborative' and self.collaborative_recommender:
            return self.collaborative_recommender.recommend_for_user(**kwargs)
        else:
            self.logger.warning(f"Strategy {strategy} not available")
            return pd.DataFrame()
    
    def get_strategy_comparison(self, isbn: str, user_id: int, n: int = 5) -> Dict:
        """
        Compare recommendations from different strategies.
        
        Args:
            isbn: ISBN for content-based
            user_id: User ID for collaborative
            n: Number of recommendations per strategy
            
        Returns:
            Dictionary containing recommendations from each strategy
        """
        self.logger.info("Comparing recommendations from different strategies")
        
        comparison = {}
        
        # Popularity
        if self.popularity_recommender:
            pop_recs = self.popularity_recommender.recommend_top_books(n)
            comparison['popularity'] = pop_recs['ISBN'].tolist() if not pop_recs.empty else []
        
        # Content-based
        if self.content_recommender:
            content_recs = self.content_recommender.recommend_similar_books(isbn, n)
            comparison['content'] = content_recs['ISBN'].tolist() if not content_recs.empty else []
        
        # Collaborative
        if self.collaborative_recommender:
            collab_recs = self.collaborative_recommender.recommend_for_user(user_id, n)
            comparison['collaborative'] = collab_recs['ISBN'].tolist() if not collab_recs.empty else []
        
        return comparison
    
    def save_model(self, filepath: str) -> None:
        """
        Save the hybrid recommender configuration.
        
        Args:
            filepath: Path to save the model
        """
        self.logger.info(f"Saving hybrid recommender to {filepath}")
        
        model_data = {
            'popularity_available': self.popularity_recommender is not None,
            'content_available': self.content_recommender is not None,
            'collaborative_available': self.collaborative_recommender is not None
        }
        
        Utils.save_json(model_data, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'HybridRecommender':
        """
        Load hybrid recommender configuration.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            HybridRecommender instance (with None components)
        """
        logger = get_logger('hybrid_recommender')
        logger.info(f"Loading hybrid recommender from {filepath}")
        
        model_data = Utils.load_json(filepath)
        
        # Create instance with None components (they need to be set separately)
        recommender = cls(None, None, None)
        
        return recommender
