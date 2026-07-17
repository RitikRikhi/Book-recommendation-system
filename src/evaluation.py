"""
Model evaluation module for the Book Recommendation System.
Provides metrics and evaluation methods for recommendation models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import precision_score, recall_score, f1_score
from src.logger import get_logger
from src.utils import Utils


class ModelEvaluator:
    """
    A class to evaluate recommendation models.
    """
    
    def __init__(self):
        """Initialize the ModelEvaluator."""
        self.logger = get_logger('model_evaluator')
        self.evaluation_results = {}
    
    def calculate_rmse(self, predictions: List[float], actual: List[float]) -> float:
        """
        Calculate Root Mean Square Error.
        
        Args:
            predictions: List of predicted values
            actual: List of actual values
            
        Returns:
            RMSE value
        """
        if len(predictions) != len(actual):
            self.logger.warning("Prediction and actual lists have different lengths")
            return 0.0
        
        mse = np.mean((np.array(predictions) - np.array(actual)) ** 2)
        rmse = np.sqrt(mse)
        return rmse
    
    def calculate_mae(self, predictions: List[float], actual: List[float]) -> float:
        """
        Calculate Mean Absolute Error.
        
        Args:
            predictions: List of predicted values
            actual: List of actual values
            
        Returns:
            MAE value
        """
        if len(predictions) != len(actual):
            self.logger.warning("Prediction and actual lists have different lengths")
            return 0.0
        
        mae = np.mean(np.abs(np.array(predictions) - np.array(actual)))
        return mae
    
    def calculate_precision_at_k(
        self,
        recommended_items: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """
        Calculate Precision@K.
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: List of relevant item IDs
            k: Number of recommendations to consider
            
        Returns:
            Precision@K value
        """
        if k <= 0:
            return 0.0
        
        recommended_at_k = recommended_items[:k]
        relevant_set = set(relevant_items)
        
        hits = sum(1 for item in recommended_at_k if item in relevant_set)
        precision = hits / k if k > 0 else 0.0
        
        return precision
    
    def calculate_recall_at_k(
        self,
        recommended_items: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """
        Calculate Recall@K.
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: List of relevant item IDs
            k: Number of recommendations to consider
            
        Returns:
            Recall@K value
        """
        if len(relevant_items) == 0:
            return 0.0
        
        recommended_at_k = recommended_items[:k]
        relevant_set = set(relevant_items)
        
        hits = sum(1 for item in recommended_at_k if item in relevant_set)
        recall = hits / len(relevant_items) if len(relevant_items) > 0 else 0.0
        
        return recall
    
    def calculate_f1_at_k(
        self,
        recommended_items: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """
        Calculate F1@K.
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: List of relevant item IDs
            k: Number of recommendations to consider
            
        Returns:
            F1@K value
        """
        precision = self.calculate_precision_at_k(recommended_items, relevant_items, k)
        recall = self.calculate_recall_at_k(recommended_items, relevant_items, k)
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    def calculate_ndcg_at_k(
        self,
        recommended_items: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain@K.
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: List of relevant item IDs
            k: Number of recommendations to consider
            
        Returns:
            NDCG@K value
        """
        if k <= 0:
            return 0.0
        
        recommended_at_k = recommended_items[:k]
        relevant_set = set(relevant_items)
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(recommended_at_k):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
        
        # Calculate ideal DCG
        ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(relevant_items))))
        
        if ideal_dcg == 0:
            return 0.0
        
        ndcg = dcg / ideal_dcg
        return ndcg
    
    def calculate_coverage(
        self,
        all_recommendations: List[List[str]],
        all_items: List[str]
    ) -> float:
        """
        Calculate catalog coverage (percentage of items recommended).
        
        Args:
            all_recommendations: List of recommendation lists
            all_items: List of all items in catalog
            
        Returns:
            Coverage value
        """
        if len(all_items) == 0:
            return 0.0
        
        recommended_items = set()
        for rec_list in all_recommendations:
            recommended_items.update(rec_list)
        
        coverage = len(recommended_items) / len(all_items)
        return coverage
    
    def calculate_diversity(
        self,
        recommendations: List[str],
        item_features: Dict[str, List[str]]
    ) -> float:
        """
        Calculate diversity (average pairwise dissimilarity).
        
        Args:
            recommendations: List of recommended item IDs
            item_features: Dictionary mapping item IDs to feature lists
            
        Returns:
            Diversity value
        """
        if len(recommendations) < 2:
            return 0.0
        
        total_pairs = 0
        dissimilar_pairs = 0
        
        for i in range(len(recommendations)):
            for j in range(i + 1, len(recommendations)):
                total_pairs += 1
                
                item1 = recommendations[i]
                item2 = recommendations[j]
                
                features1 = set(item_features.get(item1, []))
                features2 = set(item_features.get(item2, []))
                
                # Calculate Jaccard dissimilarity
                if len(features1.union(features2)) == 0:
                    dissimilarity = 0.0
                else:
                    dissimilarity = 1.0 - len(features1.intersection(features2)) / len(features1.union(features2))
                
                dissimilar_pairs += dissimilarity
        
        diversity = dissimilar_pairs / total_pairs if total_pairs > 0 else 0.0
        return diversity
    
    def evaluate_collaborative_model(
        self,
        collaborative_recommender,
        test_size: float = 0.2
    ) -> Dict:
        """
        Evaluate collaborative filtering model.
        
        Args:
            collaborative_recommender: CollaborativeRecommender instance
            test_size: Proportion of data to use for testing
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info("Evaluating collaborative filtering model")
        
        try:
            metrics = collaborative_recommender.evaluate_model(cv=5)
            return metrics
        except Exception as e:
            self.logger.error(f"Error evaluating collaborative model: {str(e)}")
            return {'error': str(e)}
    
    def evaluate_popularity_model(
        self,
        popularity_recommender,
        test_ratings: pd.DataFrame,
        k: int = 10
    ) -> Dict:
        """
        Evaluate popularity-based model.
        
        Args:
            popularity_recommender: PopularityRecommender instance
            test_ratings: Test ratings DataFrame
            k: Number of recommendations
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info("Evaluating popularity-based model")
        
        try:
            # Get top recommendations
            top_books = popularity_recommender.recommend_top_books(k)
            
            if top_books.empty:
                return {'error': 'No recommendations generated'}
            
            recommended_isbns = top_books['ISBN'].tolist()
            
            # Calculate metrics based on test ratings
            metrics = {
                'precision_at_k': 0.0,
                'recall_at_k': 0.0,
                'coverage': 0.0
            }
            
            # For popularity, we can't calculate traditional precision/recall without user context
            # Instead, we calculate coverage
            all_isbns = test_ratings['ISBN'].unique().tolist()
            metrics['coverage'] = self.calculate_coverage([recommended_isbns], all_isbns)
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error evaluating popularity model: {str(e)}")
            return {'error': str(e)}
    
    def evaluate_content_model(
        self,
        content_recommender,
        test_books: pd.DataFrame,
        k: int = 10
    ) -> Dict:
        """
        Evaluate content-based model.
        
        Args:
            content_recommender: ContentBasedRecommender instance
            test_books: Test books DataFrame
            k: Number of recommendations
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info("Evaluating content-based model")
        
        try:
            # Sample a few books to test
            sample_books = test_books.sample(min(5, len(test_books)))
            
            precision_scores = []
            recall_scores = []
            ndcg_scores = []
            
            for _, book in sample_books.iterrows():
                isbn = book['ISBN']
                
                # Get similar books
                similar_books = content_recommender.recommend_similar_books(isbn, k)
                
                if similar_books.empty:
                    continue
                
                recommended_isbns = similar_books['ISBN'].tolist()
                
                # For content-based, we consider books by same author as relevant
                author = book['Book-Author']
                relevant_books = test_books[test_books['Book-Author'] == author]['ISBN'].tolist()
                
                # Calculate metrics
                precision = self.calculate_precision_at_k(recommended_isbns, relevant_books, k)
                recall = self.calculate_recall_at_k(recommended_isbns, relevant_books, k)
                ndcg = self.calculate_ndcg_at_k(recommended_isbns, relevant_books, k)
                
                precision_scores.append(precision)
                recall_scores.append(recall)
                ndcg_scores.append(ndcg)
            
            metrics = {
                'precision_at_k': np.mean(precision_scores) if precision_scores else 0.0,
                'recall_at_k': np.mean(recall_scores) if recall_scores else 0.0,
                'ndcg_at_k': np.mean(ndcg_scores) if ndcg_scores else 0.0
            }
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error evaluating content model: {str(e)}")
            return {'error': str(e)}
    
    def compare_algorithms(
        self,
        evaluation_results: Dict[str, Dict]
    ) -> pd.DataFrame:
        """
        Compare multiple algorithms based on evaluation results.
        
        Args:
            evaluation_results: Dictionary of algorithm names to their evaluation metrics
            
        Returns:
            DataFrame comparing algorithms
        """
        self.logger.info("Comparing algorithms")
        
        comparison_data = []
        
        for algorithm_name, metrics in evaluation_results.items():
            if 'error' in metrics:
                continue
            
            row = {'Algorithm': algorithm_name}
            
            # Extract common metrics
            if 'RMSE' in metrics:
                row['RMSE'] = metrics['RMSE']['mean']
            if 'MAE' in metrics:
                row['MAE'] = metrics['MAE']['mean']
            if 'precision_at_k' in metrics:
                row['Precision@K'] = metrics['precision_at_k']
            if 'recall_at_k' in metrics:
                row['Recall@K'] = metrics['recall_at_k']
            if 'ndcg_at_k' in metrics:
                row['NDCG@K'] = metrics['ndcg_at_k']
            if 'coverage' in metrics:
                row['Coverage'] = metrics['coverage']
            if 'fit_time' in metrics:
                row['Training Time (s)'] = metrics['fit_time']
            if 'test_time' in metrics:
                row['Prediction Time (s)'] = metrics['test_time']
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        if not comparison_df.empty:
            # Highlight best model for each metric
            for col in comparison_df.columns:
                if col != 'Algorithm' and comparison_df[col].dtype in [np.float64, np.int64]:
                    best_value = comparison_df[col].min() if 'Error' in col or 'Time' in col else comparison_df[col].max()
        
        self.logger.info(f"Compared {len(comparison_df)} algorithms")
        return comparison_df
    
    def generate_evaluation_report(
        self,
        evaluation_results: Dict[str, Dict],
        output_path: str = 'outputs/reports/evaluation_report.txt'
    ) -> None:
        """
        Generate a detailed evaluation report.
        
        Args:
            evaluation_results: Dictionary of evaluation results
            output_path: Path to save the report
        """
        self.logger.info(f"Generating evaluation report at {output_path}")
        
        Utils.create_directory(output_path.rsplit('/', 1)[0])
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("BOOK RECOMMENDATION SYSTEM - MODEL EVALUATION REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            for algorithm_name, metrics in evaluation_results.items():
                f.write(f"\n{algorithm_name.upper()}\n")
                f.write("-" * 80 + "\n")
                
                if 'error' in metrics:
                    f.write(f"Error: {metrics['error']}\n")
                    continue
                
                for metric_name, metric_value in metrics.items():
                    if isinstance(metric_value, dict):
                        f.write(f"{metric_name}:\n")
                        for sub_metric, sub_value in metric_value.items():
                            f.write(f"  {sub_metric}: {sub_value:.4f}\n")
                    else:
                        f.write(f"{metric_name}: {metric_value:.4f}\n")
                
                f.write("\n")
            
            # Comparison summary
            f.write("\n" + "=" * 80 + "\n")
            f.write("COMPARISON SUMMARY\n")
            f.write("=" * 80 + "\n")
            
            comparison_df = self.compare_algorithms(evaluation_results)
            if not comparison_df.empty:
                f.write(comparison_df.to_string(index=False))
            
            # Best model recommendation
            f.write("\n\n" + "=" * 80 + "\n")
            f.write("RECOMMENDATION\n")
            f.write("=" * 80 + "\n")
            
            if not comparison_df.empty and 'RMSE' in comparison_df.columns:
                best_model = comparison_df.loc[comparison_df['RMSE'].idxmin(), 'Algorithm']
                f.write(f"Best model based on RMSE: {best_model}\n")
        
        self.logger.info("Evaluation report generated successfully")
    
    def save_evaluation_results(
        self,
        evaluation_results: Dict,
        filepath: str = 'outputs/reports/evaluation_results.json'
    ) -> None:
        """
        Save evaluation results to JSON.
        
        Args:
            evaluation_results: Dictionary of evaluation results
            filepath: Path to save the results
        """
        self.logger.info(f"Saving evaluation results to {filepath}")
        
        Utils.save_json(evaluation_results, filepath)
    
    def load_evaluation_results(
        self,
        filepath: str = 'outputs/reports/evaluation_results.json'
    ) -> Dict:
        """
        Load evaluation results from JSON.
        
        Args:
            filepath: Path to load the results from
            
        Returns:
            Dictionary of evaluation results
        """
        self.logger.info(f"Loading evaluation results from {filepath}")
        
        return Utils.load_json(filepath)
