"""
QGAN Evaluation Module for Financial Data

This module implements comprehensive evaluation metrics for quantum GAN generated financial data
according to FR-2.4 requirements in project.txt.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from scipy import stats
from scipy.stats import wasserstein_distance, entropy
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import seaborn as sns
from arch import arch_model
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class QGANEvaluator:
    """
    Comprehensive evaluation of QGAN-generated financial data.
    
    Implements FR-2.4 requirements:
    - Statistical similarity verification (KL divergence ≤0.05, Wasserstein distance ≤0.1)
    - Financial-specific characteristics verification
    - Visual verification tools
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize QGAN evaluator.
        
        Args:
            significance_level: Significance level for statistical tests
        """
        self.significance_level = significance_level
        self.evaluation_results = {}
        logger.info(f"Initialized QGANEvaluator with significance level {significance_level}")
    
    def evaluate_statistical_similarity(self,
                                      real_data: np.ndarray,
                                      generated_data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate statistical similarity between real and generated data.
        
        Args:
            real_data: Real financial time series data
            generated_data: QGAN-generated time series data
            
        Returns:
            Dictionary containing similarity metrics
        """
        # Ensure data is properly shaped
        real_data = np.asarray(real_data).flatten()
        generated_data = np.asarray(generated_data).flatten()
        
        # Calculate KL divergence
        kl_div = self._calculate_kl_divergence(real_data, generated_data)
        
        # Calculate Wasserstein distance
        w_distance = wasserstein_distance(real_data, generated_data)
        
        # Calculate Jensen-Shannon divergence
        js_div = self._calculate_js_divergence(real_data, generated_data)
        
        # Calculate correlation of distributions
        correlation = np.corrcoef(real_data, generated_data)[0, 1]
        
        # Autocorrelation structure comparison (Ljung-Box test)
        lb_pvalue = self._compare_autocorrelation(real_data, generated_data)
        
        results = {
            'kl_divergence': kl_div,
            'kl_target_met': kl_div <= 0.05,
            'wasserstein_distance': w_distance,
            'wasserstein_target_met': w_distance <= 0.1,
            'js_divergence': js_div,
            'correlation': correlation,
            'ljungbox_pvalue': lb_pvalue,
            'autocorrelation_similar': lb_pvalue > self.significance_level
        }
        
        logger.info(f"Statistical similarity - KL: {kl_div:.4f}, Wasserstein: {w_distance:.4f}")
        
        return results
    
    def evaluate_financial_characteristics(self,
                                         real_data: np.ndarray,
                                         generated_data: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate financial-specific characteristics.
        
        Args:
            real_data: Real financial returns data
            generated_data: Generated financial returns data
            
        Returns:
            Dictionary containing financial characteristics evaluation
        """
        real_data = np.asarray(real_data).flatten()
        generated_data = np.asarray(generated_data).flatten()
        
        # Volatility clustering (GARCH parameters)
        vol_clustering = self._evaluate_volatility_clustering(real_data, generated_data)
        
        # Tail risk (Extreme Value Theory)
        tail_risk = self._evaluate_tail_risk(real_data, generated_data)
        
        # Leverage effect
        leverage_effect = self._evaluate_leverage_effect(real_data, generated_data)
        
        # Higher moments comparison
        moments = self._compare_moments(real_data, generated_data)
        
        results = {
            'volatility_clustering': vol_clustering,
            'tail_risk': tail_risk,
            'leverage_effect': leverage_effect,
            'moments': moments
        }
        
        return results
    
    def _calculate_kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Calculate KL divergence between two distributions."""
        # Create histograms
        bins = np.histogram_bin_edges(np.concatenate([p, q]), bins=50)
        p_hist, _ = np.histogram(p, bins=bins, density=True)
        q_hist, _ = np.histogram(q, bins=bins, density=True)
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        p_hist = p_hist + epsilon
        q_hist = q_hist + epsilon
        
        # Normalize
        p_hist = p_hist / p_hist.sum()
        q_hist = q_hist / q_hist.sum()
        
        # Calculate KL divergence
        kl_div = entropy(p_hist, q_hist)
        
        return kl_div
    
    def _calculate_js_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Calculate Jensen-Shannon divergence."""
        bins = np.histogram_bin_edges(np.concatenate([p, q]), bins=50)
        p_hist, _ = np.histogram(p, bins=bins, density=True)
        q_hist, _ = np.histogram(q, bins=bins, density=True)
        
        # Normalize
        p_hist = p_hist / p_hist.sum()
        q_hist = q_hist / q_hist.sum()
        
        # Calculate JS divergence
        js_div = jensenshannon(p_hist, q_hist) ** 2
        
        return js_div
    
    def _compare_autocorrelation(self, real_data: np.ndarray, generated_data: np.ndarray) -> float:
        """Compare autocorrelation structures using Ljung-Box test."""
        # Calculate autocorrelations
        real_acf = acf(real_data, nlags=20, fft=True)
        gen_acf = acf(generated_data, nlags=20, fft=True)
        
        # Compare ACF structures
        acf_diff = np.abs(real_acf - gen_acf).mean()
        
        # Ljung-Box test on generated data
        lb_result = acorr_ljungbox(generated_data, lags=20, return_df=True)
        
        # Return average p-value
        return lb_result['lb_pvalue'].mean()
    
    def _evaluate_volatility_clustering(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, Any]:
        """Evaluate volatility clustering using GARCH models."""
        try:
            # Fit GARCH(1,1) to real data
            real_model = arch_model(real_data, vol='Garch', p=1, q=1, rescale=False)
            real_fit = real_model.fit(disp='off')
            
            # Fit GARCH(1,1) to generated data
            gen_model = arch_model(generated_data, vol='Garch', p=1, q=1, rescale=False)
            gen_fit = gen_model.fit(disp='off')
            
            # Compare parameters
            alpha_diff = abs(real_fit.params['alpha[1]'] - gen_fit.params['alpha[1]'])
            beta_diff = abs(real_fit.params['beta[1]'] - gen_fit.params['beta[1]'])
            
            # Calculate persistence
            real_persistence = real_fit.params['alpha[1]'] + real_fit.params['beta[1]']
            gen_persistence = gen_fit.params['alpha[1]'] + gen_fit.params['beta[1]']
            
            results = {
                'real_garch_params': {
                    'omega': float(real_fit.params['omega']),
                    'alpha': float(real_fit.params['alpha[1]']),
                    'beta': float(real_fit.params['beta[1]']),
                    'persistence': float(real_persistence)
                },
                'generated_garch_params': {
                    'omega': float(gen_fit.params['omega']),
                    'alpha': float(gen_fit.params['alpha[1]']),
                    'beta': float(gen_fit.params['beta[1]']),
                    'persistence': float(gen_persistence)
                },
                'parameter_similarity': {
                    'alpha_diff': float(alpha_diff),
                    'beta_diff': float(beta_diff),
                    'persistence_diff': float(abs(real_persistence - gen_persistence))
                },
                'volatility_clustering_captured': alpha_diff < 0.1 and beta_diff < 0.1
            }
            
            return results
            
        except Exception as e:
            logger.warning(f"GARCH fitting failed: {e}")
            return {
                'error': str(e),
                'volatility_clustering_captured': False
            }
    
    def _evaluate_tail_risk(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, Any]:
        """Evaluate tail risk using Extreme Value Theory metrics."""
        # Calculate VaR and CVaR at different confidence levels
        confidence_levels = [0.95, 0.99]
        results = {}
        
        for cl in confidence_levels:
            real_var = np.percentile(real_data, (1 - cl) * 100)
            gen_var = np.percentile(generated_data, (1 - cl) * 100)
            
            real_cvar = real_data[real_data <= real_var].mean()
            gen_cvar = generated_data[generated_data <= gen_var].mean()
            
            results[f'var_{int(cl*100)}'] = {
                'real': float(real_var),
                'generated': float(gen_var),
                'relative_error': float(abs(real_var - gen_var) / abs(real_var))
            }
            
            results[f'cvar_{int(cl*100)}'] = {
                'real': float(real_cvar),
                'generated': float(gen_cvar),
                'relative_error': float(abs(real_cvar - gen_cvar) / abs(real_cvar))
            }
        
        # Tail index estimation (Hill estimator)
        k = int(0.1 * len(real_data))  # Use top 10% for tail estimation
        
        real_sorted = np.sort(np.abs(real_data))[::-1]
        gen_sorted = np.sort(np.abs(generated_data))[::-1]
        
        real_tail_index = np.mean(np.log(real_sorted[:k] / real_sorted[k]))
        gen_tail_index = np.mean(np.log(gen_sorted[:k] / gen_sorted[k]))
        
        results['tail_index'] = {
            'real': float(real_tail_index),
            'generated': float(gen_tail_index),
            'relative_error': float(abs(real_tail_index - gen_tail_index) / abs(real_tail_index))
        }
        
        # Check if tail risk is adequately captured
        tail_risk_captured = all([
            results['var_95']['relative_error'] < 0.15,
            results['var_99']['relative_error'] < 0.15,
            results['tail_index']['relative_error'] < 0.20
        ])
        
        results['tail_risk_captured'] = tail_risk_captured
        
        return results
    
    def _evaluate_leverage_effect(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, Any]:
        """Evaluate leverage effect (asymmetric volatility response)."""
        # Calculate returns and squared returns
        real_squared = real_data ** 2
        gen_squared = generated_data ** 2
        
        # Split into positive and negative returns
        real_neg = real_data[real_data < 0]
        real_pos = real_data[real_data > 0]
        gen_neg = generated_data[generated_data < 0]
        gen_pos = generated_data[generated_data > 0]
        
        # Calculate volatilities for positive and negative returns
        real_vol_neg = np.std(real_neg) if len(real_neg) > 0 else 0
        real_vol_pos = np.std(real_pos) if len(real_pos) > 0 else 0
        gen_vol_neg = np.std(gen_neg) if len(gen_neg) > 0 else 0
        gen_vol_pos = np.std(gen_pos) if len(gen_pos) > 0 else 0
        
        # Calculate leverage ratio
        real_leverage_ratio = real_vol_neg / real_vol_pos if real_vol_pos > 0 else np.inf
        gen_leverage_ratio = gen_vol_neg / gen_vol_pos if gen_vol_pos > 0 else np.inf
        
        # Fit asymmetric GARCH (GJR-GARCH)
        try:
            real_gjr = arch_model(real_data, vol='Garch', p=1, o=1, q=1, rescale=False)
            real_gjr_fit = real_gjr.fit(disp='off')
            
            gen_gjr = arch_model(generated_data, vol='Garch', p=1, o=1, q=1, rescale=False)
            gen_gjr_fit = gen_gjr.fit(disp='off')
            
            leverage_param_real = float(real_gjr_fit.params.get('gamma[1]', 0))
            leverage_param_gen = float(gen_gjr_fit.params.get('gamma[1]', 0))
            
            gjr_results = {
                'real_leverage_param': leverage_param_real,
                'generated_leverage_param': leverage_param_gen,
                'leverage_param_diff': abs(leverage_param_real - leverage_param_gen)
            }
        except:
            gjr_results = {
                'real_leverage_param': None,
                'generated_leverage_param': None,
                'leverage_param_diff': None
            }
        
        results = {
            'volatility_asymmetry': {
                'real_ratio': float(real_leverage_ratio),
                'generated_ratio': float(gen_leverage_ratio),
                'ratio_diff': float(abs(real_leverage_ratio - gen_leverage_ratio))
            },
            'gjr_garch': gjr_results,
            'leverage_effect_captured': abs(real_leverage_ratio - gen_leverage_ratio) < 0.2
        }
        
        return results
    
    def _compare_moments(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, Any]:
        """Compare statistical moments."""
        moments = ['mean', 'std', 'skew', 'kurtosis']
        results = {}
        
        for moment in moments:
            if moment == 'mean':
                real_val = np.mean(real_data)
                gen_val = np.mean(generated_data)
            elif moment == 'std':
                real_val = np.std(real_data)
                gen_val = np.std(generated_data)
            elif moment == 'skew':
                real_val = stats.skew(real_data)
                gen_val = stats.skew(generated_data)
            elif moment == 'kurtosis':
                real_val = stats.kurtosis(real_data)
                gen_val = stats.kurtosis(generated_data)
            
            results[moment] = {
                'real': float(real_val),
                'generated': float(gen_val),
                'relative_error': float(abs(real_val - gen_val) / (abs(real_val) + 1e-10))
            }
        
        return results
    
    def create_visual_comparison(self,
                               real_data: np.ndarray,
                               generated_data: np.ndarray,
                               save_path: Optional[str] = None) -> None:
        """
        Create comprehensive visual comparison.
        
        Args:
            real_data: Real financial data
            generated_data: Generated financial data
            save_path: Path to save the figure
        """
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        
        # 1. Q-Q Plot
        ax = axes[0, 0]
        stats.probplot(generated_data, dist=stats.norm, sparams=(np.mean(real_data), np.std(real_data)), plot=ax)
        ax.set_title('Q-Q Plot: Generated vs Normal')
        
        # 2. Histogram comparison
        ax = axes[0, 1]
        ax.hist(real_data, bins=50, alpha=0.5, label='Real', density=True)
        ax.hist(generated_data, bins=50, alpha=0.5, label='Generated', density=True)
        ax.set_title('Distribution Comparison')
        ax.legend()
        
        # 3. ACF comparison
        ax = axes[0, 2]
        real_acf = acf(real_data, nlags=40, fft=True)
        gen_acf = acf(generated_data, nlags=40, fft=True)
        ax.plot(real_acf, label='Real', marker='o')
        ax.plot(gen_acf, label='Generated', marker='s')
        ax.set_title('Autocorrelation Function')
        ax.legend()
        
        # 4. Returns time series
        ax = axes[1, 0]
        ax.plot(real_data[:500], label='Real', alpha=0.7)
        ax.plot(generated_data[:500], label='Generated', alpha=0.7)
        ax.set_title('Time Series (First 500 points)')
        ax.legend()
        
        # 5. Squared returns (volatility clustering)
        ax = axes[1, 1]
        ax.plot(real_data[:500]**2, label='Real', alpha=0.7)
        ax.plot(generated_data[:500]**2, label='Generated', alpha=0.7)
        ax.set_title('Squared Returns (Volatility Clustering)')
        ax.legend()
        
        # 6. Rolling volatility
        ax = axes[1, 2]
        window = 20
        real_vol = pd.Series(real_data).rolling(window).std()
        gen_vol = pd.Series(generated_data).rolling(window).std()
        ax.plot(real_vol[:500], label='Real', alpha=0.7)
        ax.plot(gen_vol[:500], label='Generated', alpha=0.7)
        ax.set_title(f'Rolling Volatility (window={window})')
        ax.legend()
        
        # 7. Tail comparison (left tail)
        ax = axes[2, 0]
        threshold = np.percentile(real_data, 5)
        real_tail = real_data[real_data < threshold]
        gen_tail = generated_data[generated_data < np.percentile(generated_data, 5)]
        ax.hist(real_tail, bins=30, alpha=0.5, label='Real', density=True)
        ax.hist(gen_tail, bins=30, alpha=0.5, label='Generated', density=True)
        ax.set_title('Left Tail Distribution (5th percentile)')
        ax.legend()
        
        # 8. PACF comparison
        ax = axes[2, 1]
        real_pacf = pacf(real_data, nlags=40)
        gen_pacf = pacf(generated_data, nlags=40)
        ax.plot(real_pacf, label='Real', marker='o')
        ax.plot(gen_pacf, label='Generated', marker='s')
        ax.set_title('Partial Autocorrelation Function')
        ax.legend()
        
        # 9. Cumulative returns
        ax = axes[2, 2]
        real_cumret = np.cumprod(1 + real_data)
        gen_cumret = np.cumprod(1 + generated_data)
        ax.plot(real_cumret, label='Real', alpha=0.7)
        ax.plot(gen_cumret, label='Generated', alpha=0.7)
        ax.set_title('Cumulative Returns')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visual comparison saved to {save_path}")
        
        plt.show()
    
    def generate_evaluation_report(self,
                                 real_data: np.ndarray,
                                 generated_data: np.ndarray) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            real_data: Real financial data
            generated_data: Generated financial data
            
        Returns:
            Complete evaluation report
        """
        logger.info("Generating comprehensive QGAN evaluation report...")
        
        # Statistical similarity
        stat_similarity = self.evaluate_statistical_similarity(real_data, generated_data)
        
        # Financial characteristics
        fin_characteristics = self.evaluate_financial_characteristics(real_data, generated_data)
        
        # Calculate overall score
        score_components = {
            'kl_divergence': 100 * (1 - min(stat_similarity['kl_divergence'] / 0.05, 1)),
            'wasserstein': 100 * (1 - min(stat_similarity['wasserstein_distance'] / 0.1, 1)),
            'volatility_clustering': 100 if fin_characteristics['volatility_clustering'].get('volatility_clustering_captured', False) else 0,
            'tail_risk': 100 if fin_characteristics['tail_risk']['tail_risk_captured'] else 0,
            'leverage_effect': 100 if fin_characteristics['leverage_effect']['leverage_effect_captured'] else 0,
            'autocorrelation': 100 if stat_similarity['autocorrelation_similar'] else 0
        }
        
        weights = {
            'kl_divergence': 0.2,
            'wasserstein': 0.2,
            'volatility_clustering': 0.2,
            'tail_risk': 0.15,
            'leverage_effect': 0.15,
            'autocorrelation': 0.1
        }
        
        overall_score = sum(score_components[k] * weights[k] for k in score_components)
        
        report = {
            'statistical_similarity': stat_similarity,
            'financial_characteristics': fin_characteristics,
            'score_components': score_components,
            'overall_score': overall_score,
            'targets_met': {
                'kl_divergence': stat_similarity['kl_target_met'],
                'wasserstein_distance': stat_similarity['wasserstein_target_met'],
                'financial_properties': all([
                    fin_characteristics['volatility_clustering'].get('volatility_clustering_captured', False),
                    fin_characteristics['tail_risk']['tail_risk_captured'],
                    fin_characteristics['leverage_effect']['leverage_effect_captured']
                ])
            },
            'summary': {
                'score': overall_score,
                'grade': 'Excellent' if overall_score >= 85 else 'Good' if overall_score >= 70 else 'Fair' if overall_score >= 50 else 'Poor',
                'recommendation': 'Ready for production' if overall_score >= 85 else 'Minor improvements needed' if overall_score >= 70 else 'Significant improvements required'
            }
        }
        
        logger.info(f"Evaluation complete. Overall score: {overall_score:.2f}/100")
        
        return report


class FinancialMetricsEvaluator:
    """
    Evaluate financial-specific metrics for generated data quality.
    """
    
    def __init__(self):
        """Initialize financial metrics evaluator."""
        self.metrics = {}
        logger.info("Initialized FinancialMetricsEvaluator")
    
    def calculate_stylized_facts(self, returns: np.ndarray) -> Dict[str, Any]:
        """
        Calculate financial stylized facts.
        
        Args:
            returns: Return series
            
        Returns:
            Dictionary of stylized facts
        """
        returns = np.asarray(returns).flatten()
        
        # 1. Heavy tails
        kurtosis = stats.kurtosis(returns)
        jarque_bera_stat, jarque_bera_pvalue = stats.jarque_bera(returns)
        
        # 2. Volatility clustering
        squared_returns = returns ** 2
        acf_squared = acf(squared_returns, nlags=20, fft=True)
        
        # 3. Leverage effect
        neg_returns = returns[returns < 0]
        pos_returns = returns[returns > 0]
        volatility_asymmetry = np.std(neg_returns) / np.std(pos_returns) if len(pos_returns) > 0 else np.inf
        
        # 4. Aggregational Gaussianity
        # Compare distributions at different time scales
        daily_returns = returns
        weekly_returns = pd.Series(returns).rolling(5).sum().dropna().values
        monthly_returns = pd.Series(returns).rolling(21).sum().dropna().values
        
        daily_kurtosis = stats.kurtosis(daily_returns)
        weekly_kurtosis = stats.kurtosis(weekly_returns) if len(weekly_returns) > 0 else 0
        monthly_kurtosis = stats.kurtosis(monthly_returns) if len(monthly_returns) > 0 else 0
        
        # 5. Absence of linear autocorrelation in returns
        returns_acf = acf(returns, nlags=20, fft=True)
        
        stylized_facts = {
            'heavy_tails': {
                'kurtosis': float(kurtosis),
                'excess_kurtosis': float(kurtosis - 3),
                'is_leptokurtic': kurtosis > 3,
                'jarque_bera_stat': float(jarque_bera_stat),
                'jarque_bera_pvalue': float(jarque_bera_pvalue),
                'is_normal': jarque_bera_pvalue > 0.05
            },
            'volatility_clustering': {
                'squared_returns_acf_mean': float(np.mean(np.abs(acf_squared[1:]))),
                'has_volatility_clustering': np.mean(np.abs(acf_squared[1:])) > 0.1
            },
            'leverage_effect': {
                'volatility_asymmetry_ratio': float(volatility_asymmetry),
                'has_leverage_effect': volatility_asymmetry > 1.0
            },
            'aggregational_gaussianity': {
                'daily_kurtosis': float(daily_kurtosis),
                'weekly_kurtosis': float(weekly_kurtosis),
                'monthly_kurtosis': float(monthly_kurtosis),
                'kurtosis_decay': float(daily_kurtosis - monthly_kurtosis) if monthly_kurtosis > 0 else 0
            },
            'no_linear_autocorrelation': {
                'returns_acf_mean': float(np.mean(np.abs(returns_acf[1:]))),
                'has_no_autocorrelation': np.mean(np.abs(returns_acf[1:])) < 0.05
            }
        }
        
        return stylized_facts
    
    def compare_risk_metrics(self,
                           real_returns: np.ndarray,
                           generated_returns: np.ndarray) -> Dict[str, Any]:
        """
        Compare risk metrics between real and generated data.
        
        Args:
            real_returns: Real return series
            generated_returns: Generated return series
            
        Returns:
            Risk metrics comparison
        """
        metrics = {}
        
        # Value at Risk (VaR)
        for confidence in [0.95, 0.99]:
            real_var = np.percentile(real_returns, (1 - confidence) * 100)
            gen_var = np.percentile(generated_returns, (1 - confidence) * 100)
            
            metrics[f'var_{int(confidence*100)}'] = {
                'real': float(real_var),
                'generated': float(gen_var),
                'relative_difference': float((gen_var - real_var) / abs(real_var))
            }
        
        # Conditional Value at Risk (CVaR)
        for confidence in [0.95, 0.99]:
            threshold_real = np.percentile(real_returns, (1 - confidence) * 100)
            threshold_gen = np.percentile(generated_returns, (1 - confidence) * 100)
            
            real_cvar = real_returns[real_returns <= threshold_real].mean()
            gen_cvar = generated_returns[generated_returns <= threshold_gen].mean()
            
            metrics[f'cvar_{int(confidence*100)}'] = {
                'real': float(real_cvar),
                'generated': float(gen_cvar),
                'relative_difference': float((gen_cvar - real_cvar) / abs(real_cvar))
            }
        
        # Maximum Drawdown
        real_cumret = np.cumprod(1 + real_returns)
        gen_cumret = np.cumprod(1 + generated_returns)
        
        real_drawdown = (real_cumret / np.maximum.accumulate(real_cumret) - 1).min()
        gen_drawdown = (gen_cumret / np.maximum.accumulate(gen_cumret) - 1).min()
        
        metrics['max_drawdown'] = {
            'real': float(real_drawdown),
            'generated': float(gen_drawdown),
            'relative_difference': float((gen_drawdown - real_drawdown) / abs(real_drawdown))
        }
        
        # Sharpe Ratio (assuming risk-free rate = 0)
        real_sharpe = np.mean(real_returns) / np.std(real_returns) * np.sqrt(252)
        gen_sharpe = np.mean(generated_returns) / np.std(generated_returns) * np.sqrt(252)
        
        metrics['sharpe_ratio'] = {
            'real': float(real_sharpe),
            'generated': float(gen_sharpe),
            'relative_difference': float((gen_sharpe - real_sharpe) / (abs(real_sharpe) + 1e-10))
        }
        
        # Sortino Ratio
        real_downside = real_returns[real_returns < 0]
        gen_downside = generated_returns[generated_returns < 0]
        
        real_sortino = np.mean(real_returns) / np.std(real_downside) * np.sqrt(252) if len(real_downside) > 0 else 0
        gen_sortino = np.mean(generated_returns) / np.std(gen_downside) * np.sqrt(252) if len(gen_downside) > 0 else 0
        
        metrics['sortino_ratio'] = {
            'real': float(real_sortino),
            'generated': float(gen_sortino),
            'relative_difference': float((gen_sortino - real_sortino) / (abs(real_sortino) + 1e-10))
        }
        
        return metrics