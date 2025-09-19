"""
Market Data Generation Evaluation Module (FR-4.1)

This module implements comprehensive evaluation functions for market data generation
according to FR-4.1 requirements in project.txt.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from scipy import stats
from scipy.stats import kstest, anderson, wasserstein_distance
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt
import seaborn as sns
from arch import arch_model
try:
    from copulae import GaussianCopula, StudentCopula, ClaytonCopula, GumbelCopula
    COPULAE_AVAILABLE = True
except ImportError:
    COPULAE_AVAILABLE = False
    # Define dummy classes if copulae is not available
    class GaussianCopula:
        pass
    class StudentCopula:
        pass
    class ClaytonCopula:
        pass
    class GumbelCopula:
        pass
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class MarketDataEvaluator:
    """
    Comprehensive market data generation evaluation according to FR-4.1.
    
    Provides:
    - Statistical analysis tools (KS test, Anderson-Darling test)
    - Moment comparison (skewness, kurtosis, mean, variance)
    - Time series characteristic analysis (ACF/PACF, Ljung-Box test)
    - Dependency structure analysis (Copula function fitting)
    - Financial characteristic verification (GARCH models, EVT)
    - Data quality scoreboard
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize market data evaluator.
        
        Args:
            significance_level: Significance level for statistical tests
        """
        self.significance_level = significance_level
        self.evaluation_results = {}
        logger.info(f"Initialized MarketDataEvaluator with significance level {significance_level}")
    
    def evaluate_distribution_comparison(self, 
                                       real_data: np.ndarray,
                                       generated_data: np.ndarray) -> Dict[str, Any]:
        """
        Compare probability distributions using multiple statistical tests.
        
        Args:
            real_data: Real market data
            generated_data: Generated market data
            
        Returns:
            Dictionary containing test results
        """
        real_data = np.asarray(real_data).flatten()
        generated_data = np.asarray(generated_data).flatten()
        
        results = {}
        
        # 1. Kolmogorov-Smirnov test
        ks_stat, ks_pvalue = stats.ks_2samp(real_data, generated_data)
        results['ks_test'] = {
            'statistic': float(ks_stat),
            'p_value': float(ks_pvalue),
            'reject_null': ks_pvalue < self.significance_level,
            'interpretation': 'Distributions differ' if ks_pvalue < self.significance_level else 'Distributions similar'
        }
        
        # 2. Anderson-Darling test (on standardized data)
        real_std = (real_data - np.mean(real_data)) / np.std(real_data)
        gen_std = (generated_data - np.mean(generated_data)) / np.std(generated_data)
        
        ad_real = anderson(real_std)
        ad_gen = anderson(gen_std)
        
        results['anderson_darling'] = {
            'real_statistic': float(ad_real.statistic),
            'generated_statistic': float(ad_gen.statistic),
            'critical_values': ad_real.critical_values.tolist(),
            'significance_levels': ad_real.significance_level.tolist(),
            'statistic_difference': float(abs(ad_real.statistic - ad_gen.statistic))
        }
        
        # 3. Wasserstein distance
        w_distance = wasserstein_distance(real_data, generated_data)
        results['wasserstein_distance'] = float(w_distance)
        
        # 4. Kullback-Leibler divergence
        kl_div = self._calculate_kl_divergence(real_data, generated_data)
        results['kl_divergence'] = float(kl_div)
        
        logger.info("Distribution comparison completed")
        return results
    
    def evaluate_moment_comparison(self,
                                 real_data: np.ndarray,
                                 generated_data: np.ndarray) -> Dict[str, Any]:
        """
        Compare statistical moments between real and generated data.
        
        Args:
            real_data: Real market data
            generated_data: Generated market data
            
        Returns:
            Dictionary containing moment comparisons
        """
        real_data = np.asarray(real_data).flatten()
        generated_data = np.asarray(generated_data).flatten()
        
        results = {}
        
        # Calculate moments for both datasets
        moments = ['mean', 'variance', 'skewness', 'kurtosis']
        
        for moment in moments:
            if moment == 'mean':
                real_val = np.mean(real_data)
                gen_val = np.mean(generated_data)
            elif moment == 'variance':
                real_val = np.var(real_data)
                gen_val = np.var(generated_data)
            elif moment == 'skewness':
                real_val = stats.skew(real_data)
                gen_val = stats.skew(generated_data)
            elif moment == 'kurtosis':
                real_val = stats.kurtosis(real_data)
                gen_val = stats.kurtosis(generated_data)
            
            results[moment] = {
                'real': float(real_val),
                'generated': float(gen_val),
                'absolute_error': float(abs(real_val - gen_val)),
                'relative_error': float(abs(real_val - gen_val) / (abs(real_val) + 1e-10))
            }
        
        # Higher moments
        results['5th_moment'] = {
            'real': float(stats.moment(real_data, 5)),
            'generated': float(stats.moment(generated_data, 5))
        }
        
        results['6th_moment'] = {
            'real': float(stats.moment(real_data, 6)),
            'generated': float(stats.moment(generated_data, 6))
        }
        
        logger.info("Moment comparison completed")
        return results
    
    def evaluate_time_series_characteristics(self,
                                           real_data: np.ndarray,
                                           generated_data: np.ndarray,
                                           max_lag: int = 40) -> Dict[str, Any]:
        """
        Analyze time series characteristics.
        
        Args:
            real_data: Real market time series
            generated_data: Generated time series
            max_lag: Maximum lag for ACF/PACF analysis
            
        Returns:
            Dictionary containing time series analysis results
        """
        real_data = np.asarray(real_data).flatten()
        generated_data = np.asarray(generated_data).flatten()
        
        results = {}
        
        # 1. ACF/PACF analysis
        real_acf = acf(real_data, nlags=max_lag, fft=True)
        gen_acf = acf(generated_data, nlags=max_lag, fft=True)
        
        real_pacf = pacf(real_data, nlags=max_lag)
        gen_pacf = pacf(generated_data, nlags=max_lag)
        
        # ACF similarity metrics
        acf_rmse = np.sqrt(np.mean((real_acf - gen_acf)**2))
        acf_correlation = np.corrcoef(real_acf, gen_acf)[0, 1]
        
        results['acf_analysis'] = {
            'rmse': float(acf_rmse),
            'correlation': float(acf_correlation),
            'max_difference': float(np.max(np.abs(real_acf - gen_acf)))
        }
        
        # 2. Ljung-Box test
        lb_real = acorr_ljungbox(real_data, lags=20, return_df=True)
        lb_gen = acorr_ljungbox(generated_data, lags=20, return_df=True)
        
        results['ljung_box'] = {
            'real_mean_pvalue': float(lb_real['lb_pvalue'].mean()),
            'generated_mean_pvalue': float(lb_gen['lb_pvalue'].mean()),
            'real_has_autocorrelation': lb_real['lb_pvalue'].min() < self.significance_level,
            'generated_has_autocorrelation': lb_gen['lb_pvalue'].min() < self.significance_level
        }
        
        # 3. Stationarity tests (ADF)
        adf_real = adfuller(real_data)
        adf_gen = adfuller(generated_data)
        
        results['stationarity'] = {
            'real_adf_statistic': float(adf_real[0]),
            'real_adf_pvalue': float(adf_real[1]),
            'real_is_stationary': adf_real[1] < self.significance_level,
            'generated_adf_statistic': float(adf_gen[0]),
            'generated_adf_pvalue': float(adf_gen[1]),
            'generated_is_stationary': adf_gen[1] < self.significance_level
        }
        
        logger.info("Time series characteristic analysis completed")
        return results
    
    def evaluate_dependency_structure(self,
                                    real_data: Union[np.ndarray, pd.DataFrame],
                                    generated_data: Union[np.ndarray, pd.DataFrame]) -> Dict[str, Any]:
        """
        Analyze dependency structure using copula functions.
        
        Args:
            real_data: Real market data (can be multivariate)
            generated_data: Generated market data
            
        Returns:
            Dictionary containing copula analysis results
        """
        # Convert to DataFrame if necessary
        if isinstance(real_data, np.ndarray):
            if real_data.ndim == 1:
                real_data = real_data.reshape(-1, 1)
            real_data = pd.DataFrame(real_data)
        
        if isinstance(generated_data, np.ndarray):
            if generated_data.ndim == 1:
                generated_data = generated_data.reshape(-1, 1)
            generated_data = pd.DataFrame(generated_data)
        
        results = {}
        
        if real_data.shape[1] > 1 and COPULAE_AVAILABLE:  # Multivariate case
            # Fit various copulas
            copula_families = {
                'gaussian': GaussianCopula(dim=real_data.shape[1]),
                'student': StudentCopula(dim=real_data.shape[1]),
                'clayton': ClaytonCopula(dim=2) if real_data.shape[1] == 2 else None,
                'gumbel': GumbelCopula(dim=2) if real_data.shape[1] == 2 else None
            }
            
            for name, copula in copula_families.items():
                if copula is not None:
                    try:
                        # Fit to real data
                        copula.fit(real_data)
                        real_params = copula.params
                        
                        # Fit to generated data
                        copula_gen = type(copula)(dim=copula.dim)
                        copula_gen.fit(generated_data)
                        gen_params = copula_gen.params
                        
                        results[f'{name}_copula'] = {
                            'real_params': real_params.tolist() if hasattr(real_params, 'tolist') else float(real_params),
                            'generated_params': gen_params.tolist() if hasattr(gen_params, 'tolist') else float(gen_params),
                            'parameter_difference': float(np.mean(np.abs(real_params - gen_params)))
                        }
                    except Exception as e:
                        logger.warning(f"Failed to fit {name} copula: {e}")
                        results[f'{name}_copula'] = {'error': str(e)}
        elif real_data.shape[1] > 1 and not COPULAE_AVAILABLE:
            logger.warning("Copula analysis skipped: copulae package not installed")
        
        # Correlation structure
        real_corr = real_data.corr()
        gen_corr = generated_data.corr()
        
        results['correlation_structure'] = {
            'frobenius_norm_difference': float(np.linalg.norm(real_corr - gen_corr, 'fro')),
            'max_correlation_difference': float(np.max(np.abs(real_corr - gen_corr))),
            'mean_correlation_difference': float(np.mean(np.abs(real_corr - gen_corr)))
        }
        
        logger.info("Dependency structure analysis completed")
        return results
    
    def evaluate_volatility_characteristics(self,
                                          real_returns: np.ndarray,
                                          generated_returns: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate volatility characteristics using GARCH models.
        
        Args:
            real_returns: Real market returns
            generated_returns: Generated returns
            
        Returns:
            Dictionary containing volatility analysis results
        """
        real_returns = np.asarray(real_returns).flatten()
        generated_returns = np.asarray(generated_returns).flatten()
        
        results = {}
        
        # 1. GJR-GARCH model (captures leverage effect)
        try:
            gjr_real = arch_model(real_returns * 100, vol='Garch', p=1, o=1, q=1, dist='t')
            gjr_real_fit = gjr_real.fit(disp='off')
            
            gjr_gen = arch_model(generated_returns * 100, vol='Garch', p=1, o=1, q=1, dist='t')
            gjr_gen_fit = gjr_gen.fit(disp='off')
            
            results['gjr_garch'] = {
                'real_params': {
                    'omega': float(gjr_real_fit.params.get('omega', 0)),
                    'alpha': float(gjr_real_fit.params.get('alpha[1]', 0)),
                    'gamma': float(gjr_real_fit.params.get('gamma[1]', 0)),
                    'beta': float(gjr_real_fit.params.get('beta[1]', 0)),
                    'nu': float(gjr_real_fit.params.get('nu', 0))
                },
                'generated_params': {
                    'omega': float(gjr_gen_fit.params.get('omega', 0)),
                    'alpha': float(gjr_gen_fit.params.get('alpha[1]', 0)),
                    'gamma': float(gjr_gen_fit.params.get('gamma[1]', 0)),
                    'beta': float(gjr_gen_fit.params.get('beta[1]', 0)),
                    'nu': float(gjr_gen_fit.params.get('nu', 0))
                },
                'log_likelihood_real': float(gjr_real_fit.loglikelihood),
                'log_likelihood_generated': float(gjr_gen_fit.loglikelihood)
            }
        except Exception as e:
            logger.warning(f"GJR-GARCH fitting failed: {e}")
            results['gjr_garch'] = {'error': str(e)}
        
        # 2. EGARCH model
        try:
            egarch_real = arch_model(real_returns * 100, vol='EGARCH', p=1, q=1, dist='t')
            egarch_real_fit = egarch_real.fit(disp='off')
            
            egarch_gen = arch_model(generated_returns * 100, vol='EGARCH', p=1, q=1, dist='t')
            egarch_gen_fit = egarch_gen.fit(disp='off')
            
            results['egarch'] = {
                'real_params': {k: float(v) for k, v in egarch_real_fit.params.items()},
                'generated_params': {k: float(v) for k, v in egarch_gen_fit.params.items()},
                'log_likelihood_real': float(egarch_real_fit.loglikelihood),
                'log_likelihood_generated': float(egarch_gen_fit.loglikelihood)
            }
        except Exception as e:
            logger.warning(f"EGARCH fitting failed: {e}")
            results['egarch'] = {'error': str(e)}
        
        # 3. Realized volatility comparison
        window = 21  # Monthly
        real_vol = pd.Series(real_returns).rolling(window).std() * np.sqrt(252)
        gen_vol = pd.Series(generated_returns).rolling(window).std() * np.sqrt(252)
        
        results['realized_volatility'] = {
            'correlation': float(np.corrcoef(real_vol.dropna(), gen_vol.dropna())[0, 1]),
            'mean_difference': float(np.mean(real_vol) - np.mean(gen_vol)),
            'std_difference': float(np.std(real_vol) - np.std(gen_vol))
        }
        
        logger.info("Volatility characteristics evaluation completed")
        return results
    
    def evaluate_tail_risk_evt(self,
                             real_returns: np.ndarray,
                             generated_returns: np.ndarray,
                             threshold_percentile: float = 95.0) -> Dict[str, Any]:
        """
        Evaluate tail risk using Extreme Value Theory.
        
        Args:
            real_returns: Real market returns
            generated_returns: Generated returns
            threshold_percentile: Percentile for threshold selection
            
        Returns:
            Dictionary containing EVT analysis results
        """
        real_returns = np.asarray(real_returns).flatten()
        generated_returns = np.asarray(generated_returns).flatten()
        
        results = {}
        
        # 1. Basic tail statistics
        for percentile in [95, 99, 99.5]:
            real_var = np.percentile(real_returns, 100 - percentile)
            gen_var = np.percentile(generated_returns, 100 - percentile)
            
            # CVaR (Expected Shortfall)
            real_cvar = real_returns[real_returns <= real_var].mean()
            gen_cvar = generated_returns[generated_returns <= gen_var].mean()
            
            results[f'var_{percentile}'] = {
                'real': float(real_var),
                'generated': float(gen_var),
                'relative_error': float(abs(real_var - gen_var) / abs(real_var))
            }
            
            results[f'cvar_{percentile}'] = {
                'real': float(real_cvar),
                'generated': float(gen_cvar),
                'relative_error': float(abs(real_cvar - gen_cvar) / abs(real_cvar))
            }
        
        # 2. Fit Generalized Pareto Distribution to tails
        threshold_real = np.percentile(np.abs(real_returns), threshold_percentile)
        threshold_gen = np.percentile(np.abs(generated_returns), threshold_percentile)
        
        # Negative tail
        neg_exceedances_real = -real_returns[real_returns < -threshold_real] - threshold_real
        neg_exceedances_gen = -generated_returns[generated_returns < -threshold_gen] - threshold_gen
        
        if len(neg_exceedances_real) > 10 and len(neg_exceedances_gen) > 10:
            try:
                # Fit GPD
                shape_real, loc_real, scale_real = stats.genpareto.fit(neg_exceedances_real)
                shape_gen, loc_gen, scale_gen = stats.genpareto.fit(neg_exceedances_gen)
                
                results['gpd_negative_tail'] = {
                    'real_shape': float(shape_real),
                    'real_scale': float(scale_real),
                    'generated_shape': float(shape_gen),
                    'generated_scale': float(scale_gen),
                    'shape_difference': float(abs(shape_real - shape_gen)),
                    'scale_difference': float(abs(scale_real - scale_gen))
                }
            except Exception as e:
                logger.warning(f"GPD fitting failed: {e}")
                results['gpd_negative_tail'] = {'error': str(e)}
        
        # 3. Hill estimator for tail index
        k = int(0.1 * len(real_returns))  # Use top 10%
        
        real_sorted = np.sort(np.abs(real_returns))[::-1]
        gen_sorted = np.sort(np.abs(generated_returns))[::-1]
        
        if k > 0:
            real_hill = np.mean(np.log(real_sorted[:k] / real_sorted[k]))
            gen_hill = np.mean(np.log(gen_sorted[:k] / gen_sorted[k]))
            
            results['hill_estimator'] = {
                'real_tail_index': float(1 / real_hill) if real_hill > 0 else float('inf'),
                'generated_tail_index': float(1 / gen_hill) if gen_hill > 0 else float('inf'),
                'relative_difference': float(abs(real_hill - gen_hill) / abs(real_hill)) if real_hill > 0 else float('inf')
            }
        
        logger.info("Tail risk EVT evaluation completed")
        return results
    
    def evaluate_risk_factor_sensitivity(self,
                                       real_returns: pd.DataFrame,
                                       generated_returns: pd.DataFrame,
                                       market_returns: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Evaluate risk factor sensitivity using Fama-French style analysis.
        
        Args:
            real_returns: Real asset returns (DataFrame with multiple assets)
            generated_returns: Generated asset returns
            market_returns: Market returns for beta calculation
            
        Returns:
            Dictionary containing risk factor analysis
        """
        results = {}
        
        if isinstance(real_returns, np.ndarray):
            real_returns = pd.DataFrame(real_returns)
        if isinstance(generated_returns, np.ndarray):
            generated_returns = pd.DataFrame(generated_returns)
        
        # 1. Market beta analysis
        if market_returns is not None:
            real_betas = {}
            gen_betas = {}
            
            for col in real_returns.columns:
                if col in generated_returns.columns:
                    # Calculate beta
                    cov_real = np.cov(real_returns[col], market_returns)[0, 1]
                    var_market = np.var(market_returns)
                    real_betas[col] = cov_real / var_market
                    
                    cov_gen = np.cov(generated_returns[col], market_returns)[0, 1]
                    gen_betas[col] = cov_gen / var_market
            
            results['market_beta'] = {
                'real_betas': {k: float(v) for k, v in real_betas.items()},
                'generated_betas': {k: float(v) for k, v in gen_betas.items()},
                'mean_beta_difference': float(np.mean([abs(real_betas[k] - gen_betas[k]) 
                                                      for k in real_betas if k in gen_betas]))
            }
        
        # 2. Cross-sectional dispersion
        real_cross_dispersion = real_returns.std(axis=1)
        gen_cross_dispersion = generated_returns.std(axis=1)
        
        results['cross_sectional_dispersion'] = {
            'real_mean': float(real_cross_dispersion.mean()),
            'generated_mean': float(gen_cross_dispersion.mean()),
            'correlation': float(np.corrcoef(real_cross_dispersion, gen_cross_dispersion)[0, 1])
        }
        
        # 3. Factor mimicking portfolios (simplified)
        # Long-short portfolio based on momentum
        if len(real_returns) > 20:
            # Calculate momentum
            real_momentum = real_returns.rolling(20).mean()
            gen_momentum = generated_returns.rolling(20).mean()
            
            # Form portfolios (simplified: top 30% - bottom 30%)
            real_long_short = []
            gen_long_short = []
            
            for i in range(20, len(real_returns)):
                real_ranks = real_momentum.iloc[i].rank()
                gen_ranks = gen_momentum.iloc[i].rank()
                
                n_assets = len(real_ranks)
                cutoff_high = int(0.7 * n_assets)
                cutoff_low = int(0.3 * n_assets)
                
                real_long = real_returns.iloc[i][real_ranks >= cutoff_high].mean()
                real_short = real_returns.iloc[i][real_ranks <= cutoff_low].mean()
                real_long_short.append(real_long - real_short)
                
                gen_long = generated_returns.iloc[i][gen_ranks >= cutoff_high].mean()
                gen_short = generated_returns.iloc[i][gen_ranks <= cutoff_low].mean()
                gen_long_short.append(gen_long - gen_short)
            
            results['momentum_factor'] = {
                'real_mean_return': float(np.mean(real_long_short)),
                'generated_mean_return': float(np.mean(gen_long_short)),
                'correlation': float(np.corrcoef(real_long_short, gen_long_short)[0, 1])
            }
        
        logger.info("Risk factor sensitivity evaluation completed")
        return results
    
    def create_quality_scoreboard(self,
                                real_data: Union[np.ndarray, pd.DataFrame],
                                generated_data: Union[np.ndarray, pd.DataFrame],
                                weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Create comprehensive data quality scoreboard (0-100).
        
        Args:
            real_data: Real market data
            generated_data: Generated market data
            weights: Optional weights for different metrics
            
        Returns:
            Dictionary containing quality scores and composite score
        """
        # Default weights if not provided
        if weights is None:
            weights = {
                'distribution': 0.15,
                'moments': 0.15,
                'time_series': 0.15,
                'volatility': 0.20,
                'tail_risk': 0.20,
                'dependencies': 0.15
            }
        
        scores = {}
        
        # 1. Distribution similarity score
        dist_eval = self.evaluate_distribution_comparison(real_data, generated_data)
        ks_score = 100 * (1 - min(dist_eval['ks_test']['statistic'], 1))
        w_score = 100 * (1 - min(dist_eval['wasserstein_distance'] / 0.1, 1))
        scores['distribution'] = (ks_score + w_score) / 2
        
        # 2. Moments score
        moment_eval = self.evaluate_moment_comparison(real_data, generated_data)
        moment_errors = [moment_eval[m]['relative_error'] for m in ['mean', 'variance', 'skewness', 'kurtosis']]
        scores['moments'] = 100 * (1 - min(np.mean(moment_errors), 1))
        
        # 3. Time series characteristics score
        ts_eval = self.evaluate_time_series_characteristics(real_data, generated_data)
        acf_score = 100 * ts_eval['acf_analysis']['correlation']
        lb_score = 100 * (1 - abs(ts_eval['ljung_box']['real_mean_pvalue'] - 
                                  ts_eval['ljung_box']['generated_mean_pvalue']))
        scores['time_series'] = (acf_score + lb_score) / 2
        
        # 4. Volatility characteristics score (if returns data)
        try:
            vol_eval = self.evaluate_volatility_characteristics(real_data, generated_data)
            if 'gjr_garch' in vol_eval and 'error' not in vol_eval['gjr_garch']:
                param_diffs = []
                for param in ['alpha', 'beta', 'gamma']:
                    real_p = vol_eval['gjr_garch']['real_params'].get(param, 0)
                    gen_p = vol_eval['gjr_garch']['generated_params'].get(param, 0)
                    if real_p != 0:
                        param_diffs.append(abs(real_p - gen_p) / abs(real_p))
                scores['volatility'] = 100 * (1 - min(np.mean(param_diffs), 1))
            else:
                scores['volatility'] = 50  # Default score
        except:
            scores['volatility'] = 50
        
        # 5. Tail risk score
        try:
            tail_eval = self.evaluate_tail_risk_evt(real_data, generated_data)
            var_errors = [tail_eval[f'var_{p}']['relative_error'] 
                         for p in [95, 99] if f'var_{p}' in tail_eval]
            scores['tail_risk'] = 100 * (1 - min(np.mean(var_errors), 1))
        except:
            scores['tail_risk'] = 50
        
        # 6. Dependencies score (if multivariate)
        if isinstance(real_data, pd.DataFrame) and real_data.shape[1] > 1:
            dep_eval = self.evaluate_dependency_structure(real_data, generated_data)
            corr_diff = dep_eval['correlation_structure']['mean_correlation_difference']
            scores['dependencies'] = 100 * (1 - min(corr_diff, 1))
        else:
            scores['dependencies'] = 100  # Perfect score for univariate
        
        # Calculate composite score
        composite_score = sum(scores[k] * weights.get(k, 0) for k in scores)
        
        # Market environment evaluation
        results = {
            'component_scores': scores,
            'weights': weights,
            'composite_score': float(composite_score),
            'grade': self._get_grade(composite_score),
            'evaluation_by_environment': self._evaluate_by_market_environment(
                real_data, generated_data, scores
            )
        }
        
        logger.info(f"Quality scoreboard created. Composite score: {composite_score:.2f}")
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
        return stats.entropy(p_hist, q_hist)
    
    def _get_grade(self, score: float) -> str:
        """Convert numeric score to grade."""
        if score >= 90:
            return 'Excellent'
        elif score >= 80:
            return 'Very Good'
        elif score >= 70:
            return 'Good'
        elif score >= 60:
            return 'Fair'
        elif score >= 50:
            return 'Poor'
        else:
            return 'Very Poor'
    
    def _evaluate_by_market_environment(self,
                                      real_data: np.ndarray,
                                      generated_data: np.ndarray,
                                      base_scores: Dict[str, float]) -> Dict[str, Any]:
        """Evaluate performance in different market environments."""
        real_data = np.asarray(real_data).flatten()
        generated_data = np.asarray(generated_data).flatten()
        
        # Define market environments based on volatility and returns
        vol_threshold = np.std(real_data)
        
        # Normal times: low volatility periods
        normal_mask = np.abs(real_data) < 2 * vol_threshold
        crisis_mask = np.abs(real_data) >= 2 * vol_threshold
        
        results = {}
        
        if np.sum(normal_mask) > 10:
            # Evaluate normal times
            normal_real = real_data[normal_mask]
            normal_gen = generated_data[normal_mask]
            
            normal_scores = {}
            # Simplified evaluation for normal times
            normal_scores['distribution'] = 100 * (1 - wasserstein_distance(normal_real, normal_gen) / 0.1)
            normal_scores['moments'] = 100 * (1 - abs(np.mean(normal_real) - np.mean(normal_gen)) / 
                                             (abs(np.mean(normal_real)) + 1e-10))
            
            results['normal_times'] = {
                'proportion': float(np.sum(normal_mask) / len(real_data)),
                'avg_score': float(np.mean(list(normal_scores.values())))
            }
        
        if np.sum(crisis_mask) > 10:
            # Evaluate crisis times
            crisis_real = real_data[crisis_mask]
            crisis_gen = generated_data[crisis_mask]
            
            crisis_scores = {}
            # Focus on tail behavior during crisis
            crisis_scores['tail_accuracy'] = 100 * (1 - abs(np.min(crisis_real) - np.min(crisis_gen)) / 
                                                   (abs(np.min(crisis_real)) + 1e-10))
            
            results['crisis_times'] = {
                'proportion': float(np.sum(crisis_mask) / len(real_data)),
                'avg_score': float(crisis_scores['tail_accuracy'])
            }
        
        return results
    
    def create_evaluation_plots(self,
                              real_data: np.ndarray,
                              generated_data: np.ndarray,
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comprehensive evaluation plots.
        
        Args:
            real_data: Real market data
            generated_data: Generated market data
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 16))
        
        # Create a 4x3 grid
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 1. Distribution comparison
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(real_data, bins=50, alpha=0.5, label='Real', density=True)
        ax1.hist(generated_data, bins=50, alpha=0.5, label='Generated', density=True)
        ax1.set_title('Distribution Comparison')
        ax1.legend()
        
        # 2. Q-Q plot
        ax2 = fig.add_subplot(gs[0, 1])
        stats.probplot(generated_data, dist=stats.norm, 
                      sparams=(np.mean(real_data), np.std(real_data)), plot=ax2)
        ax2.set_title('Q-Q Plot')
        
        # 3. Time series
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(real_data[:500], label='Real', alpha=0.7)
        ax3.plot(generated_data[:500], label='Generated', alpha=0.7)
        ax3.set_title('Time Series (First 500 points)')
        ax3.legend()
        
        # 4. ACF comparison
        ax4 = fig.add_subplot(gs[1, 0])
        real_acf = acf(real_data, nlags=40, fft=True)
        gen_acf = acf(generated_data, nlags=40, fft=True)
        ax4.plot(real_acf, 'o-', label='Real')
        ax4.plot(gen_acf, 's-', label='Generated')
        ax4.set_title('Autocorrelation Function')
        ax4.legend()
        
        # 5. Squared returns (volatility clustering)
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(real_data[:500]**2, label='Real', alpha=0.7)
        ax5.plot(generated_data[:500]**2, label='Generated', alpha=0.7)
        ax5.set_title('Squared Returns')
        ax5.legend()
        
        # 6. Rolling volatility
        ax6 = fig.add_subplot(gs[1, 2])
        window = 21
        real_vol = pd.Series(real_data).rolling(window).std()
        gen_vol = pd.Series(generated_data).rolling(window).std()
        ax6.plot(real_vol[:500], label='Real', alpha=0.7)
        ax6.plot(gen_vol[:500], label='Generated', alpha=0.7)
        ax6.set_title(f'Rolling Volatility (window={window})')
        ax6.legend()
        
        # 7. Tail comparison
        ax7 = fig.add_subplot(gs[2, 0])
        # Log-log plot of tail
        real_sorted = np.sort(np.abs(real_data))[::-1]
        gen_sorted = np.sort(np.abs(generated_data))[::-1]
        n = len(real_sorted)
        p = np.arange(1, n+1) / n
        ax7.loglog(real_sorted[:int(0.1*n)], p[:int(0.1*n)], 'o', label='Real', markersize=3)
        ax7.loglog(gen_sorted[:int(0.1*n)], p[:int(0.1*n)], 's', label='Generated', markersize=3)
        ax7.set_title('Tail Distribution (Log-Log)')
        ax7.set_xlabel('|Return|')
        ax7.set_ylabel('P(|R| > x)')
        ax7.legend()
        
        # 8. Moment comparison
        ax8 = fig.add_subplot(gs[2, 1])
        moments = ['Mean', 'Std', 'Skew', 'Kurt']
        real_moments = [np.mean(real_data), np.std(real_data), 
                       stats.skew(real_data), stats.kurtosis(real_data)]
        gen_moments = [np.mean(generated_data), np.std(generated_data),
                      stats.skew(generated_data), stats.kurtosis(generated_data)]
        x = np.arange(len(moments))
        width = 0.35
        ax8.bar(x - width/2, real_moments, width, label='Real')
        ax8.bar(x + width/2, gen_moments, width, label='Generated')
        ax8.set_xticks(x)
        ax8.set_xticklabels(moments)
        ax8.set_title('Statistical Moments')
        ax8.legend()
        
        # 9. Quality scoreboard
        ax9 = fig.add_subplot(gs[2, 2])
        scoreboard = self.create_quality_scoreboard(real_data, generated_data)
        scores = scoreboard['component_scores']
        
        categories = list(scores.keys())
        values = list(scores.values())
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax9 = plt.subplot(gs[2, 2], projection='polar')
        ax9.plot(angles, values, 'o-', linewidth=2)
        ax9.fill(angles, values, alpha=0.25)
        ax9.set_xticks(angles[:-1])
        ax9.set_xticklabels(categories)
        ax9.set_ylim(0, 100)
        ax9.set_title(f'Quality Score: {scoreboard["composite_score"]:.1f}/100')
        
        # 10. Return distribution tails
        ax10 = fig.add_subplot(gs[3, 0])
        # Focus on left tail
        threshold = np.percentile(real_data, 5)
        real_tail = real_data[real_data < threshold]
        gen_tail = generated_data[generated_data < np.percentile(generated_data, 5)]
        ax10.hist(real_tail, bins=30, alpha=0.5, label='Real', density=True)
        ax10.hist(gen_tail, bins=30, alpha=0.5, label='Generated', density=True)
        ax10.set_title('Left Tail Distribution (5th percentile)')
        ax10.legend()
        
        # 11. Empirical CDF comparison
        ax11 = fig.add_subplot(gs[3, 1])
        real_sorted = np.sort(real_data)
        gen_sorted = np.sort(generated_data)
        p = np.linspace(0, 1, len(real_sorted))
        ax11.plot(real_sorted, p, label='Real', linewidth=2)
        ax11.plot(gen_sorted, p, label='Generated', linewidth=2)
        ax11.set_title('Empirical CDF')
        ax11.set_xlabel('Value')
        ax11.set_ylabel('Cumulative Probability')
        ax11.legend()
        
        # 12. Summary text
        ax12 = fig.add_subplot(gs[3, 2])
        ax12.axis('off')
        summary_text = f"""
Data Quality Summary
-------------------
Composite Score: {scoreboard['composite_score']:.1f}/100
Grade: {scoreboard['grade']}

Component Scores:
"""
        for comp, score in scores.items():
            summary_text += f"\n{comp.capitalize()}: {score:.1f}"
        
        ax12.text(0.1, 0.9, summary_text, transform=ax12.transAxes,
                 fontsize=12, verticalalignment='top', fontfamily='monospace')
        
        plt.suptitle('Market Data Generation Evaluation Dashboard', fontsize=16)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Evaluation plots saved to {save_path}")
        
        return fig


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create evaluator
    evaluator = MarketDataEvaluator()
    
    # Generate sample data for testing
    np.random.seed(42)
    n_samples = 1000
    
    # Real data: GARCH process
    real_returns = np.zeros(n_samples)
    volatility = np.zeros(n_samples)
    volatility[0] = 0.01
    
    for t in range(1, n_samples):
        volatility[t] = np.sqrt(0.00001 + 0.1 * real_returns[t-1]**2 + 0.85 * volatility[t-1]**2)
        real_returns[t] = np.random.normal(0.0001, volatility[t])
    
    # Generated data: Similar but not identical
    gen_returns = real_returns + np.random.normal(0, 0.002, n_samples)
    
    # Run evaluation
    print("Running market data evaluation...")
    
    # Distribution comparison
    dist_results = evaluator.evaluate_distribution_comparison(real_returns, gen_returns)
    print(f"\nKS test p-value: {dist_results['ks_test']['p_value']:.4f}")
    print(f"Wasserstein distance: {dist_results['wasserstein_distance']:.4f}")
    
    # Create quality scoreboard
    scoreboard = evaluator.create_quality_scoreboard(real_returns, gen_returns)
    print(f"\nComposite Quality Score: {scoreboard['composite_score']:.1f}/100")
    print(f"Grade: {scoreboard['grade']}")