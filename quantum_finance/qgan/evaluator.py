import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import jensenshannon
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf
from arch import arch_model
from typing import List, Dict, Tuple, Union, Optional, Any
import logging
from sklearn.neighbors import KernelDensity
import os
from sklearn.decomposition import PCA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)

class QGANEvaluator:
    """
    Enhanced evaluator for qGAN with comprehensive financial metrics.
    
    Features:
    - Advanced statistical metrics
    - Tail risk analysis
    - Regime change detection
    - Market microstructure analysis
    - Cross-asset correlation analysis
    """
    
    def __init__(self, output_dir: str = './output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize advanced statistical tools
        self.arch_model = None  # For volatility modeling
        self.regime_detector = None  # For regime change detection
        
        logger.info(f"Initialized Enhanced QGAN Evaluator with output directory {output_dir}")
    
    def calculate_kl_divergence(self, real_data: np.ndarray, generated_data: np.ndarray, 
                              bins: int = 50, epsilon: float = 1e-10) -> float:
        """
        Calculate Kullback-Leibler divergence between real and generated distributions.
        
        Args:
            real_data (np.ndarray): Real data samples
            generated_data (np.ndarray): Generated data samples
            bins (int): Number of bins for histogram
            epsilon (float): Small value to avoid division by zero
            
        Returns:
            float: KL divergence score (lower is better)
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        generated_data = generated_data.flatten()
        
        # Determine range for histograms (use combined range of both datasets)
        min_val = min(real_data.min(), generated_data.min())
        max_val = max(real_data.max(), generated_data.max())
        
        # Create histograms
        real_hist, bin_edges = np.histogram(real_data, bins=bins, range=(min_val, max_val), density=True)
        gen_hist, _ = np.histogram(generated_data, bins=bins, range=(min_val, max_val), density=True)
        
        # Add small epsilon to avoid division by zero or log of zero
        real_hist = real_hist + epsilon
        gen_hist = gen_hist + epsilon
        
        # Normalize histograms to create proper probability distributions
        real_hist = real_hist / real_hist.sum()
        gen_hist = gen_hist / gen_hist.sum()
        
        # Calculate KL divergence: KL(P||Q) = sum(P * log(P/Q))
        kl_div = np.sum(real_hist * np.log(real_hist / gen_hist))
        
        logger.info(f"KL Divergence: {kl_div:.6f}")
        return kl_div
    
    def calculate_js_divergence(self, real_data: np.ndarray, generated_data: np.ndarray, 
                              bins: int = 50, epsilon: float = 1e-10) -> float:
        """
        Calculate Jensen-Shannon divergence between real and generated distributions.
        JS divergence is a symmetrized and smoothed version of KL divergence.
        
        Args:
            real_data (np.ndarray): Real data samples
            generated_data (np.ndarray): Generated data samples
            bins (int): Number of bins for histogram
            epsilon (float): Small value to avoid division by zero
            
        Returns:
            float: JS divergence score (lower is better)
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        generated_data = generated_data.flatten()
        
        # Determine range for histograms
        min_val = min(real_data.min(), generated_data.min())
        max_val = max(real_data.max(), generated_data.max())
        
        # Create histograms
        real_hist, bin_edges = np.histogram(real_data, bins=bins, range=(min_val, max_val), density=True)
        gen_hist, _ = np.histogram(generated_data, bins=bins, range=(min_val, max_val), density=True)
        
        # Add small epsilon to avoid division by zero or log of zero
        real_hist = real_hist + epsilon
        gen_hist = gen_hist + epsilon
        
        # Normalize histograms to create proper probability distributions
        real_hist = real_hist / real_hist.sum()
        gen_hist = gen_hist / gen_hist.sum()
        
        # Calculate JS divergence
        js_div = jensenshannon(real_hist, gen_hist, base=2)
        
        logger.info(f"JS Divergence: {js_div:.6f}")
        return js_div
    
    def calculate_wasserstein_distance(self, real_data: np.ndarray, generated_data: np.ndarray) -> float:
        """
        Calculate Wasserstein distance (Earth Mover's Distance).
        
        Args:
            real_data (np.ndarray): Real data samples
            generated_data (np.ndarray): Generated data samples
            
        Returns:
            float: Wasserstein distance (lower is better)
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        generated_data = generated_data.flatten()
        
        # Sort the data for empirical CDF computation
        real_sorted = np.sort(real_data)
        generated_sorted = np.sort(generated_data)
        
        # Compute empirical CDFs using linear interpolation
        n_real = len(real_sorted)
        n_generated = len(generated_sorted)
        
        # Combine both arrays for evaluation points
        all_points = np.concatenate([real_sorted, generated_sorted])
        all_points.sort()
        
        # Evaluate empirical CDFs at all points
        real_cdf = np.searchsorted(real_sorted, all_points, side='right') / n_real
        generated_cdf = np.searchsorted(generated_sorted, all_points, side='right') / n_generated
        
        # Calculate Wasserstein distance as area between CDFs
        wasserstein = np.trapz(np.abs(real_cdf - generated_cdf), all_points)
        
        logger.info(f"Wasserstein Distance: {wasserstein:.6f}")
        return wasserstein
    
    def evaluate_financial_properties(self, 
                                   real_data: np.ndarray, 
                                   generated_data: np.ndarray,
                                   confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Comprehensive evaluation of financial properties.
        
        Args:
            real_data: Real financial time series
            generated_data: Generated financial time series
            confidence_level: Confidence level for risk metrics
            
        Returns:
            Dictionary of comprehensive financial metrics
        """
        metrics = {}
        
        # 1. Basic Statistical Properties
        metrics.update(self._evaluate_basic_statistics(real_data, generated_data))
        
        # 2. Advanced Risk Metrics
        metrics.update(self._evaluate_risk_metrics(real_data, generated_data, confidence_level))
        
        # 3. Time Series Properties
        metrics.update(self._evaluate_time_series_properties(real_data, generated_data))
        
        # 4. Market Microstructure
        metrics.update(self._evaluate_market_microstructure(real_data, generated_data))
        
        # 5. Regime Analysis
        metrics.update(self._evaluate_regime_changes(real_data, generated_data))
        
        # 6. Cross-Asset Analysis (if applicable)
        if real_data.ndim > 1 and real_data.shape[1] > 1:
            metrics.update(self._evaluate_cross_asset_properties(real_data, generated_data))
        
        # Calculate composite score
        metrics['composite_score'] = self._calculate_composite_score(metrics)
        
        return metrics
    
    def _evaluate_basic_statistics(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """Evaluate basic statistical properties."""
        metrics = {}
        
        # Basic moments
        for data, prefix in [(real_data, 'real_'), (generated_data, 'gen_')]:
            metrics[f'{prefix}mean'] = np.mean(data)
            metrics[f'{prefix}std'] = np.std(data)
            metrics[f'{prefix}skew'] = stats.skew(data)
            metrics[f'{prefix}kurtosis'] = stats.kurtosis(data)
        
        # Distribution comparison
        metrics['ks_statistic'] = stats.ks_2samp(real_data.flatten(), generated_data.flatten())[0]
        metrics['anderson_darling'] = self._anderson_darling_test(real_data, generated_data)
        
        return metrics
    
    def _evaluate_risk_metrics(self, 
                             real_data: np.ndarray, 
                             generated_data: np.ndarray,
                             confidence_level: float) -> Dict[str, float]:
        """Evaluate advanced risk metrics."""
        metrics = {}
        
        # Value at Risk (VaR)
        for data, prefix in [(real_data, 'real_'), (generated_data, 'gen_')]:
            metrics[f'{prefix}var_95'] = np.percentile(data, 5)
            metrics[f'{prefix}var_99'] = np.percentile(data, 1)
            
            # Expected Shortfall (CVaR)
            var_95 = metrics[f'{prefix}var_95']
            metrics[f'{prefix}cvar_95'] = np.mean(data[data <= var_95])
        
        # Tail risk metrics
        metrics.update(self._evaluate_tail_risk(real_data, generated_data))
        
        # Volatility clustering
        metrics.update(self._evaluate_volatility_clustering(real_data, generated_data))
        
        return metrics
    
    def _evaluate_time_series_properties(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """Evaluate time series properties."""
        metrics = {}
        
        # Autocorrelation
        for data, prefix in [(real_data, 'real_'), (generated_data, 'gen_')]:
            acf_real = acf(data, nlags=20)
            metrics[f'{prefix}acf'] = acf_real
            
            # Long memory (Hurst exponent)
            metrics[f'{prefix}hurst'] = self._calculate_hurst_exponent(data)
            
            # Nonlinearity
            metrics[f'{prefix}nonlinearity'] = self._test_nonlinearity(data)
        
        # Stationarity
        metrics['real_stationarity'] = self._test_stationarity(real_data)
        metrics['gen_stationarity'] = self._test_stationarity(generated_data)
        
        return metrics
    
    def _evaluate_market_microstructure(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate market microstructure properties.
        
        Args:
            real_data: Real financial time series
            generated_data: Generated financial time series
            
        Returns:
            Dictionary of market microstructure metrics
        """
        metrics = {}
        
        # Calculate microstructure metrics for both datasets
        for data, prefix in [(real_data, 'real_'), (generated_data, 'gen_')]:
            # Simulate bid-ask spread
            spread = self._simulate_bid_ask_spread(data)
            metrics[f'{prefix}spread'] = np.mean(spread)
            metrics[f'{prefix}spread_volatility'] = np.std(spread)
            
            # Price impact
            metrics[f'{prefix}price_impact'] = self._calculate_price_impact(data)
            
            # Market efficiency
            metrics[f'{prefix}market_efficiency'] = self._calculate_market_efficiency(data)
        
        # Calculate microstructure errors
        microstructure_metrics = [
            abs(metrics['real_spread'] - metrics['gen_spread']),
            abs(metrics['real_spread_volatility'] - metrics['gen_spread_volatility']),
            abs(metrics['real_price_impact'] - metrics['gen_price_impact']),
            abs(metrics['real_market_efficiency'] - metrics['gen_market_efficiency'])
        ]
        
        metrics['microstructure_error'] = np.mean(microstructure_metrics)
        
        return metrics
    
    def _evaluate_regime_changes(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate regime change properties.
        
        Args:
            real_data: Real financial time series
            generated_data: Generated financial time series
            
        Returns:
            Dictionary of regime change metrics
        """
        metrics = {}
        
        # Detect regimes
        real_regimes = self._detect_regimes(real_data)
        gen_regimes = self._detect_regimes(generated_data)
        
        # Regime statistics
        metrics['real_regime_count'] = len(real_regimes)
        metrics['gen_regime_count'] = len(gen_regimes)
        
        # Calculate regime characteristics
        for prefix, regimes in [('real_', real_regimes), ('gen_', gen_regimes)]:
            # Regime durations
            durations = [r['duration'] for r in regimes]
            metrics[f'{prefix}regime_duration_mean'] = np.mean(durations)
            metrics[f'{prefix}regime_duration_std'] = np.std(durations)
            
            # Regime volatilities
            volatilities = [r['volatility'] for r in regimes]
            metrics[f'{prefix}regime_volatility_mean'] = np.mean(volatilities)
            metrics[f'{prefix}regime_volatility_std'] = np.std(volatilities)
            
            # Regime trends
            trends = [r['trend'] for r in regimes]
            metrics[f'{prefix}regime_trend_mean'] = np.mean(trends)
            metrics[f'{prefix}regime_trend_std'] = np.std(trends)
        
        # Calculate regime errors
        regime_metrics = [
            abs(metrics['real_regime_count'] - metrics['gen_regime_count']),
            abs(metrics['real_regime_duration_mean'] - metrics['gen_regime_duration_mean']),
            abs(metrics['real_regime_volatility_mean'] - metrics['gen_regime_volatility_mean']),
            abs(metrics['real_regime_trend_mean'] - metrics['gen_regime_trend_mean'])
        ]
        
        metrics['regime_error'] = np.mean(regime_metrics)
        
        return metrics
    
    def _evaluate_cross_asset_properties(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """Evaluate cross-asset properties."""
        metrics = {}
        
        # Correlation structure
        real_corr = np.corrcoef(real_data.T)
        gen_corr = np.corrcoef(generated_data.T)
        
        metrics['correlation_error'] = np.mean(np.abs(real_corr - gen_corr))
        
        # Principal component analysis
        real_pca = self._perform_pca(real_data)
        gen_pca = self._perform_pca(generated_data)
        
        metrics['pca_error'] = np.mean(np.abs(real_pca['explained_variance_ratio'] - 
                                            gen_pca['explained_variance_ratio']))
        
        return metrics
    
    def _calculate_composite_score(self, metrics: Dict[str, float]) -> float:
        """Calculate comprehensive composite score."""
        # Define weights for different metric categories
        weights = {
            'basic_stats': 0.2,
            'risk_metrics': 0.3,
            'time_series': 0.2,
            'microstructure': 0.15,
            'regime': 0.1,
            'cross_asset': 0.05
        }
        
        # Calculate category scores
        category_scores = {
            'basic_stats': self._calculate_category_score(metrics, [
                'ks_statistic', 'anderson_darling'
            ]),
            'risk_metrics': self._calculate_category_score(metrics, [
                'var_95_error', 'cvar_95_error', 'tail_risk_error'
            ]),
            'time_series': self._calculate_category_score(metrics, [
                'acf_error', 'hurst_error', 'nonlinearity_error'
            ]),
            'microstructure': self._calculate_category_score(metrics, [
                'spread_error', 'price_impact_error', 'market_efficiency_error'
            ]),
            'regime': self._calculate_category_score(metrics, [
                'regime_count_error', 'regime_duration_error', 'regime_volatility_error'
            ]),
            'cross_asset': self._calculate_category_score(metrics, [
                'correlation_error', 'pca_error'
            ])
        }
        
        # Calculate weighted composite score
        composite_score = sum(weights[cat] * score 
                            for cat, score in category_scores.items())
        
        return composite_score
    
    def _calculate_category_score(self, metrics: Dict[str, float], 
                                metric_keys: List[str]) -> float:
        """Calculate score for a category of metrics."""
        scores = []
        for key in metric_keys:
            if key in metrics:
                # Normalize and invert error metrics (lower is better)
                score = 1.0 / (1.0 + metrics[key])
                scores.append(score)
        
        return np.mean(scores) if scores else 0.0
    
    # Helper methods for specific calculations
    def _anderson_darling_test(self, real_data: np.ndarray, 
                             generated_data: np.ndarray) -> float:
        """
        Perform Anderson-Darling test for distribution comparison.
        
        Args:
            real_data: Real data samples
            generated_data: Generated data samples
            
        Returns:
            Anderson-Darling test statistic
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        generated_data = generated_data.flatten()
        
        # Calculate empirical CDFs
        real_ecdf = stats.ecdf(real_data)
        gen_ecdf = stats.ecdf(generated_data)
        
        # Calculate Anderson-Darling statistic
        # Using a simplified version that compares the CDFs
        combined_data = np.sort(np.unique(np.concatenate([real_data, generated_data])))
        real_cdf = real_ecdf.cdf.evaluate(combined_data)
        gen_cdf = gen_ecdf.cdf.evaluate(combined_data)
        
        # Calculate the statistic
        n = len(combined_data)
        weights = 1.0 / (combined_data * (1 - combined_data))
        weights = np.clip(weights, 0, 1e10)  # Clip extreme values
        
        ad_stat = np.sum(weights * (real_cdf - gen_cdf) ** 2)
        
        return float(ad_stat)
    
    def _calculate_hurst_exponent(self, data: np.ndarray) -> float:
        """
        Calculate Hurst exponent for long memory detection.
        
        Args:
            data: Time series data
            
        Returns:
            Hurst exponent (H)
        """
        # Ensure data is 1D
        data = data.flatten()
        
        # Calculate returns if input is prices
        if np.mean(np.abs(data)) > 1:  # Simple heuristic to detect prices
            data = np.diff(data)
        
        # Calculate various lags
        lags = [2, 3, 4, 5, 6, 7, 8, 9, 10]
        tau = []
        lagged_var = []
        
        for lag in lags:
            # Calculate variance of lagged differences
            tau.append(lag)
            lagged_var.append(np.var(np.diff(data, lag)))
        
        # Linear fit to get Hurst exponent
        m = np.polyfit(np.log(tau), np.log(lagged_var), 1)
        hurst = m[0] / 2.0  # Hurst exponent is slope/2
        
        return float(hurst)
    
    def _test_nonlinearity(self, data: np.ndarray) -> float:
        """
        Test for nonlinearity in time series using BDS test.
        
        Args:
            data: Time series data
            
        Returns:
            Nonlinearity test statistic
        """
        # Ensure data is 1D
        data = data.flatten()
        
        # Calculate returns if input is prices
        if np.mean(np.abs(data)) > 1:  # Simple heuristic to detect prices
            data = np.diff(data)
        
        # Calculate squared returns
        squared_returns = data ** 2
        
        # Test for autocorrelation in squared returns
        lb_test = acorr_ljungbox(squared_returns, lags=[5, 10, 20], return_df=True)
        
        # Use the maximum test statistic as a measure of nonlinearity
        nonlinearity = np.max(lb_test['lb_stat'].values)
        
        return float(nonlinearity)
    
    def _test_stationarity(self, data: np.ndarray) -> float:
        """
        Test for stationarity using Augmented Dickey-Fuller test.
        
        Args:
            data: Time series data
            
        Returns:
            Stationarity test statistic
        """
        # Ensure data is 1D
        data = data.flatten()
        
        # Calculate returns if input is prices
        if np.mean(np.abs(data)) > 1:  # Simple heuristic to detect prices
            data = np.diff(data)
        
        # Perform ADF test
        try:
            adf_result = adfuller(data)
            # Return the test statistic
            return float(adf_result[0])
        except:
            # If ADF test fails, return a simple stationarity measure
            return float(np.std(np.diff(data)) / np.std(data))
    
    def _simulate_bid_ask_spread(self, data: np.ndarray) -> np.ndarray:
        """
        Simulate bid-ask spread for market microstructure analysis.
        
        Args:
            data: Price/return data
            
        Returns:
            Simulated bid-ask spreads
        """
        # Calculate volatility-based spread
        volatility = np.std(data)
        
        # Base spread is proportional to volatility
        base_spread = 0.1 * volatility
        
        # Add some noise to the spread
        noise = np.random.normal(0, 0.1 * base_spread, size=len(data))
        
        # Ensure spread is always positive
        spread = np.maximum(base_spread + noise, 0.001)
        
        return spread
    
    def _calculate_price_impact(self, data: np.ndarray) -> float:
        """
        Calculate price impact for market microstructure analysis.
        
        Args:
            data: Price/return data
            
        Returns:
            Price impact metric
        """
        # Calculate volume profile (simulated)
        volume = np.abs(data) * (1 + np.random.normal(0, 0.1, size=len(data)))
        
        # Calculate price changes
        price_changes = np.diff(data)
        
        # Calculate price impact as correlation between volume and price changes
        if len(price_changes) > 0:
            impact = np.corrcoef(volume[:-1], price_changes)[0, 1]
            return abs(impact) if not np.isnan(impact) else 0.0
        return 0.0
    
    def _calculate_market_efficiency(self, data: np.ndarray) -> float:
        """
        Calculate market efficiency metrics.
        
        Args:
            data: Price/return data
            
        Returns:
            Market efficiency score
        """
        # Calculate returns
        returns = np.diff(data)
        
        if len(returns) < 2:
            return 0.0
        
        # 1. Variance ratio test (Lo-MacKinlay)
        # Calculate variance ratios for different holding periods
        periods = [2, 4, 8]
        variance_ratios = []
        
        for period in periods:
            if len(returns) >= period:
                # Calculate k-period returns
                k_returns = np.array([np.sum(returns[i:i+period]) 
                                    for i in range(0, len(returns)-period+1, period)])
                
                # Calculate variance ratio
                var_ratio = (np.var(k_returns) / (period * np.var(returns[:len(k_returns)*period])))
                variance_ratios.append(abs(1 - var_ratio))
        
        # 2. Autocorrelation of returns
        acf_returns = acf(returns, nlags=5)
        autocorr = np.mean(np.abs(acf_returns[1:]))  # Exclude lag 0
        
        # 3. Calculate efficiency score
        # Combine variance ratios and autocorrelation
        efficiency_score = 1.0 - (0.7 * np.mean(variance_ratios) + 0.3 * autocorr)
        
        return max(0.0, min(1.0, efficiency_score))  # Normalize to [0, 1]
    
    def _detect_regimes(self, data: np.ndarray) -> List[Dict[str, float]]:
        """
        Detect regime changes in time series using volatility and trend analysis.
        
        Args:
            data: Price/return time series
            
        Returns:
            List of dictionaries containing regime information
        """
        if len(data) < 20:  # Need minimum data points for regime detection
            return [{
                'start': 0,
                'end': len(data),
                'duration': len(data),
                'volatility': np.std(data),
                'mean': np.mean(data),
                'trend': 0.0
            }]
        
        # Calculate rolling statistics
        window_size = min(20, len(data) // 5)  # Adaptive window size
        
        # Calculate returns for volatility
        returns = np.diff(data)
        returns = np.pad(returns, (1, 0), mode='edge')  # Pad to match original length
        
        # Calculate rolling volatility
        rolling_vol = np.zeros_like(data)
        for i in range(len(data)):
            start_idx = max(0, i - window_size + 1)
            rolling_vol[i] = np.std(returns[start_idx:i+1])
        
        # Calculate rolling mean
        rolling_mean = np.zeros_like(data)
        for i in range(len(data)):
            start_idx = max(0, i - window_size + 1)
            rolling_mean[i] = np.mean(data[start_idx:i+1])
        
        # Calculate trend using linear regression
        def calculate_trend(series):
            x = np.arange(len(series))
            slope, _ = np.polyfit(x, series, 1)
            return slope
        
        # Detect regime changes based on volatility and trend
        regimes = []
        current_regime = {
            'start': 0,
            'volatility': rolling_vol[0],
            'mean': rolling_mean[0],
            'trend': calculate_trend(data[:window_size])
        }
        
        # Parameters for regime detection
        vol_threshold = np.std(rolling_vol) * 1.5
        mean_threshold = np.std(rolling_mean) * 1.5
        trend_threshold = np.std(np.diff(rolling_mean)) * 1.5
        
        for i in range(1, len(data)):
            # Check for regime change
            vol_change = abs(rolling_vol[i] - current_regime['volatility'])
            mean_change = abs(rolling_mean[i] - current_regime['mean'])
            
            # Calculate trend for current window
            window_start = max(0, i - window_size)
            current_trend = calculate_trend(data[window_start:i+1])
            trend_change = abs(current_trend - current_regime['trend'])
            
            # Detect regime change if any metric exceeds threshold
            if (vol_change > vol_threshold or 
                mean_change > mean_threshold or 
                trend_change > trend_threshold):
                
                # End current regime
                current_regime['end'] = i
                current_regime['duration'] = i - current_regime['start']
                regimes.append(current_regime)
                
                # Start new regime
                current_regime = {
                    'start': i,
                    'volatility': rolling_vol[i],
                    'mean': rolling_mean[i],
                    'trend': current_trend
                }
        
        # Add final regime
        current_regime['end'] = len(data)
        current_regime['duration'] = len(data) - current_regime['start']
        regimes.append(current_regime)
        
        # Filter out very short regimes (less than window_size)
        regimes = [r for r in regimes if r['duration'] >= window_size]
        
        # If no regimes detected, return single regime
        if not regimes:
            return [{
                'start': 0,
                'end': len(data),
                'duration': len(data),
                'volatility': np.std(data),
                'mean': np.mean(data),
                'trend': calculate_trend(data)
            }]
        
        return regimes
    
    def _perform_pca(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Perform Principal Component Analysis on the data.
        
        Args:
            data: Input data matrix (samples x features)
            
        Returns:
            Dictionary containing PCA results
        """
        # Ensure data is 2D
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        # Initialize PCA
        n_components = min(data.shape[1], 5)  # Use at most 5 components
        pca = PCA(n_components=n_components)
        
        # Fit and transform data
        pca_result = pca.fit_transform(data)
        
        return {
            'components': pca.components_,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'singular_values': pca.singular_values_,
            'transformed_data': pca_result
        }
    
    def create_visual_comparison(self, real_data: np.ndarray, generated_data: np.ndarray, 
                               plot_type: str = "histogram", save_path: Optional[str] = None) -> plt.Figure:
        """
        Create visual comparison between real and generated data.
        
        Args:
            real_data (np.ndarray): Real data samples
            generated_data (np.ndarray): Generated data samples
            plot_type (str): Type of plot ("histogram", "qq", "acf", "distribution")
            save_path (str, optional): Path to save the plot
            
        Returns:
            plt.Figure: Figure object for visualization
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        generated_data = generated_data.flatten()
        
        fig = plt.figure(figsize=(12, 8))
        
        if plot_type == "histogram":
            # Histogram comparison
            plt.hist(real_data, bins=50, alpha=0.5, label='Real Data', density=True)
            plt.hist(generated_data, bins=50, alpha=0.5, label='Generated Data', density=True)
            plt.xlabel('Value')
            plt.ylabel('Density')
            plt.title('Distribution Comparison: Real vs Generated Data')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
        elif plot_type == "qq":
            # Q-Q plot
            plt.subplot(1, 2, 1)
            stats.probplot(real_data, dist="norm", plot=plt)
            plt.title('Q-Q Plot: Real Data vs Normal')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            stats.probplot(generated_data, dist="norm", plot=plt)
            plt.title('Q-Q Plot: Generated Data vs Normal')
            plt.grid(True, alpha=0.3)
            
        elif plot_type == "acf":
            # Autocorrelation function plots
            plt.subplot(2, 2, 1)
            plot_acf(real_data, lags=20, alpha=0.05, title='ACF: Real Data')
            
            plt.subplot(2, 2, 2)
            plot_acf(generated_data, lags=20, alpha=0.05, title='ACF: Generated Data')
            
            plt.subplot(2, 2, 3)
            plot_acf(np.abs(real_data), lags=20, alpha=0.05, title='ACF of |Returns|: Real Data')
            
            plt.subplot(2, 2, 4)
            plot_acf(np.abs(generated_data), lags=20, alpha=0.05, title='ACF of |Returns|: Generated Data')
            
        elif plot_type == "distribution":
            # KDE distribution comparison
            kde_real = KernelDensity(bandwidth=0.1).fit(real_data.reshape(-1, 1))
            kde_gen = KernelDensity(bandwidth=0.1).fit(generated_data.reshape(-1, 1))
            
            x_plot = np.linspace(min(real_data.min(), generated_data.min()), 
                               max(real_data.max(), generated_data.max()), 1000).reshape(-1, 1)
            
            log_dens_real = kde_real.score_samples(x_plot)
            log_dens_gen = kde_gen.score_samples(x_plot)
            
            plt.plot(x_plot, np.exp(log_dens_real), label='Real Data', linewidth=2)
            plt.plot(x_plot, np.exp(log_dens_gen), label='Generated Data', linewidth=2)
            plt.xlabel('Value')
            plt.ylabel('Density')
            plt.title('KDE Distribution Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
        else:
            logger.warning(f"Unknown plot type: {plot_type}")
            plt.title(f"Unknown plot type: {plot_type}")
        
        plt.tight_layout()
        
        # Save figure if path provided
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Plot saved to {save_path}")
        
        return fig
    
    def evaluate_qgan_model(self, real_data: np.ndarray, generated_data: np.ndarray, 
                          save_plots: bool = True) -> Dict[str, Any]:
        """
        Comprehensive evaluation of a qGAN model's output.
        
        Args:
            real_data (np.ndarray): Real financial time series
            generated_data (np.ndarray): Generated financial time series
            save_plots (bool): Whether to save evaluation plots
            
        Returns:
            Dict[str, Any]: Comprehensive evaluation metrics
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        generated_data = generated_data.flatten()
        
        # Create timestamp for file naming
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Calculate distribution distances
        kl_div = self.calculate_kl_divergence(real_data, generated_data)
        js_div = self.calculate_js_divergence(real_data, generated_data)
        wass_dist = self.calculate_wasserstein_distance(real_data, generated_data)
        
        # Evaluate financial properties
        fin_metrics = self.evaluate_financial_properties(real_data, generated_data)
        
        # Create and save visualizations
        if save_plots:
            plot_types = ["histogram", "qq", "acf", "distribution"]
            for plot_type in plot_types:
                save_path = os.path.join(self.output_dir, f'qgan_eval_{plot_type}_{timestamp}.png')
                self.create_visual_comparison(real_data, generated_data, plot_type, save_path)
        
        # Combine all metrics
        all_metrics = {
            "kl_divergence": kl_div,
            "js_divergence": js_div,
            "wasserstein_distance": wass_dist,
            **fin_metrics
        }
        
        # Save metrics to file
        metrics_df = pd.DataFrame([all_metrics])
        metrics_path = os.path.join(self.output_dir, f'qgan_eval_metrics_{timestamp}.csv')
        metrics_df.to_csv(metrics_path, index=False)
        logger.info(f"Evaluation metrics saved to {metrics_path}")
        
        return all_metrics
    
    def compare_with_classical_models(self, real_data: np.ndarray, qgan_data: np.ndarray, 
                                    classical_data_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Compare qGAN with classical models.
        
        Args:
            real_data (np.ndarray): Real financial time series
            qgan_data (np.ndarray): Generated data from qGAN
            classical_data_dict (Dict[str, np.ndarray]): Dictionary of data from classical models
            
        Returns:
            Dict[str, Any]: Comparison metrics
        """
        # Flatten data if needed
        real_data = real_data.flatten()
        qgan_data = qgan_data.flatten()
        
        # Create timestamp for file naming
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize results dictionary
        comparison = {
            "kl_divergence": {},
            "js_divergence": {},
            "wasserstein_distance": {},
            "composite_score": {}
        }
        
        # Evaluate qGAN
        qgan_kl = self.calculate_kl_divergence(real_data, qgan_data)
        qgan_js = self.calculate_js_divergence(real_data, qgan_data)
        qgan_wass = self.calculate_wasserstein_distance(real_data, qgan_data)
        qgan_fin = self.evaluate_financial_properties(real_data, qgan_data)
        
        comparison["kl_divergence"]["qGAN"] = qgan_kl
        comparison["js_divergence"]["qGAN"] = qgan_js
        comparison["wasserstein_distance"]["qGAN"] = qgan_wass
        comparison["composite_score"]["qGAN"] = qgan_fin["composite_score"]
        
        # Evaluate classical models
        for model_name, model_data in classical_data_dict.items():
            model_data = model_data.flatten()
            
            model_kl = self.calculate_kl_divergence(real_data, model_data)
            model_js = self.calculate_js_divergence(real_data, model_data)
            model_wass = self.calculate_wasserstein_distance(real_data, model_data)
            model_fin = self.evaluate_financial_properties(real_data, model_data)
            
            comparison["kl_divergence"][model_name] = model_kl
            comparison["js_divergence"][model_name] = model_js
            comparison["wasserstein_distance"][model_name] = model_wass
            comparison["composite_score"][model_name] = model_fin["composite_score"]
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot KL Divergence
        models = ["qGAN"] + list(classical_data_dict.keys())
        kl_values = [comparison["kl_divergence"][m] for m in models]
        axes[0, 0].bar(models, kl_values)
        axes[0, 0].set_title('KL Divergence (lower is better)')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot JS Divergence
        js_values = [comparison["js_divergence"][m] for m in models]
        axes[0, 1].bar(models, js_values)
        axes[0, 1].set_title('JS Divergence (lower is better)')
        axes[0, 1].set_ylabel('Value')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot Wasserstein Distance
        wass_values = [comparison["wasserstein_distance"][m] for m in models]
        axes[1, 0].bar(models, wass_values)
        axes[1, 0].set_title('Wasserstein Distance (lower is better)')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot Composite Score
        score_values = [comparison["composite_score"][m] for m in models]
        axes[1, 1].bar(models, score_values)
        axes[1, 1].set_title('Composite Score (higher is better)')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save comparison plot
        plot_path = os.path.join(self.output_dir, f'model_comparison_{timestamp}.png')
        plt.savefig(plot_path)
        plt.close()
        logger.info(f"Comparison plot saved to {plot_path}")
        
        # Save comparison metrics to file
        comparison_df = pd.DataFrame(comparison)
        metrics_path = os.path.join(self.output_dir, f'model_comparison_metrics_{timestamp}.csv')
        comparison_df.to_csv(metrics_path)
        logger.info(f"Comparison metrics saved to {metrics_path}")
        
        return comparison

    def _evaluate_tail_risk(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate tail risk properties of the data.
        
        Args:
            real_data: Real financial time series
            generated_data: Generated financial time series
            
        Returns:
            Dictionary of tail risk metrics
        """
        metrics = {}
        
        # Calculate tail indices for different thresholds
        thresholds = [0.01, 0.05, 0.1]  # 1%, 5%, 10% tails
        
        for threshold in thresholds:
            # Left tail (negative returns)
            real_left_tail = np.percentile(real_data, threshold * 100)
            gen_left_tail = np.percentile(generated_data, threshold * 100)
            
            # Right tail (positive returns)
            real_right_tail = np.percentile(real_data, (1 - threshold) * 100)
            gen_right_tail = np.percentile(generated_data, (1 - threshold) * 100)
            
            # Calculate tail risk metrics
            metrics[f'tail_risk_left_{threshold}'] = abs(real_left_tail - gen_left_tail)
            metrics[f'tail_risk_right_{threshold}'] = abs(real_right_tail - gen_right_tail)
            
            # Calculate tail ratio (ratio of extreme returns)
            real_tail_ratio = abs(real_right_tail / real_left_tail) if real_left_tail != 0 else float('inf')
            gen_tail_ratio = abs(gen_right_tail / gen_left_tail) if gen_left_tail != 0 else float('inf')
            metrics[f'tail_ratio_{threshold}'] = abs(real_tail_ratio - gen_tail_ratio)
        
        # Calculate overall tail risk error
        tail_metrics = [v for k, v in metrics.items() if k.startswith('tail_risk_')]
        metrics['tail_risk_error'] = np.mean(tail_metrics) if tail_metrics else 0.0
        
        return metrics
    
    def _evaluate_volatility_clustering(self, real_data: np.ndarray, generated_data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate volatility clustering properties.
        
        Args:
            real_data: Real financial time series
            generated_data: Generated financial time series
            
        Returns:
            Dictionary of volatility clustering metrics
        """
        metrics = {}
        
        # Calculate absolute returns
        real_abs_returns = np.abs(real_data)
        gen_abs_returns = np.abs(generated_data)
        
        # Calculate volatility clustering metrics
        for data, prefix in [(real_abs_returns, 'real_'), (gen_abs_returns, 'gen_')]:
            # Autocorrelation of absolute returns (volatility clustering)
            acf_vol = acf(data, nlags=20)
            metrics[f'{prefix}vol_acf'] = acf_vol
            
            # Volatility persistence (using ARCH effect)
            metrics[f'{prefix}vol_persistence'] = np.mean(acf_vol[1:])  # Exclude lag 0
            
            # Volatility of volatility
            metrics[f'{prefix}vol_of_vol'] = np.std(data)
        
        # Calculate volatility clustering error
        vol_metrics = [
            abs(metrics['real_vol_persistence'] - metrics['gen_vol_persistence']),
            abs(metrics['real_vol_of_vol'] - metrics['gen_vol_of_vol'])
        ]
        metrics['volatility_clustering_error'] = np.mean(vol_metrics)
        
        # Calculate ARCH effect
        try:
            # Fit ARCH model to both datasets
            real_arch = arch_model(real_data, vol='ARCH', p=1).fit(disp='off')
            gen_arch = arch_model(generated_data, vol='ARCH', p=1).fit(disp='off')
            
            # Compare ARCH parameters
            metrics['arch_parameter_error'] = abs(
                real_arch.params['alpha[1]'] - gen_arch.params['alpha[1]']
            )
        except:
            # If ARCH fitting fails, use a simpler metric
            metrics['arch_parameter_error'] = abs(
                np.mean(real_abs_returns ** 2) - np.mean(gen_abs_returns ** 2)
            )
        
        return metrics


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create synthetic data for testing
    np.random.seed(42)
    real_data = np.random.normal(0, 1, size=1000)
    gen_data = np.random.normal(0.1, 1.1, size=1000)
    
    # Create classical model data for comparison
    classical_models = {
        "GARCH": np.random.normal(0.05, 0.9, size=1000),
        "Classical GAN": np.random.normal(-0.05, 1.05, size=1000)
    }
    
    # Initialize evaluator
    evaluator = QGANEvaluator(output_dir='./test_output')
    
    # Test individual evaluation functions
    kl_div = evaluator.calculate_kl_divergence(real_data, gen_data)
    wass_dist = evaluator.calculate_wasserstein_distance(real_data, gen_data)
    fin_metrics = evaluator.evaluate_financial_properties(real_data, gen_data)
    
    print(f"KL Divergence: {kl_div}")
    print(f"Wasserstein Distance: {wass_dist}")
    print(f"Financial Metrics:")
    for key, value in fin_metrics.items():
        print(f"  {key}: {value}")
    
    # Test comprehensive evaluation
    all_metrics = evaluator.evaluate_qgan_model(real_data, gen_data, save_plots=True)
    
    # Test comparison with classical models
    comparison = evaluator.compare_with_classical_models(real_data, gen_data, classical_models)