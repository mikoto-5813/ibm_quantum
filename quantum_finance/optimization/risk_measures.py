"""
Advanced Risk Measures for Portfolio Optimization

This module provides implementations of various risk measures beyond
standard deviation, including tail risk measures and drawdown metrics.
"""

import numpy as np
import pandas as pd
from typing import Dict, Union, Optional, Tuple
from scipy import stats


class RiskMeasures:
    """Calculate various risk measures for portfolio optimization"""
    
    @staticmethod
    def calculate_var(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR)
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level (e.g., 0.95 for 95% VaR)
            
        Returns:
            VaR value (negative number representing loss)
        """
        return np.percentile(returns, (1 - confidence_level) * 100)
    
    @staticmethod
    def calculate_cvar(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """
        Calculate Conditional Value at Risk (CVaR) / Expected Shortfall
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level
            
        Returns:
            CVaR value (average of returns below VaR)
        """
        var = RiskMeasures.calculate_var(returns, confidence_level)
        return returns[returns <= var].mean()
    
    @staticmethod
    def calculate_maximum_drawdown(returns: np.ndarray) -> Tuple[float, int, int]:
        """
        Calculate maximum drawdown and the peak/trough indices
        
        Args:
            returns: Array of returns
            
        Returns:
            Tuple of (max_drawdown, peak_idx, trough_idx)
        """
        cumulative_returns = (1 + returns).cumprod()
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        
        max_drawdown = drawdown.min()
        trough_idx = drawdown.argmin()
        peak_idx = running_max[:trough_idx+1].argmax()
        
        return max_drawdown, peak_idx, trough_idx
    
    @staticmethod
    def calculate_calmar_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
        """
        Calculate Calmar Ratio (annual return / max drawdown)
        
        Args:
            returns: Array of returns
            periods_per_year: Number of periods in a year (252 for daily)
            
        Returns:
            Calmar ratio
        """
        annual_return = returns.mean() * periods_per_year
        max_dd, _, _ = RiskMeasures.calculate_maximum_drawdown(returns)
        
        if max_dd == 0:
            return np.inf
        
        return annual_return / abs(max_dd)
    
    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray, 
                               target_return: float = 0,
                               periods_per_year: int = 252) -> float:
        """
        Calculate Sortino Ratio (uses downside deviation instead of total volatility)
        
        Args:
            returns: Array of returns
            target_return: Minimum acceptable return (MAR)
            periods_per_year: Number of periods in a year
            
        Returns:
            Sortino ratio
        """
        excess_returns = returns - target_return
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0:
            return np.inf
            
        downside_deviation = np.sqrt(np.mean(downside_returns**2)) * np.sqrt(periods_per_year)
        annual_return = returns.mean() * periods_per_year
        
        if downside_deviation == 0:
            return np.inf
            
        return (annual_return - target_return * periods_per_year) / downside_deviation
    
    @staticmethod
    def calculate_omega_ratio(returns: np.ndarray, threshold: float = 0) -> float:
        """
        Calculate Omega Ratio (probability weighted ratio of gains to losses)
        
        Args:
            returns: Array of returns
            threshold: Threshold return
            
        Returns:
            Omega ratio
        """
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]
        
        if losses.sum() == 0:
            return np.inf
            
        return gains.sum() / losses.sum()
    
    @staticmethod
    def calculate_tail_ratio(returns: np.ndarray, percentile: float = 5) -> float:
        """
        Calculate Tail Ratio (ratio of right tail to left tail)
        
        Args:
            returns: Array of returns
            percentile: Percentile for tail definition
            
        Returns:
            Tail ratio
        """
        right_tail = np.percentile(returns, 100 - percentile)
        left_tail = abs(np.percentile(returns, percentile))
        
        if left_tail == 0:
            return np.inf
            
        return right_tail / left_tail
    
    @staticmethod
    def calculate_information_ratio(returns: np.ndarray, 
                                   benchmark_returns: np.ndarray,
                                   periods_per_year: int = 252) -> float:
        """
        Calculate Information Ratio (risk-adjusted active return)
        
        Args:
            returns: Portfolio returns
            benchmark_returns: Benchmark returns
            periods_per_year: Number of periods in a year
            
        Returns:
            Information ratio
        """
        active_returns = returns - benchmark_returns
        tracking_error = active_returns.std() * np.sqrt(periods_per_year)
        
        if tracking_error == 0:
            return np.inf
            
        annual_active_return = active_returns.mean() * periods_per_year
        return annual_active_return / tracking_error
    
    @staticmethod
    def calculate_downside_beta(returns: np.ndarray, 
                               market_returns: np.ndarray,
                               threshold: float = 0) -> float:
        """
        Calculate Downside Beta (beta calculated only on down markets)
        
        Args:
            returns: Portfolio returns
            market_returns: Market returns
            threshold: Threshold for defining down market
            
        Returns:
            Downside beta
        """
        down_market = market_returns < threshold
        
        if down_market.sum() < 2:
            return np.nan
            
        down_returns = returns[down_market]
        down_market_returns = market_returns[down_market]
        
        covariance = np.cov(down_returns, down_market_returns)[0, 1]
        market_variance = np.var(down_market_returns)
        
        if market_variance == 0:
            return np.nan
            
        return covariance / market_variance
    
    @staticmethod
    def calculate_all_risk_metrics(returns: np.ndarray,
                                  benchmark_returns: Optional[np.ndarray] = None,
                                  risk_free_rate: float = 0.02,
                                  periods_per_year: int = 252) -> Dict[str, float]:
        """
        Calculate all risk metrics
        
        Args:
            returns: Portfolio returns
            benchmark_returns: Benchmark returns (optional)
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods in a year
            
        Returns:
            Dictionary of all risk metrics
        """
        metrics = {}
        
        # Basic statistics
        metrics['mean_return'] = returns.mean()
        metrics['volatility'] = returns.std()
        metrics['skewness'] = stats.skew(returns)
        metrics['kurtosis'] = stats.kurtosis(returns)
        
        # Risk measures
        metrics['var_95'] = RiskMeasures.calculate_var(returns, 0.95)
        metrics['cvar_95'] = RiskMeasures.calculate_cvar(returns, 0.95)
        metrics['var_99'] = RiskMeasures.calculate_var(returns, 0.99)
        metrics['cvar_99'] = RiskMeasures.calculate_cvar(returns, 0.99)
        
        # Drawdown
        max_dd, peak_idx, trough_idx = RiskMeasures.calculate_maximum_drawdown(returns)
        metrics['max_drawdown'] = max_dd
        metrics['max_drawdown_duration'] = trough_idx - peak_idx
        
        # Risk-adjusted returns
        annual_return = returns.mean() * periods_per_year
        annual_vol = returns.std() * np.sqrt(periods_per_year)
        metrics['sharpe_ratio'] = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0
        metrics['calmar_ratio'] = RiskMeasures.calculate_calmar_ratio(returns, periods_per_year)
        metrics['sortino_ratio'] = RiskMeasures.calculate_sortino_ratio(
            returns, risk_free_rate/periods_per_year, periods_per_year
        )
        metrics['omega_ratio'] = RiskMeasures.calculate_omega_ratio(returns)
        
        # Tail measures
        metrics['tail_ratio'] = RiskMeasures.calculate_tail_ratio(returns)
        
        # Relative measures (if benchmark provided)
        if benchmark_returns is not None:
            metrics['information_ratio'] = RiskMeasures.calculate_information_ratio(
                returns, benchmark_returns, periods_per_year
            )
            metrics['downside_beta'] = RiskMeasures.calculate_downside_beta(
                returns, benchmark_returns
            )
            
            # Tracking error
            tracking_error = (returns - benchmark_returns).std() * np.sqrt(periods_per_year)
            metrics['tracking_error'] = tracking_error
            
            # Beta
            covariance = np.cov(returns, benchmark_returns)[0, 1]
            market_variance = np.var(benchmark_returns)
            metrics['beta'] = covariance / market_variance if market_variance > 0 else 0
            
            # Alpha (Jensen's alpha)
            metrics['alpha'] = annual_return - (risk_free_rate + metrics['beta'] * 
                                               (benchmark_returns.mean() * periods_per_year - risk_free_rate))
        
        return metrics


class PortfolioRiskCalculator:
    """Calculate portfolio-level risk metrics"""
    
    def __init__(self, returns_data: pd.DataFrame, weights: np.ndarray):
        """
        Initialize calculator
        
        Args:
            returns_data: DataFrame of asset returns (assets as columns)
            weights: Portfolio weights
        """
        self.returns_data = returns_data
        self.weights = weights
        self.portfolio_returns = self._calculate_portfolio_returns()
        
    def _calculate_portfolio_returns(self) -> np.ndarray:
        """Calculate portfolio returns from asset returns and weights"""
        return self.returns_data.values @ self.weights
    
    def calculate_portfolio_risk_metrics(self, 
                                       benchmark_returns: Optional[np.ndarray] = None,
                                       risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Calculate all risk metrics for the portfolio
        
        Args:
            benchmark_returns: Benchmark returns
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary of risk metrics
        """
        return RiskMeasures.calculate_all_risk_metrics(
            self.portfolio_returns,
            benchmark_returns,
            risk_free_rate,
            periods_per_year=252  # Assuming daily returns
        )
    
    def calculate_contribution_to_risk(self) -> np.ndarray:
        """
        Calculate each asset's contribution to portfolio risk
        
        Returns:
            Array of risk contributions
        """
        cov_matrix = self.returns_data.cov().values
        portfolio_variance = self.weights @ cov_matrix @ self.weights
        marginal_contributions = cov_matrix @ self.weights
        contributions = self.weights * marginal_contributions / portfolio_variance
        
        return contributions
    
    def calculate_diversification_ratio(self) -> float:
        """
        Calculate diversification ratio (weighted avg volatility / portfolio volatility)
        
        Returns:
            Diversification ratio
        """
        individual_vols = self.returns_data.std().values
        weighted_avg_vol = np.sum(self.weights * individual_vols)
        portfolio_vol = np.sqrt(self.weights @ self.returns_data.cov().values @ self.weights)
        
        return weighted_avg_vol / portfolio_vol if portfolio_vol > 0 else 1.0