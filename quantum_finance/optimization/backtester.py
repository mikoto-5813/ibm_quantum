"""
Portfolio Backtesting Framework

This module provides comprehensive backtesting capabilities for
portfolio optimization strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Callable
from datetime import datetime
import logging
from .risk_measures import RiskMeasures, PortfolioRiskCalculator

logger = logging.getLogger(__name__)


class PortfolioBacktester:
    """Backtest portfolio strategies with realistic constraints"""
    
    def __init__(self, 
                 price_data: pd.DataFrame,
                 initial_capital: float = 1000000,
                 transaction_cost_rate: float = 0.001,
                 slippage_rate: float = 0.0005,
                 rebalance_frequency: str = 'monthly'):
        """
        Initialize backtester
        
        Args:
            price_data: DataFrame with asset prices
            initial_capital: Starting capital
            transaction_cost_rate: Transaction cost as fraction of trade value
            slippage_rate: Slippage as fraction of trade value
            rebalance_frequency: How often to rebalance ('daily', 'weekly', 'monthly', 'quarterly')
        """
        self.price_data = price_data
        self.initial_capital = initial_capital
        self.transaction_cost_rate = transaction_cost_rate
        self.slippage_rate = slippage_rate
        self.rebalance_frequency = rebalance_frequency
        
        # Calculate returns
        self.returns = price_data.pct_change().dropna()
        
        # Set rebalance dates
        self.rebalance_dates = self._get_rebalance_dates()
        
    def _get_rebalance_dates(self) -> List[pd.Timestamp]:
        """Get rebalancing dates based on frequency"""
        if self.rebalance_frequency == 'daily':
            return list(self.price_data.index[1:])  # Skip first day
        elif self.rebalance_frequency == 'weekly':
            return list(self.price_data.resample('W').last().index[1:])
        elif self.rebalance_frequency == 'monthly':
            return list(self.price_data.resample('M').last().index[1:])
        elif self.rebalance_frequency == 'quarterly':
            return list(self.price_data.resample('Q').last().index[1:])
        else:
            raise ValueError(f"Unknown rebalance frequency: {self.rebalance_frequency}")
    
    def backtest_strategy(self,
                         weight_function: Callable,
                         lookback_window: int = 252,
                         min_history: int = 30,
                         **kwargs) -> Dict:
        """
        Backtest a portfolio strategy
        
        Args:
            weight_function: Function that returns portfolio weights given historical data
            lookback_window: Number of periods to use for weight calculation
            min_history: Minimum history required before starting
            **kwargs: Additional arguments for weight_function
            
        Returns:
            Dictionary with backtest results
        """
        # Initialize tracking variables
        portfolio_values = [self.initial_capital]
        portfolio_returns = []
        weights_history = []
        turnover_history = []
        transaction_costs = []
        
        # Current holdings
        current_weights = None
        current_value = self.initial_capital
        
        # Start date (need minimum history)
        start_idx = max(min_history, lookback_window)
        start_date = self.price_data.index[start_idx]
        
        # Track dates
        dates = [start_date]
        
        logger.info(f"Starting backtest from {start_date}")
        
        for date in self.price_data.index[start_idx + 1:]:
            # Get previous weights (before any rebalancing)
            prev_weights = current_weights
            
            # Check if we need to rebalance
            if date in self.rebalance_dates:
                # Get historical data for optimization
                hist_end_idx = self.price_data.index.get_loc(date) - 1
                hist_start_idx = hist_end_idx - lookback_window
                historical_prices = self.price_data.iloc[hist_start_idx:hist_end_idx + 1]
                
                # Calculate new target weights
                try:
                    target_weights = weight_function(historical_prices, **kwargs)
                    target_weights = np.array(target_weights).flatten()
                    
                    # Ensure weights sum to 1
                    if np.abs(target_weights.sum() - 1.0) > 1e-6:
                        target_weights = target_weights / target_weights.sum()
                        
                except Exception as e:
                    logger.warning(f"Weight calculation failed on {date}: {e}")
                    target_weights = prev_weights if prev_weights is not None else np.zeros(len(self.price_data.columns))
                
                # Calculate turnover and transaction costs
                if prev_weights is not None:
                    # Adjust previous weights for price changes
                    price_changes = self.price_data.loc[date] / self.price_data.iloc[hist_end_idx]
                    adjusted_weights = prev_weights * price_changes
                    adjusted_weights = adjusted_weights / adjusted_weights.sum()
                    
                    # Calculate turnover
                    turnover = np.abs(target_weights - adjusted_weights).sum()
                    
                    # Calculate transaction costs (including slippage)
                    trade_cost = turnover * (self.transaction_cost_rate + self.slippage_rate) * current_value
                    
                    # Update current value
                    current_value -= trade_cost
                else:
                    turnover = 1.0  # Initial allocation
                    trade_cost = current_value * (self.transaction_cost_rate + self.slippage_rate)
                    current_value -= trade_cost
                    
                turnover_history.append(turnover)
                transaction_costs.append(trade_cost)
                
                # Update current weights
                current_weights = target_weights
                weights_history.append(target_weights.copy())
            else:
                # No rebalancing
                if prev_weights is not None:
                    # Adjust weights for price changes
                    price_idx = self.price_data.index.get_loc(date)
                    prev_idx = price_idx - 1
                    price_changes = self.price_data.iloc[price_idx] / self.price_data.iloc[prev_idx]
                    current_weights = prev_weights * price_changes
                    current_weights = current_weights / current_weights.sum()
                    
            # Calculate portfolio return for this period
            if current_weights is not None:
                period_returns = self.returns.loc[date].values
                portfolio_return = np.dot(current_weights, period_returns)
                current_value *= (1 + portfolio_return)
            else:
                portfolio_return = 0
                
            portfolio_returns.append(portfolio_return)
            portfolio_values.append(current_value)
            dates.append(date)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'date': dates,
            'value': portfolio_values,
            'returns': [0] + portfolio_returns  # First return is 0
        }).set_index('date')
        
        # Calculate performance metrics
        portfolio_returns_array = np.array(portfolio_returns)
        risk_measures = RiskMeasures.calculate_all_risk_metrics(
            portfolio_returns_array,
            periods_per_year=252
        )
        
        # Additional metrics
        total_return = (current_value - self.initial_capital) / self.initial_capital
        cagr = (current_value / self.initial_capital) ** (252 / len(portfolio_returns)) - 1
        
        # Turnover statistics
        avg_turnover = np.mean(turnover_history) if turnover_history else 0
        total_costs = sum(transaction_costs)
        
        return {
            'results_df': results_df,
            'weights_history': weights_history,
            'final_value': current_value,
            'total_return': total_return,
            'cagr': cagr,
            'risk_metrics': risk_measures,
            'turnover': {
                'average': avg_turnover,
                'total': sum(turnover_history),
                'history': turnover_history
            },
            'transaction_costs': {
                'total': total_costs,
                'percentage': total_costs / self.initial_capital,
                'history': transaction_costs
            },
            'rebalance_dates': [d for d in self.rebalance_dates if d >= start_date]
        }
    
    def compare_strategies(self,
                          strategies: Dict[str, Callable],
                          lookback_window: int = 252,
                          **kwargs) -> pd.DataFrame:
        """
        Compare multiple portfolio strategies
        
        Args:
            strategies: Dictionary of strategy names and weight functions
            lookback_window: Lookback period for all strategies
            **kwargs: Additional arguments for weight functions
            
        Returns:
            DataFrame comparing strategy performance
        """
        results = {}
        
        for name, weight_function in strategies.items():
            logger.info(f"Backtesting strategy: {name}")
            
            backtest_results = self.backtest_strategy(
                weight_function,
                lookback_window,
                **kwargs
            )
            
            results[name] = {
                'Total Return': backtest_results['total_return'],
                'CAGR': backtest_results['cagr'],
                'Sharpe Ratio': backtest_results['risk_metrics']['sharpe_ratio'],
                'Max Drawdown': backtest_results['risk_metrics']['max_drawdown'],
                'Volatility': backtest_results['risk_metrics']['volatility'] * np.sqrt(252),
                'VaR 95%': backtest_results['risk_metrics']['var_95'],
                'CVaR 95%': backtest_results['risk_metrics']['cvar_95'],
                'Calmar Ratio': backtest_results['risk_metrics']['calmar_ratio'],
                'Sortino Ratio': backtest_results['risk_metrics']['sortino_ratio'],
                'Avg Turnover': backtest_results['turnover']['average'],
                'Transaction Costs': backtest_results['transaction_costs']['percentage'],
                'Final Value': backtest_results['final_value']
            }
        
        comparison_df = pd.DataFrame(results).T
        comparison_df = comparison_df.round(4)
        
        return comparison_df
    
    def analyze_performance_attribution(self,
                                      backtest_results: Dict,
                                      benchmark_returns: Optional[pd.Series] = None) -> Dict:
        """
        Analyze sources of portfolio performance
        
        Args:
            backtest_results: Results from backtest_strategy
            benchmark_returns: Benchmark returns for comparison
            
        Returns:
            Dictionary with attribution analysis
        """
        portfolio_returns = backtest_results['results_df']['returns'].iloc[1:]  # Skip first 0
        weights_history = backtest_results['weights_history']
        
        # Asset contribution to returns
        asset_contributions = []
        for i, date in enumerate(portfolio_returns.index):
            if i < len(weights_history):
                weights = weights_history[i]
                period_returns = self.returns.loc[date].values
                contributions = weights * period_returns
                asset_contributions.append(contributions)
        
        asset_contributions = np.array(asset_contributions)
        avg_contributions = np.mean(asset_contributions, axis=0)
        
        attribution = {
            'asset_contributions': {
                asset: contrib for asset, contrib in 
                zip(self.price_data.columns, avg_contributions)
            },
            'total_asset_contribution': avg_contributions.sum()
        }
        
        # Sector attribution if available
        if hasattr(self, 'sector_mapping'):
            sector_contributions = {}
            for sector in set(self.sector_mapping.values()):
                sector_assets = [
                    i for i, asset in enumerate(self.price_data.columns)
                    if self.sector_mapping.get(asset) == sector
                ]
                sector_contributions[sector] = avg_contributions[sector_assets].sum()
            
            attribution['sector_contributions'] = sector_contributions
        
        # Active return attribution if benchmark provided
        if benchmark_returns is not None:
            # Align dates
            common_dates = portfolio_returns.index.intersection(benchmark_returns.index)
            active_returns = portfolio_returns.loc[common_dates] - benchmark_returns.loc[common_dates]
            
            attribution['active_return'] = {
                'total': active_returns.mean() * 252,
                'tracking_error': active_returns.std() * np.sqrt(252),
                'information_ratio': (active_returns.mean() * 252) / (active_returns.std() * np.sqrt(252))
            }
        
        return attribution
    
    def run_monte_carlo_analysis(self,
                               weight_function: Callable,
                               n_simulations: int = 1000,
                               confidence_levels: List[float] = [0.05, 0.25, 0.5, 0.75, 0.95],
                               **kwargs) -> Dict:
        """
        Run Monte Carlo analysis on portfolio strategy
        
        Args:
            weight_function: Portfolio weight function
            n_simulations: Number of Monte Carlo simulations
            confidence_levels: Percentiles to calculate
            **kwargs: Arguments for weight function
            
        Returns:
            Dictionary with Monte Carlo results
        """
        # Get base case results
        base_results = self.backtest_strategy(weight_function, **kwargs)
        portfolio_returns = base_results['results_df']['returns'].iloc[1:]
        
        # Fit return distribution
        mean_return = portfolio_returns.mean()
        std_return = portfolio_returns.std()
        
        # Run simulations
        final_values = []
        for _ in range(n_simulations):
            # Generate random returns
            simulated_returns = np.random.normal(
                mean_return, 
                std_return, 
                len(portfolio_returns)
            )
            
            # Calculate final value
            final_value = self.initial_capital * np.prod(1 + simulated_returns)
            final_values.append(final_value)
        
        final_values = np.array(final_values)
        
        # Calculate statistics
        percentiles = np.percentile(final_values, [cl * 100 for cl in confidence_levels])
        
        return {
            'simulations': n_simulations,
            'mean_final_value': np.mean(final_values),
            'std_final_value': np.std(final_values),
            'percentiles': dict(zip(confidence_levels, percentiles)),
            'probability_of_loss': np.mean(final_values < self.initial_capital),
            'expected_shortfall': np.mean(
                final_values[final_values < np.percentile(final_values, 5)]
            ) if any(final_values < np.percentile(final_values, 5)) else 0
        }