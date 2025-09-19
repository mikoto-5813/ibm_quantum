"""
Portfolio Performance Evaluation Module (FR-4.2)

This module implements comprehensive portfolio performance evaluation
according to FR-4.2 requirements in project.txt.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from scipy import stats
import empyrical as ep
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class PortfolioPerformanceEvaluator:
    """
    Comprehensive portfolio performance evaluation according to FR-4.2.
    
    Provides:
    - Return metrics (annual return, excess return, win rate)
    - Risk metrics (volatility, max drawdown, VaR, CVaR)
    - Risk-adjusted return metrics (Sharpe, Sortino, Calmar, Omega)
    - Portfolio characteristic analysis (diversification, turnover)
    - Stress testing capabilities
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        """
        Initialize portfolio performance evaluator.
        
        Args:
            risk_free_rate: Annual risk-free rate (default 2%)
        """
        self.risk_free_rate = risk_free_rate
        self.daily_rf = (1 + risk_free_rate) ** (1/252) - 1
        logger.info(f"Initialized PortfolioPerformanceEvaluator with risk-free rate {risk_free_rate}")
    
    def calculate_return_metrics(self, 
                               portfolio_returns: pd.Series,
                               benchmark_returns: Optional[pd.Series] = None) -> Dict[str, float]:
        """
        Calculate comprehensive return metrics.
        
        Args:
            portfolio_returns: Time series of portfolio returns
            benchmark_returns: Optional benchmark returns for comparison
            
        Returns:
            Dictionary containing return metrics
        """
        metrics = {}
        
        # Basic return metrics
        metrics['total_return'] = float((1 + portfolio_returns).prod() - 1)
        metrics['annual_return_arithmetic'] = float(portfolio_returns.mean() * 252)
        metrics['annual_return_geometric'] = float(
            ((1 + portfolio_returns).prod() ** (252 / len(portfolio_returns))) - 1
        )
        
        # Excess returns
        if benchmark_returns is not None:
            excess_returns = portfolio_returns - benchmark_returns
            metrics['excess_return_annual'] = float(excess_returns.mean() * 252)
            metrics['tracking_error'] = float(excess_returns.std() * np.sqrt(252))
            metrics['information_ratio'] = float(
                metrics['excess_return_annual'] / metrics['tracking_error']
                if metrics['tracking_error'] > 0 else 0
            )
        
        # Win rate metrics
        metrics['win_rate_daily'] = float((portfolio_returns > 0).mean())
        metrics['win_rate_monthly'] = self._calculate_period_win_rate(portfolio_returns, 21)
        metrics['win_rate_quarterly'] = self._calculate_period_win_rate(portfolio_returns, 63)
        
        # Win streak analysis
        wins = (portfolio_returns > 0).astype(int)
        win_streaks = self._calculate_streaks(wins)
        metrics['max_win_streak'] = int(max(win_streaks) if win_streaks else 0)
        metrics['avg_win_streak'] = float(np.mean(win_streaks) if win_streaks else 0)
        
        # Loss streak analysis
        losses = (portfolio_returns < 0).astype(int)
        loss_streaks = self._calculate_streaks(losses)
        metrics['max_loss_streak'] = int(max(loss_streaks) if loss_streaks else 0)
        metrics['avg_loss_streak'] = float(np.mean(loss_streaks) if loss_streaks else 0)
        
        logger.info("Return metrics calculation completed")
        return metrics
    
    def calculate_risk_metrics(self,
                             portfolio_returns: pd.Series,
                             portfolio_values: Optional[pd.Series] = None,
                             confidence_levels: List[float] = [0.95, 0.99]) -> Dict[str, Any]:
        """
        Calculate comprehensive risk metrics.
        
        Args:
            portfolio_returns: Time series of portfolio returns
            portfolio_values: Optional portfolio values for drawdown calculation
            confidence_levels: Confidence levels for VaR/CVaR calculation
            
        Returns:
            Dictionary containing risk metrics
        """
        metrics = {}
        
        # Volatility metrics
        metrics['volatility_daily'] = float(portfolio_returns.std())
        metrics['volatility_annual'] = float(portfolio_returns.std() * np.sqrt(252))
        metrics['downside_deviation'] = float(
            portfolio_returns[portfolio_returns < 0].std() * np.sqrt(252)
        )
        
        # Semi-variance
        negative_returns = portfolio_returns[portfolio_returns < 0]
        metrics['semi_variance'] = float(negative_returns.var() if len(negative_returns) > 0 else 0)
        
        # Maximum drawdown
        if portfolio_values is None:
            portfolio_values = (1 + portfolio_returns).cumprod()
        
        drawdown_data = self._calculate_drawdown_series(portfolio_values)
        metrics['max_drawdown'] = float(drawdown_data['max_drawdown'])
        metrics['max_drawdown_duration'] = int(drawdown_data['max_duration'])
        metrics['avg_drawdown'] = float(drawdown_data['avg_drawdown'])
        metrics['avg_drawdown_duration'] = float(drawdown_data['avg_duration'])
        
        # VaR and CVaR
        metrics['var'] = {}
        metrics['cvar'] = {}
        
        for cl in confidence_levels:
            var = np.percentile(portfolio_returns, (1 - cl) * 100)
            metrics['var'][f'{int(cl*100)}%'] = float(var)
            
            # CVaR (Expected Shortfall)
            cvar = portfolio_returns[portfolio_returns <= var].mean()
            metrics['cvar'][f'{int(cl*100)}%'] = float(cvar)
        
        # Stress test metrics (historical scenarios)
        stress_scenarios = self._identify_stress_periods(portfolio_returns)
        metrics['stress_scenarios'] = stress_scenarios
        
        # Higher moment risks
        metrics['skewness'] = float(stats.skew(portfolio_returns))
        metrics['kurtosis'] = float(stats.kurtosis(portfolio_returns))
        
        logger.info("Risk metrics calculation completed")
        return metrics
    
    def calculate_risk_adjusted_metrics(self,
                                      portfolio_returns: pd.Series,
                                      portfolio_values: Optional[pd.Series] = None,
                                      benchmark_returns: Optional[pd.Series] = None) -> Dict[str, float]:
        """
        Calculate risk-adjusted return metrics.
        
        Args:
            portfolio_returns: Time series of portfolio returns
            portfolio_values: Optional portfolio values
            benchmark_returns: Optional benchmark returns
            
        Returns:
            Dictionary containing risk-adjusted metrics
        """
        metrics = {}
        
        # Sharpe Ratio (classical and modified)
        excess_returns = portfolio_returns - self.daily_rf
        metrics['sharpe_ratio'] = float(
            excess_returns.mean() / portfolio_returns.std() * np.sqrt(252)
            if portfolio_returns.std() > 0 else 0
        )
        
        # Modified Sharpe (adjusting for skewness and kurtosis)
        skew = stats.skew(portfolio_returns)
        kurt = stats.kurtosis(portfolio_returns)
        metrics['modified_sharpe'] = float(
            metrics['sharpe_ratio'] * (1 + (skew/6) * metrics['sharpe_ratio'] - 
                                     ((kurt-3)/24) * metrics['sharpe_ratio']**2)
        )
        
        # Sortino Ratio
        downside_returns = portfolio_returns[portfolio_returns < self.daily_rf]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
        metrics['sortino_ratio'] = float(
            excess_returns.mean() / downside_std * np.sqrt(252)
            if downside_std > 0 else 0
        )
        
        # Calmar Ratio
        if portfolio_values is None:
            portfolio_values = (1 + portfolio_returns).cumprod()
        
        max_dd = self._calculate_max_drawdown(portfolio_values)
        annual_return = ((1 + portfolio_returns).prod() ** (252/len(portfolio_returns))) - 1
        metrics['calmar_ratio'] = float(annual_return / abs(max_dd) if max_dd != 0 else 0)
        
        # Omega Ratio
        threshold = self.daily_rf
        gains = portfolio_returns[portfolio_returns > threshold] - threshold
        losses = threshold - portfolio_returns[portfolio_returns <= threshold]
        
        sum_gains = gains.sum() if len(gains) > 0 else 0
        sum_losses = losses.sum() if len(losses) > 0 else 1e-10
        metrics['omega_ratio'] = float(sum_gains / sum_losses)
        
        # Information Ratio (if benchmark provided)
        if benchmark_returns is not None:
            excess_returns_vs_benchmark = portfolio_returns - benchmark_returns
            tracking_error = excess_returns_vs_benchmark.std() * np.sqrt(252)
            metrics['information_ratio'] = float(
                excess_returns_vs_benchmark.mean() * 252 / tracking_error
                if tracking_error > 0 else 0
            )
        
        # Treynor Ratio (if benchmark provided)
        if benchmark_returns is not None:
            # Calculate beta
            covariance = np.cov(portfolio_returns, benchmark_returns)[0, 1]
            benchmark_variance = benchmark_returns.var()
            beta = covariance / benchmark_variance if benchmark_variance > 0 else 1
            
            metrics['beta'] = float(beta)
            metrics['treynor_ratio'] = float(
                (portfolio_returns.mean() - self.daily_rf) * 252 / beta
                if beta != 0 else 0
            )
        
        logger.info("Risk-adjusted metrics calculation completed")
        return metrics
    
    def analyze_portfolio_characteristics(self,
                                        portfolio_weights: pd.DataFrame,
                                        portfolio_returns: pd.Series,
                                        asset_returns: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze portfolio characteristics including diversification and turnover.
        
        Args:
            portfolio_weights: Time series of portfolio weights
            portfolio_returns: Portfolio returns
            asset_returns: Individual asset returns
            
        Returns:
            Dictionary containing portfolio characteristics
        """
        results = {}
        
        # Diversification metrics
        # Herfindahl-Hirschman Index (HHI)
        hhi_series = (portfolio_weights ** 2).sum(axis=1)
        results['hhi_mean'] = float(hhi_series.mean())
        results['hhi_std'] = float(hhi_series.std())
        results['effective_n_assets'] = float(1 / results['hhi_mean'] if results['hhi_mean'] > 0 else 0)
        
        # Diversification Ratio
        # DR = weighted avg volatility / portfolio volatility
        if len(portfolio_weights) > 0 and len(asset_returns) > 0:
            asset_vols = asset_returns.std() * np.sqrt(252)
            weighted_avg_vol = (portfolio_weights * asset_vols).sum(axis=1).mean()
            portfolio_vol = portfolio_returns.std() * np.sqrt(252)
            results['diversification_ratio'] = float(
                weighted_avg_vol / portfolio_vol if portfolio_vol > 0 else 1
            )
        
        # Turnover analysis
        if len(portfolio_weights) > 1:
            weight_changes = portfolio_weights.diff().abs().sum(axis=1)
            results['daily_turnover_mean'] = float(weight_changes.mean())
            results['daily_turnover_std'] = float(weight_changes.std())
            results['annual_turnover'] = float(weight_changes.mean() * 252)
            
            # Turnover cost estimate (assuming 10 bps per trade)
            turnover_cost_bps = 10
            results['estimated_annual_cost_bps'] = float(
                results['annual_turnover'] * turnover_cost_bps / 2
            )
        
        # Concentration metrics
        results['max_weight_mean'] = float(portfolio_weights.max(axis=1).mean())
        results['top_5_weight_mean'] = float(
            portfolio_weights.apply(lambda x: x.nlargest(5).sum(), axis=1).mean()
        )
        
        # Active share (if equally weighted benchmark)
        equal_weight = 1 / portfolio_weights.shape[1]
        active_share = (portfolio_weights - equal_weight).abs().sum(axis=1) / 2
        results['active_share_vs_equal_weight'] = float(active_share.mean())
        
        # Effective degrees of freedom (Meucci)
        # Based on principal component analysis of returns
        if len(asset_returns) > 20:
            returns_matrix = asset_returns.values
            eigenvalues = np.linalg.eigvalsh(np.cov(returns_matrix.T))
            eigenvalues = eigenvalues[eigenvalues > 0]
            entropy = -np.sum((eigenvalues/eigenvalues.sum()) * 
                            np.log(eigenvalues/eigenvalues.sum()))
            results['effective_degrees_freedom'] = float(np.exp(entropy))
        
        logger.info("Portfolio characteristics analysis completed")
        return results
    
    def run_stress_tests(self,
                        portfolio_returns: pd.Series,
                        historical_scenarios: Optional[Dict[str, pd.DatetimeIndex]] = None) -> Dict[str, Any]:
        """
        Run stress tests on portfolio using historical scenarios.
        
        Args:
            portfolio_returns: Portfolio returns series
            historical_scenarios: Dictionary of scenario names to date ranges
            
        Returns:
            Dictionary containing stress test results
        """
        results = {}
        
        # Default historical scenarios if not provided
        if historical_scenarios is None:
            historical_scenarios = {
                '2008_financial_crisis': pd.date_range('2008-09-01', '2009-03-31'),
                '2020_covid_shock': pd.date_range('2020-02-20', '2020-03-23'),
                'dot_com_crash': pd.date_range('2000-03-10', '2002-10-09'),
                '2011_eu_debt_crisis': pd.date_range('2011-07-01', '2011-10-31'),
                '2015_china_devaluation': pd.date_range('2015-08-10', '2015-08-27')
            }
        
        for scenario_name, date_range in historical_scenarios.items():
            # Find overlapping dates
            scenario_returns = portfolio_returns[
                portfolio_returns.index.isin(date_range)
            ]
            
            if len(scenario_returns) > 0:
                scenario_result = {
                    'total_return': float((1 + scenario_returns).prod() - 1),
                    'max_drawdown': float(self._calculate_max_drawdown(
                        (1 + scenario_returns).cumprod()
                    )),
                    'volatility': float(scenario_returns.std() * np.sqrt(252)),
                    'worst_day': float(scenario_returns.min()),
                    'best_day': float(scenario_returns.max()),
                    'n_days': len(scenario_returns)
                }
                results[scenario_name] = scenario_result
        
        # Monte Carlo stress scenarios
        mc_scenarios = self._generate_monte_carlo_scenarios(portfolio_returns, n_scenarios=1000)
        results['monte_carlo'] = mc_scenarios
        
        logger.info("Stress testing completed")
        return results
    
    def create_performance_dashboard(self,
                                   portfolio_data: Dict[str, Any],
                                   benchmark_data: Optional[Dict[str, Any]] = None,
                                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comprehensive performance dashboard.
        
        Args:
            portfolio_data: Dictionary containing portfolio returns and metrics
            benchmark_data: Optional benchmark data for comparison
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        portfolio_returns = portfolio_data['returns']
        portfolio_values = (1 + portfolio_returns).cumprod()
        
        # 1. Cumulative returns
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(portfolio_values.index, portfolio_values, label='Portfolio', linewidth=2)
        if benchmark_data is not None:
            benchmark_values = (1 + benchmark_data['returns']).cumprod()
            ax1.plot(benchmark_values.index, benchmark_values, 
                    label='Benchmark', linewidth=2, alpha=0.7)
        ax1.set_title('Cumulative Returns')
        ax1.set_ylabel('Growth of $1')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Drawdown
        ax2 = fig.add_subplot(gs[1, :2])
        drawdown = self._calculate_drawdown_series(portfolio_values)['drawdown']
        ax2.fill_between(drawdown.index, drawdown, 0, alpha=0.3, color='red')
        ax2.plot(drawdown.index, drawdown, color='red', linewidth=1)
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown (%)')
        ax2.grid(True, alpha=0.3)
        
        # 3. Rolling metrics
        ax3 = fig.add_subplot(gs[2, :2])
        rolling_sharpe = portfolio_returns.rolling(252).apply(
            lambda x: (x.mean() - self.daily_rf) / x.std() * np.sqrt(252)
        )
        ax3.plot(rolling_sharpe.index, rolling_sharpe, label='Rolling Sharpe (1Y)')
        ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax3.set_title('Rolling Sharpe Ratio')
        ax3.set_ylabel('Sharpe Ratio')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Return distribution
        ax4 = fig.add_subplot(gs[0, 2])
        ax4.hist(portfolio_returns, bins=50, alpha=0.7, density=True)
        # Overlay normal distribution
        x = np.linspace(portfolio_returns.min(), portfolio_returns.max(), 100)
        ax4.plot(x, stats.norm.pdf(x, portfolio_returns.mean(), portfolio_returns.std()), 
                'r-', label='Normal', linewidth=2)
        ax4.set_title('Return Distribution')
        ax4.set_xlabel('Daily Returns')
        ax4.set_ylabel('Density')
        ax4.legend()
        
        # 5. Risk-Return scatter (if we have multiple strategies)
        ax5 = fig.add_subplot(gs[1, 2])
        if 'risk_return_profile' in portfolio_data:
            profile = portfolio_data['risk_return_profile']
            ax5.scatter(profile['volatility'], profile['return'], s=100)
            ax5.set_xlabel('Volatility')
            ax5.set_ylabel('Return')
            ax5.set_title('Risk-Return Profile')
        else:
            # Monthly returns bar chart
            monthly_returns = portfolio_returns.resample('M').apply(
                lambda x: (1 + x).prod() - 1
            )
            colors = ['green' if r > 0 else 'red' for r in monthly_returns]
            ax5.bar(range(len(monthly_returns)), monthly_returns, color=colors, alpha=0.7)
            ax5.set_title('Monthly Returns')
            ax5.set_xlabel('Month')
            ax5.set_ylabel('Return')
        
        # 6. Performance metrics table
        ax6 = fig.add_subplot(gs[3, :])
        ax6.axis('off')
        
        # Calculate metrics
        metrics = {
            'Total Return': f"{((portfolio_values.iloc[-1] - 1) * 100):.2f}%",
            'Annual Return': f"{(portfolio_returns.mean() * 252 * 100):.2f}%",
            'Volatility': f"{(portfolio_returns.std() * np.sqrt(252) * 100):.2f}%",
            'Sharpe Ratio': f"{((portfolio_returns.mean() - self.daily_rf) / portfolio_returns.std() * np.sqrt(252)):.2f}",
            'Max Drawdown': f"{(drawdown.min() * 100):.2f}%",
            'Win Rate': f"{((portfolio_returns > 0).mean() * 100):.1f}%",
            'Skewness': f"{stats.skew(portfolio_returns):.2f}",
            'Kurtosis': f"{stats.kurtosis(portfolio_returns):.2f}"
        }
        
        # Create table
        table_data = [[k, v] for k, v in metrics.items()]
        table = ax6.table(cellText=table_data, 
                         colLabels=['Metric', 'Value'],
                         cellLoc='left',
                         loc='center',
                         colWidths=[0.3, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # 7. Q-Q plot
        ax7 = fig.add_subplot(gs[2, 2])
        stats.probplot(portfolio_returns, dist="norm", plot=ax7)
        ax7.set_title('Q-Q Plot vs Normal')
        
        plt.suptitle('Portfolio Performance Dashboard', fontsize=16)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance dashboard saved to {save_path}")
        
        return fig
    
    def _calculate_period_win_rate(self, returns: pd.Series, period: int) -> float:
        """Calculate win rate for a specific period."""
        period_returns = returns.rolling(period).apply(lambda x: (1 + x).prod() - 1)
        return float((period_returns > 0).mean())
    
    def _calculate_streaks(self, binary_series: pd.Series) -> List[int]:
        """Calculate consecutive streaks in a binary series."""
        streaks = []
        current_streak = 0
        
        for value in binary_series:
            if value == 1:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        
        if current_streak > 0:
            streaks.append(current_streak)
        
        return streaks
    
    def _calculate_drawdown_series(self, portfolio_values: pd.Series) -> Dict[str, Any]:
        """Calculate drawdown series and statistics."""
        running_max = portfolio_values.expanding().max()
        drawdown = (portfolio_values - running_max) / running_max
        
        # Find drawdown periods
        is_drawdown = drawdown < 0
        drawdown_starts = (~is_drawdown).shift(1) & is_drawdown
        drawdown_ends = is_drawdown.shift(1) & (~is_drawdown)
        
        # Calculate statistics
        drawdown_periods = []
        start_idx = None
        
        for idx, (start, end) in enumerate(zip(drawdown_starts, drawdown_ends)):
            if start:
                start_idx = idx
            elif end and start_idx is not None:
                period_dd = drawdown.iloc[start_idx:idx]
                drawdown_periods.append({
                    'start': start_idx,
                    'end': idx,
                    'duration': idx - start_idx,
                    'max_drawdown': period_dd.min()
                })
                start_idx = None
        
        return {
            'drawdown': drawdown,
            'max_drawdown': drawdown.min(),
            'max_duration': max([p['duration'] for p in drawdown_periods]) if drawdown_periods else 0,
            'avg_drawdown': np.mean([p['max_drawdown'] for p in drawdown_periods]) if drawdown_periods else 0,
            'avg_duration': np.mean([p['duration'] for p in drawdown_periods]) if drawdown_periods else 0
        }
    
    def _calculate_max_drawdown(self, portfolio_values: pd.Series) -> float:
        """Calculate maximum drawdown."""
        running_max = portfolio_values.expanding().max()
        drawdown = (portfolio_values - running_max) / running_max
        return float(drawdown.min())
    
    def _identify_stress_periods(self, returns: pd.Series, threshold: float = -2.0) -> Dict[str, Any]:
        """Identify stress periods based on return threshold."""
        # Find periods with extreme negative returns
        stress_days = returns < (returns.mean() + threshold * returns.std())
        
        # Cluster stress days into periods
        stress_periods = []
        in_stress = False
        start_date = None
        
        for date, is_stress in stress_days.items():
            if is_stress and not in_stress:
                start_date = date
                in_stress = True
            elif not is_stress and in_stress:
                stress_periods.append({
                    'start': start_date,
                    'end': date,
                    'duration': (date - start_date).days,
                    'total_return': (1 + returns[start_date:date]).prod() - 1
                })
                in_stress = False
        
        return {
            'n_stress_periods': len(stress_periods),
            'avg_duration_days': np.mean([p['duration'] for p in stress_periods]) if stress_periods else 0,
            'worst_period_return': min([p['total_return'] for p in stress_periods]) if stress_periods else 0
        }
    
    def _generate_monte_carlo_scenarios(self,
                                      historical_returns: pd.Series,
                                      n_scenarios: int = 1000,
                                      horizon: int = 252) -> Dict[str, Any]:
        """Generate Monte Carlo stress scenarios."""
        # Fit distribution to historical returns
        mu = historical_returns.mean()
        sigma = historical_returns.std()
        
        # Generate scenarios
        scenarios = np.random.normal(mu, sigma, size=(n_scenarios, horizon))
        scenario_returns = (1 + scenarios).prod(axis=1) - 1
        
        return {
            'worst_scenario': float(np.percentile(scenario_returns, 1)),
            'var_95': float(np.percentile(scenario_returns, 5)),
            'var_99': float(np.percentile(scenario_returns, 1)),
            'expected_return': float(scenario_returns.mean()),
            'prob_loss': float((scenario_returns < 0).mean()),
            'prob_large_loss': float((scenario_returns < -0.2).mean())
        }


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create evaluator
    evaluator = PortfolioPerformanceEvaluator(risk_free_rate=0.02)
    
    # Generate sample portfolio returns
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    
    # Simulate returns with some realistic properties
    returns = np.random.normal(0.0003, 0.01, len(dates))
    # Add some autocorrelation
    for i in range(1, len(returns)):
        returns[i] = 0.1 * returns[i-1] + 0.9 * returns[i]
    
    portfolio_returns = pd.Series(returns, index=dates)
    
    # Calculate metrics
    print("Calculating portfolio performance metrics...")
    
    return_metrics = evaluator.calculate_return_metrics(portfolio_returns)
    print(f"\nAnnual Return: {return_metrics['annual_return_geometric']:.2%}")
    print(f"Win Rate: {return_metrics['win_rate_daily']:.1%}")
    
    risk_metrics = evaluator.calculate_risk_metrics(portfolio_returns)
    print(f"\nAnnual Volatility: {risk_metrics['volatility_annual']:.2%}")
    print(f"Max Drawdown: {risk_metrics['max_drawdown']:.2%}")
    
    risk_adjusted = evaluator.calculate_risk_adjusted_metrics(portfolio_returns)
    print(f"\nSharpe Ratio: {risk_adjusted['sharpe_ratio']:.2f}")
    print(f"Sortino Ratio: {risk_adjusted['sortino_ratio']:.2f}")