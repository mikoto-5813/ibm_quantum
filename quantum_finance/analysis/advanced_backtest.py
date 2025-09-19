"""
Advanced Backtesting Environment Module (FR-4.3)

This module implements a sophisticated backtesting environment
according to FR-4.3 requirements in project.txt.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
import logging
from dataclasses import dataclass
from enum import Enum
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class MarketEnvironment(Enum):
    """Market environment types for scenario testing."""
    BULL = "bull_market"
    BEAR = "bear_market"
    SIDEWAYS = "sideways_market"
    HIGH_VOLATILITY = "high_volatility"
    CRISIS = "crisis"
    RECOVERY = "recovery"


@dataclass
class SlippageModel:
    """Slippage model configuration."""
    fixed_cost: float = 0.0001
    variable_cost: float = 0.0005
    market_impact_factor: float = 0.1
    
    def calculate_slippage(self, 
                         trade_size: float,
                         market_volume: float = 1.0,
                         volatility: float = 0.01) -> float:
        """
        Calculate slippage based on trade size and market conditions.
        
        Args:
            trade_size: Size of the trade (fraction of portfolio)
            market_volume: Current market volume (normalized)
            volatility: Current market volatility
            
        Returns:
            Slippage as a fraction of trade value
        """
        fixed = self.fixed_cost
        
        variable = self.variable_cost * abs(trade_size)
        
        impact = self.market_impact_factor * np.sqrt(abs(trade_size) / market_volume) * volatility
        
        return fixed + variable + impact


@dataclass
class TransactionCosts:
    """Transaction cost model."""
    commission: float = 0.001  # 0.1% commission
    bid_ask_spread: float = 0.0005  # 0.05% spread
    slippage_model: SlippageModel = None
    
    def __post_init__(self):
        if self.slippage_model is None:
            self.slippage_model = SlippageModel()


class AdvancedBacktestEngine:
    """
    Advanced backtesting engine with sophisticated features according to FR-4.3.
    
    Features:
    - Multi-scenario backtesting (bull, bear, sideways, high volatility)
    - Monte Carlo simulation capabilities
    - Historical crisis event reproduction
    - Real-time simulation with slippage and market impact
    - Transaction cost modeling
    - Strategy evaluation metrics
    - Parallel processing support
    """
    
    def __init__(self,
                 initial_capital: float = 1000000,
                 transaction_costs: Optional[TransactionCosts] = None,
                 n_processes: Optional[int] = None):
        """
        Initialize advanced backtest engine.
        
        Args:
            initial_capital: Starting capital
            transaction_costs: Transaction cost configuration
            n_processes: Number of processes for parallel execution
        """
        self.initial_capital = initial_capital
        self.transaction_costs = transaction_costs or TransactionCosts()
        self.n_processes = n_processes or mp.cpu_count()
        
        # Historical crisis periods
        self.crisis_periods = {
            '1987_black_monday': ('1987-10-19', '1987-10-30'),
            '1997_asian_crisis': ('1997-07-01', '1997-12-31'),
            '1998_ltcm_crisis': ('1998-08-01', '1998-10-31'),
            '2000_dot_com_crash': ('2000-03-10', '2002-10-09'),
            '2008_financial_crisis': ('2008-09-01', '2009-03-31'),
            '2011_eu_debt_crisis': ('2011-07-01', '2011-10-31'),
            '2015_china_devaluation': ('2015-08-10', '2015-08-27'),
            '2018_volatility_spike': ('2018-02-01', '2018-02-28'),
            '2020_covid_crash': ('2020-02-20', '2020-03-23')
        }
        
        logger.info(f"Initialized AdvancedBacktestEngine with {self.n_processes} processes")
    
    def run_multi_scenario_backtest(self,
                                  strategy: Callable,
                                  market_data: pd.DataFrame,
                                  scenarios: Optional[List[MarketEnvironment]] = None) -> Dict[str, Any]:
        """
        Run backtests across multiple market scenarios.
        
        Args:
            strategy: Strategy function that takes market data and returns weights
            market_data: Historical market data
            scenarios: List of market scenarios to test
            
        Returns:
            Dictionary containing results for each scenario
        """
        if scenarios is None:
            scenarios = list(MarketEnvironment)
        
        results = {}
        
        for scenario in scenarios:
            logger.info(f"Running backtest for {scenario.value}")
            
            # Generate scenario-specific market data
            scenario_data = self._generate_scenario_data(market_data, scenario)
            
            # Run backtest
            backtest_result = self.run_backtest(
                strategy=strategy,
                market_data=scenario_data,
                scenario_name=scenario.value
            )
            
            results[scenario.value] = backtest_result
        
        # Aggregate results
        results['summary'] = self._aggregate_scenario_results(results)
        
        return results
    
    def run_monte_carlo_backtest(self,
                               strategy: Callable,
                               market_data: pd.DataFrame,
                               n_simulations: int = 1000,
                               confidence_levels: List[float] = [0.05, 0.95]) -> Dict[str, Any]:
        """
        Run Monte Carlo simulations for strategy testing.
        
        Args:
            strategy: Strategy function
            market_data: Historical market data
            n_simulations: Number of Monte Carlo simulations
            confidence_levels: Confidence levels for results
            
        Returns:
            Dictionary containing Monte Carlo results
        """
        logger.info(f"Running {n_simulations} Monte Carlo simulations")
        
        # Fit models to historical data
        returns = market_data.pct_change().dropna()
        mu = returns.mean()
        cov = returns.cov()
        
        # Run simulations in parallel
        simulation_results = []
        
        with ProcessPoolExecutor(max_workers=self.n_processes) as executor:
            futures = []
            
            for i in range(n_simulations):
                # Generate simulated returns
                simulated_returns = self._generate_monte_carlo_returns(
                    mu, cov, len(market_data), i
                )
                simulated_prices = self._returns_to_prices(simulated_returns, market_data.iloc[0])
                
                # Submit backtest job
                future = executor.submit(
                    self._run_single_backtest,
                    strategy,
                    simulated_prices,
                    f"mc_sim_{i}"
                )
                futures.append(future)
            
            # Collect results
            for future in tqdm(futures, desc="Monte Carlo simulations"):
                result = future.result()
                simulation_results.append(result)
        
        # Analyze results
        mc_analysis = self._analyze_monte_carlo_results(
            simulation_results, confidence_levels
        )
        
        return mc_analysis
    
    def run_historical_crisis_backtest(self,
                                     strategy: Callable,
                                     market_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Test strategy performance during historical crisis periods.
        
        Args:
            strategy: Strategy function
            market_data: Historical market data
            
        Returns:
            Dictionary containing crisis period performance
        """
        results = {}
        
        for crisis_name, (start_date, end_date) in self.crisis_periods.items():
            try:
                # Extract crisis period data
                crisis_data = market_data[start_date:end_date]
                
                if len(crisis_data) > 0:
                    logger.info(f"Testing {crisis_name} period")
                    
                    # Run backtest for crisis period
                    crisis_result = self.run_backtest(
                        strategy=strategy,
                        market_data=crisis_data,
                        scenario_name=crisis_name
                    )
                    
                    results[crisis_name] = crisis_result
                else:
                    logger.warning(f"No data available for {crisis_name}")
                    
            except Exception as e:
                logger.error(f"Error testing {crisis_name}: {e}")
        
        # Summary statistics across crises
        results['crisis_summary'] = self._summarize_crisis_performance(results)
        
        return results
    
    def run_backtest(self,
                    strategy: Callable,
                    market_data: pd.DataFrame,
                    scenario_name: str = "baseline",
                    use_real_time_simulation: bool = True) -> Dict[str, Any]:
        """
        Run a single backtest with full transaction cost modeling.
        
        Args:
            strategy: Strategy function that returns portfolio weights
            market_data: Market price data
            scenario_name: Name of the scenario
            use_real_time_simulation: Whether to simulate real-time execution
            
        Returns:
            Dictionary containing backtest results
        """
        logger.info(f"Running backtest: {scenario_name}")
        
        # Initialize portfolio
        portfolio = {
            'cash': self.initial_capital,
            'positions': pd.Series(index=market_data.columns, data=0.0),
            'value': [self.initial_capital],
            'weights': [],
            'returns': [],
            'trades': [],
            'costs': []
        }
        
        # Calculate returns
        returns = market_data.pct_change()
        
        # Run backtest loop
        for i in range(1, len(market_data)):
            current_date = market_data.index[i]
            current_prices = market_data.iloc[i]
            current_returns = returns.iloc[i]
            
            # Get strategy weights
            historical_data = market_data.iloc[:i]
            target_weights = strategy(historical_data)
            
            # Calculate current portfolio value
            position_value = (portfolio['positions'] * current_prices).sum()
            current_value = portfolio['cash'] + position_value
            
            # Calculate current weights
            current_weights = portfolio['positions'] * current_prices / current_value
            
            # Calculate trades needed
            weight_diff = target_weights - current_weights
            trade_values = weight_diff * current_value
            
            # Apply transaction costs
            if use_real_time_simulation:
                costs = self._calculate_transaction_costs(
                    trade_values,
                    current_prices,
                    current_returns.std()  # Use as volatility proxy
                )
            else:
                costs = 0
            
            # Execute trades
            portfolio['positions'] += trade_values / current_prices
            portfolio['cash'] -= trade_values.sum() + costs
            
            # Update portfolio
            portfolio['value'].append(current_value - costs)
            portfolio['weights'].append(target_weights)
            portfolio['returns'].append((current_value - portfolio['value'][-2]) / portfolio['value'][-2])
            portfolio['trades'].append(trade_values)
            portfolio['costs'].append(costs)
        
        # Calculate performance metrics
        portfolio_df = pd.DataFrame({
            'value': portfolio['value'],
            'returns': [0] + portfolio['returns']
        }, index=market_data.index)
        
        results = {
            'scenario': scenario_name,
            'portfolio': portfolio_df,
            'final_value': portfolio['value'][-1],
            'total_return': (portfolio['value'][-1] / self.initial_capital) - 1,
            'annual_return': self._calculate_annual_return(portfolio_df['returns']),
            'volatility': portfolio_df['returns'].std() * np.sqrt(252),
            'sharpe_ratio': self._calculate_sharpe_ratio(portfolio_df['returns']),
            'max_drawdown': self._calculate_max_drawdown(portfolio_df['value']),
            'total_costs': sum(portfolio['costs']),
            'turnover': self._calculate_turnover(portfolio['trades']),
            'trade_count': sum([len(t[t != 0]) for t in portfolio['trades']])
        }
        
        return results
    
    def evaluate_strategy_robustness(self,
                                   strategy: Callable,
                                   market_data: pd.DataFrame,
                                   parameter_ranges: Dict[str, Tuple[float, float]],
                                   n_samples: int = 100) -> Dict[str, Any]:
        """
        Evaluate strategy robustness through parameter sensitivity analysis.
        
        Args:
            strategy: Parameterized strategy function
            market_data: Market data
            parameter_ranges: Dictionary of parameter names to (min, max) ranges
            n_samples: Number of parameter samples to test
            
        Returns:
            Dictionary containing robustness analysis
        """
        logger.info(f"Evaluating strategy robustness with {n_samples} parameter samples")
        
        # Generate parameter samples
        param_samples = self._generate_parameter_samples(parameter_ranges, n_samples)
        
        # Run backtests for each parameter set
        results = []
        
        for params in tqdm(param_samples, desc="Parameter sensitivity"):
            # Create parameterized strategy
            param_strategy = lambda data: strategy(data, **params)
            
            # Run backtest
            backtest_result = self.run_backtest(
                param_strategy,
                market_data,
                f"params_{hash(frozenset(params.items()))}"
            )
            
            backtest_result['parameters'] = params
            results.append(backtest_result)
        
        # Analyze sensitivity
        sensitivity_analysis = self._analyze_parameter_sensitivity(results, parameter_ranges)
        
        return sensitivity_analysis
    
    def evaluate_strategy_capacity(self,
                                 strategy: Callable,
                                 market_data: pd.DataFrame,
                                 capital_levels: List[float] = None) -> Dict[str, Any]:
        """
        Evaluate strategy capacity (how much capital it can manage).
        
        Args:
            strategy: Strategy function
            market_data: Market data
            capital_levels: List of capital levels to test
            
        Returns:
            Dictionary containing capacity analysis
        """
        if capital_levels is None:
            capital_levels = [1e6, 1e7, 1e8, 1e9, 1e10]  # $1M to $10B
        
        logger.info("Evaluating strategy capacity")
        
        results = []
        
        for capital in capital_levels:
            # Update initial capital
            self.initial_capital = capital
            
            # Run backtest with market impact consideration
            backtest_result = self.run_backtest(
                strategy,
                market_data,
                f"capital_{capital:.0e}",
                use_real_time_simulation=True
            )
            
            results.append({
                'capital': capital,
                'sharpe_ratio': backtest_result['sharpe_ratio'],
                'total_costs': backtest_result['total_costs'],
                'cost_ratio': backtest_result['total_costs'] / capital,
                'annual_return': backtest_result['annual_return']
            })
        
        # Analyze capacity
        capacity_analysis = self._analyze_capacity(results)
        
        return capacity_analysis
    
    def _generate_scenario_data(self,
                              base_data: pd.DataFrame,
                              scenario: MarketEnvironment) -> pd.DataFrame:
        """Generate scenario-specific market data."""
        data = base_data.copy()
        returns = data.pct_change()
        
        if scenario == MarketEnvironment.BULL:
            # Add positive drift
            drift = 0.15 / 252  # 15% annual drift
            adjusted_returns = returns + drift
            
        elif scenario == MarketEnvironment.BEAR:
            # Add negative drift
            drift = -0.20 / 252  # -20% annual drift
            adjusted_returns = returns + drift
            
        elif scenario == MarketEnvironment.HIGH_VOLATILITY:
            # Increase volatility by 50%
            adjusted_returns = returns * 1.5
            
        elif scenario == MarketEnvironment.CRISIS:
            # Simulate crisis: high correlation, negative returns, high volatility
            crisis_factor = np.random.normal(-0.02, 0.03, len(returns))
            adjusted_returns = returns * 2 + crisis_factor[:, np.newaxis]
            
        elif scenario == MarketEnvironment.SIDEWAYS:
            # Reduce drift, maintain volatility
            adjusted_returns = returns - returns.mean()
            
        else:  # RECOVERY
            # Gradual positive drift with decreasing volatility
            time_factor = np.linspace(0, 1, len(returns))
            drift = time_factor * 0.20 / 252
            vol_factor = 1 - 0.3 * time_factor
            adjusted_returns = returns * vol_factor[:, np.newaxis] + drift[:, np.newaxis]
        
        # Reconstruct prices
        scenario_data = data.iloc[0] * (1 + adjusted_returns).cumprod()
        scenario_data.iloc[0] = data.iloc[0]
        
        return scenario_data
    
    def _generate_monte_carlo_returns(self,
                                    mu: pd.Series,
                                    cov: pd.DataFrame,
                                    n_periods: int,
                                    seed: int) -> pd.DataFrame:
        """Generate Monte Carlo simulated returns."""
        np.random.seed(seed)
        
        # Generate multivariate normal returns
        returns = np.random.multivariate_normal(
            mu.values,
            cov.values,
            size=n_periods
        )
        
        return pd.DataFrame(returns, columns=mu.index)
    
    def _returns_to_prices(self,
                         returns: pd.DataFrame,
                         initial_prices: pd.Series) -> pd.DataFrame:
        """Convert returns to price series."""
        prices = initial_prices * (1 + returns).cumprod()
        prices.iloc[0] = initial_prices
        return prices
    
    def _calculate_transaction_costs(self,
                                   trade_values: pd.Series,
                                   prices: pd.Series,
                                   volatility: float) -> float:
        """Calculate total transaction costs for trades."""
        total_cost = 0
        
        for asset, trade_value in trade_values.items():
            if trade_value != 0:
                # Commission
                total_cost += abs(trade_value) * self.transaction_costs.commission
                
                # Bid-ask spread
                total_cost += abs(trade_value) * self.transaction_costs.bid_ask_spread
                
                # Slippage
                trade_size = abs(trade_value) / prices.sum()  # Normalize by total market value
                slippage = self.transaction_costs.slippage_model.calculate_slippage(
                    trade_size, 1.0, volatility
                )
                total_cost += abs(trade_value) * slippage
        
        return total_cost
    
    def _calculate_annual_return(self, returns: pd.Series) -> float:
        """Calculate annualized return."""
        total_return = (1 + returns).prod() - 1
        n_years = len(returns) / 252
        return (1 + total_return) ** (1 / n_years) - 1
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free: float = 0.02) -> float:
        """Calculate Sharpe ratio."""
        excess_returns = returns - risk_free / 252
        return excess_returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
    
    def _calculate_max_drawdown(self, values: pd.Series) -> float:
        """Calculate maximum drawdown."""
        running_max = values.expanding().max()
        drawdown = (values - running_max) / running_max
        return drawdown.min()
    
    def _calculate_turnover(self, trades: List[pd.Series]) -> float:
        """Calculate average turnover."""
        if not trades:
            return 0
        turnovers = [t.abs().sum() for t in trades]
        return np.mean(turnovers)
    
    def _aggregate_scenario_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate results across scenarios."""
        scenario_names = [s.value for s in MarketEnvironment]
        scenario_results = {k: v for k, v in results.items() if k in scenario_names}
        
        metrics = ['total_return', 'annual_return', 'volatility', 'sharpe_ratio', 'max_drawdown']
        
        summary = {}
        for metric in metrics:
            values = [r[metric] for r in scenario_results.values()]
            summary[f'{metric}_mean'] = np.mean(values)
            summary[f'{metric}_std'] = np.std(values)
            summary[f'{metric}_worst'] = min(values) if metric != 'sharpe_ratio' else min(values)
            summary[f'{metric}_best'] = max(values)
        
        return summary
    
    def _run_single_backtest(self,
                           strategy: Callable,
                           market_data: pd.DataFrame,
                           scenario_name: str) -> Dict[str, Any]:
        """Run a single backtest (for parallel execution)."""
        return self.run_backtest(strategy, market_data, scenario_name)
    
    def _analyze_monte_carlo_results(self,
                                   results: List[Dict[str, Any]],
                                   confidence_levels: List[float]) -> Dict[str, Any]:
        """Analyze Monte Carlo simulation results."""
        # Extract metrics
        returns = [r['total_return'] for r in results]
        sharpe_ratios = [r['sharpe_ratio'] for r in results]
        max_drawdowns = [r['max_drawdown'] for r in results]
        
        analysis = {
            'n_simulations': len(results),
            'return_distribution': {
                'mean': np.mean(returns),
                'std': np.std(returns),
                'skew': stats.skew(returns),
                'kurtosis': stats.kurtosis(returns)
            },
            'sharpe_distribution': {
                'mean': np.mean(sharpe_ratios),
                'std': np.std(sharpe_ratios)
            },
            'drawdown_distribution': {
                'mean': np.mean(max_drawdowns),
                'std': np.std(max_drawdowns)
            },
            'confidence_intervals': {}
        }
        
        # Calculate confidence intervals
        for cl in confidence_levels:
            lower = (1 - cl) / 2
            upper = 1 - lower
            
            analysis['confidence_intervals'][f'{int(cl*100)}%'] = {
                'return': (np.percentile(returns, lower*100), np.percentile(returns, upper*100)),
                'sharpe': (np.percentile(sharpe_ratios, lower*100), np.percentile(sharpe_ratios, upper*100)),
                'max_drawdown': (np.percentile(max_drawdowns, lower*100), np.percentile(max_drawdowns, upper*100))
            }
        
        # Probability calculations
        analysis['probabilities'] = {
            'positive_return': sum(r > 0 for r in returns) / len(returns),
            'sharpe_above_1': sum(s > 1 for s in sharpe_ratios) / len(sharpe_ratios),
            'drawdown_below_20%': sum(d > -0.20 for d in max_drawdowns) / len(max_drawdowns)
        }
        
        return analysis
    
    def _summarize_crisis_performance(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize performance across crisis periods."""
        crisis_results = {k: v for k, v in results.items() if k != 'crisis_summary'}
        
        if not crisis_results:
            return {}
        
        summary = {
            'n_crises_tested': len(crisis_results),
            'avg_crisis_return': np.mean([r['total_return'] for r in crisis_results.values()]),
            'worst_crisis': min(crisis_results.items(), key=lambda x: x[1]['total_return'])[0],
            'worst_crisis_return': min(r['total_return'] for r in crisis_results.values()),
            'avg_crisis_drawdown': np.mean([r['max_drawdown'] for r in crisis_results.values()]),
            'crisis_survival_rate': sum(r['final_value'] > 0 for r in crisis_results.values()) / len(crisis_results)
        }
        
        return summary
    
    def _generate_parameter_samples(self,
                                  parameter_ranges: Dict[str, Tuple[float, float]],
                                  n_samples: int) -> List[Dict[str, float]]:
        """Generate parameter samples for sensitivity analysis."""
        samples = []
        
        for _ in range(n_samples):
            sample = {}
            for param, (min_val, max_val) in parameter_ranges.items():
                sample[param] = np.random.uniform(min_val, max_val)
            samples.append(sample)
        
        return samples
    
    def _analyze_parameter_sensitivity(self,
                                     results: List[Dict[str, Any]],
                                     parameter_ranges: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
        """Analyze parameter sensitivity from backtest results."""
        # Extract parameters and metrics
        param_names = list(parameter_ranges.keys())
        metrics = ['sharpe_ratio', 'total_return', 'max_drawdown', 'volatility']
        
        sensitivity = {
            'parameter_importance': {},
            'optimal_parameters': {},
            'robustness_score': 0
        }
        
        # Calculate parameter importance using correlation
        for metric in metrics:
            metric_values = [r[metric] for r in results]
            
            importance = {}
            for param in param_names:
                param_values = [r['parameters'][param] for r in results]
                correlation = np.corrcoef(param_values, metric_values)[0, 1]
                importance[param] = abs(correlation)
            
            sensitivity['parameter_importance'][metric] = importance
        
        # Find optimal parameters (highest Sharpe ratio)
        best_result = max(results, key=lambda x: x['sharpe_ratio'])
        sensitivity['optimal_parameters'] = best_result['parameters']
        
        # Calculate robustness score (stability of performance)
        sharpe_values = [r['sharpe_ratio'] for r in results]
        sensitivity['robustness_score'] = 1 - (np.std(sharpe_values) / (np.mean(sharpe_values) + 1e-10))
        
        # Performance distribution
        sensitivity['performance_distribution'] = {
            'sharpe_ratio': {
                'mean': np.mean(sharpe_values),
                'std': np.std(sharpe_values),
                'min': min(sharpe_values),
                'max': max(sharpe_values),
                'percentile_25': np.percentile(sharpe_values, 25),
                'percentile_75': np.percentile(sharpe_values, 75)
            }
        }
        
        return sensitivity
    
    def _analyze_capacity(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze strategy capacity from results at different capital levels."""
        capital_levels = [r['capital'] for r in results]
        sharpe_ratios = [r['sharpe_ratio'] for r in results]
        cost_ratios = [r['cost_ratio'] for r in results]
        
        # Find optimal capacity (where Sharpe ratio starts declining)
        optimal_idx = sharpe_ratios.index(max(sharpe_ratios))
        optimal_capacity = capital_levels[optimal_idx]
        
        # Calculate capacity decay
        if optimal_idx < len(sharpe_ratios) - 1:
            post_optimal_sharpes = sharpe_ratios[optimal_idx:]
            decay_rate = (post_optimal_sharpes[0] - post_optimal_sharpes[-1]) / post_optimal_sharpes[0]
        else:
            decay_rate = 0
        
        analysis = {
            'optimal_capacity': optimal_capacity,
            'capacity_decay_rate': decay_rate,
            'cost_impact': {
                'min_cost_ratio': min(cost_ratios),
                'max_cost_ratio': max(cost_ratios),
                'cost_increase_rate': (cost_ratios[-1] - cost_ratios[0]) / cost_ratios[0]
            },
            'performance_by_capital': results
        }
        
        return analysis
    
    def create_backtest_report(self,
                             results: Dict[str, Any],
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comprehensive backtest report visualization.
        
        Args:
            results: Backtest results
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 24))
        gs = fig.add_gridspec(6, 3, hspace=0.3, wspace=0.3)
        
        # 1. Portfolio value evolution
        if 'portfolio' in results:
            ax1 = fig.add_subplot(gs[0, :])
            portfolio_data = results['portfolio']
            ax1.plot(portfolio_data.index, portfolio_data['value'], linewidth=2)
            ax1.set_title('Portfolio Value Evolution')
            ax1.set_ylabel('Portfolio Value ($)')
            ax1.grid(True, alpha=0.3)
        
        # 2. Scenario comparison (if multi-scenario)
        if 'summary' in results:
            ax2 = fig.add_subplot(gs[1, :])
            
            scenarios = [s for s in results.keys() if s != 'summary']
            metrics = ['total_return', 'sharpe_ratio', 'max_drawdown']
            
            x = np.arange(len(scenarios))
            width = 0.25
            
            for i, metric in enumerate(metrics):
                values = [results[s][metric] for s in scenarios]
                ax2.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
            
            ax2.set_xlabel('Scenario')
            ax2.set_xticks(x + width)
            ax2.set_xticklabels(scenarios, rotation=45)
            ax2.legend()
            ax2.set_title('Performance Across Scenarios')
        
        # 3. Monte Carlo results (if available)
        if 'return_distribution' in results:
            ax3 = fig.add_subplot(gs[2, 0])
            returns = results.get('simulation_returns', [])
            if returns:
                ax3.hist(returns, bins=50, alpha=0.7, density=True)
                ax3.axvline(x=0, color='red', linestyle='--', alpha=0.5)
                ax3.set_title('Monte Carlo Return Distribution')
                ax3.set_xlabel('Total Return')
                ax3.set_ylabel('Density')
        
        # 4. Crisis performance (if available)
        if 'crisis_summary' in results:
            ax4 = fig.add_subplot(gs[2, 1:])
            crisis_data = {k: v for k, v in results.items() 
                          if k not in ['crisis_summary', 'summary']}
            
            if crisis_data:
                crisis_names = list(crisis_data.keys())
                crisis_returns = [crisis_data[c]['total_return'] for c in crisis_names]
                
                colors = ['red' if r < 0 else 'green' for r in crisis_returns]
                ax4.bar(range(len(crisis_names)), crisis_returns, color=colors, alpha=0.7)
                ax4.set_xticks(range(len(crisis_names)))
                ax4.set_xticklabels(crisis_names, rotation=45, ha='right')
                ax4.set_title('Crisis Period Performance')
                ax4.set_ylabel('Total Return')
                ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        # 5. Risk metrics
        if 'volatility' in results:
            ax5 = fig.add_subplot(gs[3, 0])
            
            risk_metrics = {
                'Volatility': results.get('volatility', 0),
                'Max Drawdown': abs(results.get('max_drawdown', 0)),
                'VaR 95%': abs(results.get('var_95', 0)) if 'var_95' in results else 0,
                'CVaR 95%': abs(results.get('cvar_95', 0)) if 'cvar_95' in results else 0
            }
            
            ax5.bar(risk_metrics.keys(), risk_metrics.values(), alpha=0.7)
            ax5.set_title('Risk Metrics')
            ax5.set_ylabel('Value')
            
        # 6. Return metrics
        if 'annual_return' in results:
            ax6 = fig.add_subplot(gs[3, 1])
            
            return_metrics = {
                'Annual Return': results.get('annual_return', 0),
                'Sharpe Ratio': results.get('sharpe_ratio', 0),
                'Sortino Ratio': results.get('sortino_ratio', 0) if 'sortino_ratio' in results else 0,
                'Calmar Ratio': results.get('calmar_ratio', 0) if 'calmar_ratio' in results else 0
            }
            
            ax6.bar(return_metrics.keys(), return_metrics.values(), alpha=0.7, color='green')
            ax6.set_title('Return Metrics')
            ax6.set_ylabel('Value')
        
        # 7. Transaction analysis
        if 'total_costs' in results:
            ax7 = fig.add_subplot(gs[3, 2])
            
            cost_data = {
                'Total Costs': results['total_costs'],
                'Avg Turnover': results.get('turnover', 0),
                'Trade Count': results.get('trade_count', 0) / 100  # Scale for visualization
            }
            
            ax7.bar(cost_data.keys(), cost_data.values(), alpha=0.7, color='orange')
            ax7.set_title('Transaction Analysis')
            ax7.set_ylabel('Value')
        
        # 8. Summary statistics table
        ax8 = fig.add_subplot(gs[4:, :])
        ax8.axis('off')
        
        # Create summary table
        summary_data = []
        if 'summary' in results:
            summary = results['summary']
            for key, value in summary.items():
                if isinstance(value, float):
                    summary_data.append([key.replace('_', ' ').title(), f"{value:.4f}"])
        else:
            # Single backtest summary
            key_metrics = ['total_return', 'annual_return', 'volatility', 'sharpe_ratio', 
                          'max_drawdown', 'total_costs', 'turnover']
            for metric in key_metrics:
                if metric in results:
                    value = results[metric]
                    if isinstance(value, float):
                        summary_data.append([metric.replace('_', ' ').title(), f"{value:.4f}"])
        
        if summary_data:
            table = ax8.table(cellText=summary_data,
                            colLabels=['Metric', 'Value'],
                            cellLoc='left',
                            loc='center',
                            colWidths=[0.3, 0.2])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)
        
        plt.suptitle('Advanced Backtest Report', fontsize=16)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Backtest report saved to {save_path}")
        
        return fig


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create backtest engine
    engine = AdvancedBacktestEngine(initial_capital=1000000)
    
    # Generate sample market data
    np.random.seed(42)
    dates = pd.date_range(start='2018-01-01', end='2023-12-31', freq='D')
    n_assets = 5
    
    # Simulate correlated asset returns
    returns = np.random.multivariate_normal(
        mean=[0.0003] * n_assets,
        cov=np.eye(n_assets) * 0.01**2 + np.ones((n_assets, n_assets)) * 0.005**2,
        size=len(dates)
    )
    
    prices = pd.DataFrame(
        100 * (1 + returns).cumprod(axis=0),
        index=dates,
        columns=[f'Asset_{i}' for i in range(n_assets)]
    )
    
    # Define simple equal-weight strategy
    def equal_weight_strategy(data):
        n_assets = data.shape[1]
        return pd.Series(index=data.columns, data=1/n_assets)
    
    # Run multi-scenario backtest
    print("Running multi-scenario backtest...")
    results = engine.run_multi_scenario_backtest(
        strategy=equal_weight_strategy,
        market_data=prices,
        scenarios=[MarketEnvironment.BULL, MarketEnvironment.BEAR, MarketEnvironment.CRISIS]
    )
    
    print("\nScenario Results:")
    for scenario, result in results.items():
        if scenario != 'summary':
            print(f"{scenario}: Return={result['total_return']:.2%}, Sharpe={result['sharpe_ratio']:.2f}")