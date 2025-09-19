import numpy as np
import pandas as pd
import time
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
import warnings

logger = logging.getLogger(__name__)

class ClassicalOptimizer:
    """
    Classical optimization methods for portfolio optimization.
    
    This class implements various classical optimization methods for 
    portfolio optimization, which can be used for comparison with 
    quantum optimization approaches.
    """
    
    def __init__(self, 
                 returns: np.ndarray, 
                 covariance: np.ndarray, 
                 risk_free_rate: float = 0.02):
        """
        Initialize classical optimizer.
        
        Args:
            returns (np.ndarray): Expected returns for each asset
            covariance (np.ndarray): Covariance matrix of asset returns
            risk_free_rate (float): Risk-free rate (annual)
        """
        self.returns = returns
        self.covariance = covariance
        self.risk_free_rate = risk_free_rate
        self.num_assets = len(returns)
        
        logger.info(f"Initialized ClassicalOptimizer with {self.num_assets} assets")
    
    def solve_markowitz(self, 
                      risk_aversion: Optional[float] = None, 
                      constraints: Optional[Dict] = None,
                      target_return: Optional[float] = None) -> np.ndarray:
        """
        Solve using Markowitz model.
        
        Args:
            risk_aversion (float, optional): Risk aversion parameter
            constraints (Dict, optional): Dictionary of constraints
            target_return (float, optional): Target return constraint
            
        Returns:
            np.ndarray: Optimal portfolio weights
        """
        # Import optimization libraries
        try:
            import cvxpy as cp
        except ImportError:
            logger.error("Could not import cvxpy. Please install with 'pip install cvxpy'")
            # Fall back to scipy
            try:
                from scipy.optimize import minimize
                logger.warning("Using scipy.optimize instead of cvxpy")
                return self._solve_markowitz_scipy(risk_aversion, constraints, target_return)
            except ImportError:
                logger.error("Could not import scipy. Please install with 'pip install scipy'")
                return np.ones(self.num_assets) / self.num_assets  # Equal weights as fallback
        
        # Setup the optimization problem
        w = cp.Variable(self.num_assets)
        
        # Define the objective function based on the problem type
        if risk_aversion is not None:
            # Maximize Sharpe ratio (or utility with risk aversion)
            returns_term = self.returns @ w
            risk_term = cp.quad_form(w, self.covariance)
            objective = cp.Maximize(returns_term - risk_aversion * risk_term)
        elif target_return is not None:
            # Minimize risk subject to target return
            objective = cp.Minimize(cp.quad_form(w, self.covariance))
        else:
            # Default to maximizing Sharpe ratio with risk aversion of 1
            returns_term = self.returns @ w
            risk_term = cp.quad_form(w, self.covariance)
            objective = cp.Maximize(returns_term - risk_term)
        
        # Define constraints
        constraints_list = []
        
        # Budget constraint (sum of weights = 1)
        constraints_list.append(cp.sum(w) == 1)
        
        # Non-negative weights (no short selling by default)
        constraints_list.append(w >= 0)
        
        # Additional constraints if provided
        if constraints is not None:
            # Position constraints (min/max weights)
            if "position" in constraints:
                min_position = constraints["position"].get("min_position", 0.0)
                max_position = constraints["position"].get("max_position", 1.0)
                
                if min_position > 0:
                    constraints_list.append(w >= min_position)
                
                if max_position < 1.0:
                    constraints_list.append(w <= max_position)
            
            # Sector constraints
            if "sector" in constraints:
                sector_mapping = constraints["sector"].get("sector_mapping", {})
                max_sector_exposure = constraints["sector"].get("max_sector_exposure", {})
                asset_names = constraints.get("asset_names", [f"Asset_{i}" for i in range(self.num_assets)])
                
                # Create mapping from asset names to indices
                asset_to_idx = {name: i for i, name in enumerate(asset_names) if i < self.num_assets}
                
                # Group assets by sector
                sector_to_assets = {}
                for asset, sector in sector_mapping.items():
                    if asset in asset_to_idx:
                        if sector not in sector_to_assets:
                            sector_to_assets[sector] = []
                        sector_to_assets[sector].append(asset_to_idx[asset])
                
                # Add sector exposure constraints
                for sector, max_exposure in max_sector_exposure.items():
                    if sector in sector_to_assets:
                        sector_assets = sector_to_assets[sector]
                        if sector_assets:
                            # Sum of weights for assets in this sector <= max_exposure
                            sector_weights = cp.sum([w[i] for i in sector_assets])
                            constraints_list.append(sector_weights <= max_exposure)
            
            # Target return constraint
            if "target_return" in constraints and target_return is None:
                target_return = constraints["target_return"]
        
        # Add target return constraint if specified
        if target_return is not None:
            constraints_list.append(self.returns @ w >= target_return)
        
        # Solve the optimization problem
        try:
            prob = cp.Problem(objective, constraints_list)
            start_time = time.time()
            prob.solve()
            computation_time = time.time() - start_time
            
            if prob.status == "optimal":
                logger.info(f"Markowitz optimization successful in {computation_time:.4f} seconds")
                return w.value
            else:
                logger.warning(f"Markowitz optimization failed with status: {prob.status}")
                return np.ones(self.num_assets) / self.num_assets  # Equal weights as fallback
        except Exception as e:
            logger.error(f"Error solving Markowitz optimization: {e}")
            return np.ones(self.num_assets) / self.num_assets  # Equal weights as fallback
    
    def _solve_markowitz_scipy(self, 
                             risk_aversion: Optional[float] = None, 
                             constraints: Optional[Dict] = None,
                             target_return: Optional[float] = None) -> np.ndarray:
        """
        Solve Markowitz model using scipy.
        
        This is a fallback method when cvxpy is not available.
        
        Args:
            risk_aversion (float, optional): Risk aversion parameter
            constraints (Dict, optional): Dictionary of constraints
            target_return (float, optional): Target return constraint
            
        Returns:
            np.ndarray: Optimal portfolio weights
        """
        from scipy.optimize import minimize
        
        # Define the objective function based on the problem type
        if risk_aversion is not None:
            # Maximize Sharpe ratio (or utility with risk aversion)
            def objective(weights):
                returns = np.sum(self.returns * weights)
                risk = weights.T @ self.covariance @ weights
                return -(returns - risk_aversion * risk)  # Negative because we're minimizing
        elif target_return is not None:
            # Minimize risk subject to target return
            def objective(weights):
                return weights.T @ self.covariance @ weights
        else:
            # Default to maximizing Sharpe ratio with risk aversion of 1
            risk_aversion = 1.0
            def objective(weights):
                returns = np.sum(self.returns * weights)
                risk = weights.T @ self.covariance @ weights
                return -(returns - risk_aversion * risk)  # Negative because we're minimizing
        
        # Initial guess (equal weights)
        initial_weights = np.ones(self.num_assets) / self.num_assets
        
        # Budget constraint (sum of weights = 1)
        budget_constraint = {'type': 'eq', 'fun': lambda weights: np.sum(weights) - 1.0}
        
        # List to hold all constraints
        constraints_list = [budget_constraint]
        
        # Additional constraints if provided
        if constraints is not None and target_return is not None:
            # Target return constraint
            return_constraint = {'type': 'ineq', 'fun': lambda weights: np.sum(self.returns * weights) - target_return}
            constraints_list.append(return_constraint)
        
        # Bounds for weights (default: non-negative)
        min_position = 0.0
        max_position = 1.0
        
        if constraints is not None and "position" in constraints:
            min_position = constraints["position"].get("min_position", 0.0)
            max_position = constraints["position"].get("max_position", 1.0)
        
        bounds = [(min_position, max_position) for _ in range(self.num_assets)]
        
        # Solve the optimization problem
        try:
            start_time = time.time()
            result = minimize(objective, initial_weights, method='SLSQP', 
                            bounds=bounds, constraints=constraints_list)
            computation_time = time.time() - start_time
            
            if result.success:
                logger.info(f"Markowitz optimization successful in {computation_time:.4f} seconds")
                return result.x
            else:
                logger.warning(f"Markowitz optimization failed: {result.message}")
                return initial_weights  # Equal weights as fallback
        except Exception as e:
            logger.error(f"Error solving Markowitz optimization: {e}")
            return initial_weights  # Equal weights as fallback
    
    def solve_hierarchical_risk_parity(self, constraints: Optional[Dict] = None) -> np.ndarray:
        """
        Solve using hierarchical risk parity.
        
        Args:
            constraints (Dict, optional): Dictionary of constraints
            
        Returns:
            np.ndarray: Optimal portfolio weights
        """
        # HRP implementation
        try:
            # Compute the correlation matrix
            corr = self._cov2corr(self.covariance)
            
            # Convert to distance matrix
            distance = np.sqrt((1 - corr) / 2)
            
            # Hierarchical clustering
            try:
                from scipy.cluster.hierarchy import linkage, dendrogram
                from scipy.spatial.distance import squareform
                
                # Convert distance matrix to condensed form
                condensed_dist = squareform(distance)
                
                # Perform hierarchical clustering
                link = linkage(condensed_dist, 'single')
                
                # Get cluster order
                cluster_order = self._get_cluster_order(link)
                
                # Quasi-diagonalization of covariance matrix
                sorted_cov = self.covariance.copy()
                sorted_cov = sorted_cov[cluster_order, :]
                sorted_cov = sorted_cov[:, cluster_order]
                
                # Recursive bisection and weighting
                weights = self._recursive_bisection(sorted_cov)
                
                # Reorder weights to match original order
                original_weights = np.zeros(self.num_assets)
                for i, order_idx in enumerate(cluster_order):
                    original_weights[order_idx] = weights[i]
                
                # Apply constraints (simplified)
                if constraints is not None:
                    # Position constraints
                    if "position" in constraints:
                        min_position = constraints["position"].get("min_position", 0.0)
                        max_position = constraints["position"].get("max_position", 1.0)
                        
                        # Clip weights to min/max positions
                        original_weights = np.clip(original_weights, min_position, max_position)
                        
                        # Normalize to sum to 1
                        if np.sum(original_weights) > 0:
                            original_weights = original_weights / np.sum(original_weights)
                
                logger.info(f"Hierarchical Risk Parity optimization successful")
                return original_weights
            except ImportError:
                logger.error("Could not import scipy.cluster.hierarchy. Using equal weights.")
                return np.ones(self.num_assets) / self.num_assets
        except Exception as e:
            logger.error(f"Error in Hierarchical Risk Parity: {e}")
            return np.ones(self.num_assets) / self.num_assets
    
    def _cov2corr(self, cov: np.ndarray) -> np.ndarray:
        """
        Convert covariance matrix to correlation matrix.
        
        Args:
            cov (np.ndarray): Covariance matrix
            
        Returns:
            np.ndarray: Correlation matrix
        """
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        return corr
    
    def _get_cluster_order(self, link: np.ndarray) -> List[int]:
        """
        Get the order of indices after hierarchical clustering.
        
        Args:
            link (np.ndarray): Linkage matrix from hierarchical clustering
            
        Returns:
            List[int]: Order of indices
        """
        # Number of original observations
        n = link.shape[0] + 1
        
        # Initialize with arange(n)
        order = list(range(n))
        
        # Process each merge in the linkage matrix
        for i in range(link.shape[0]):
            # Get the two clusters being merged
            cluster1 = int(link[i, 0])
            cluster2 = int(link[i, 1])
            
            # If these are original observations, they're just the indices
            # If these are clusters, we need to find all the indices in them
            if cluster1 >= n:
                cluster1_indices = [idx for idx, val in enumerate(order) if val == cluster1 - n]
                for idx in cluster1_indices:
                    order[idx] = i + n
            else:
                for idx, val in enumerate(order):
                    if val == cluster1:
                        order[idx] = i + n
            
            if cluster2 >= n:
                cluster2_indices = [idx for idx, val in enumerate(order) if val == cluster2 - n]
                for idx in cluster2_indices:
                    order[idx] = i + n
            else:
                for idx, val in enumerate(order):
                    if val == cluster2:
                        order[idx] = i + n
        
        # Create a map from the final merged cluster indices to their position in the ordering
        cluster_map = {}
        for i, val in enumerate(order):
            if val not in cluster_map:
                cluster_map[val] = []
            cluster_map[val].append(i)
        
        # Flatten the order
        flat_order = []
        for i in range(2 * n - 2, n - 2, -1):
            if i in cluster_map:
                flat_order.extend(cluster_map[i])
        
        return flat_order
    
    def _recursive_bisection(self, cov: np.ndarray) -> np.ndarray:
        """
        Recursive bisection for hierarchical risk parity.
        
        Args:
            cov (np.ndarray): Covariance matrix (sorted)
            
        Returns:
            np.ndarray: Optimal weights
        """
        # Base case: if we have a single asset, assign weight of 1
        n = cov.shape[0]
        if n == 1:
            return np.array([1.0])
        
        # Split at the middle
        mid = n // 2
        
        # Recurse on each half
        left_weights = self._recursive_bisection(cov[:mid, :mid])
        right_weights = self._recursive_bisection(cov[mid:, mid:])
        
        # Compute variance of each cluster
        var_left = left_weights.T @ cov[:mid, :mid] @ left_weights
        var_right = right_weights.T @ cov[mid:, mid:] @ right_weights
        
        # Combine weights with inverse-variance allocation
        alpha = 1 - var_left / (var_left + var_right)
        
        # Scale the weights
        left_weights = left_weights * alpha
        right_weights = right_weights * (1 - alpha)
        
        # Combine and return
        return np.concatenate([left_weights, right_weights])
    
    def solve_genetic_algorithm(self, 
                             objective: str = "sharpe", 
                             constraints: Optional[Dict] = None,
                             population_size: int = 100,
                             generations: int = 50) -> np.ndarray:
        """
        Solve using genetic algorithm.
        
        Args:
            objective (str): Objective function ("sharpe", "min_risk", "max_return")
            constraints (Dict, optional): Dictionary of constraints
            population_size (int): Population size for genetic algorithm
            generations (int): Number of generations to run
            
        Returns:
            np.ndarray: Optimal portfolio weights
        """
        try:
            # Try to import genetic algorithm modules
            warnings.filterwarnings("ignore")
            from deap import base, creator, tools, algorithms
            import random
            
            # Define evaluation function based on objective
            if objective == "sharpe":
                def evaluate(weights):
                    weights_array = np.array(weights)
                    # Normalize weights to sum to 1
                    weights_array = weights_array / np.sum(weights_array) if np.sum(weights_array) > 0 else weights_array
                    
                    # Calculate portfolio return and risk
                    portfolio_return = np.sum(self.returns * weights_array)
                    portfolio_risk = np.sqrt(weights_array.T @ self.covariance @ weights_array)
                    
                    # Calculate Sharpe ratio (negative because we're minimizing)
                    sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_risk if portfolio_risk > 0 else 0
                    
                    # Apply constraints as penalties
                    penalty = 0
                    if constraints is not None:
                        if "position" in constraints:
                            min_position = constraints["position"].get("min_position", 0.0)
                            max_position = constraints["position"].get("max_position", 1.0)
                            
                            # Penalty for violating position constraints
                            for w in weights_array:
                                if w < min_position:
                                    penalty += (min_position - w) * 100
                                if w > max_position:
                                    penalty += (w - max_position) * 100
                    
                    return (-sharpe_ratio + penalty,)  # Return as tuple for DEAP
                
            elif objective == "min_risk":
                def evaluate(weights):
                    weights_array = np.array(weights)
                    # Normalize weights to sum to 1
                    weights_array = weights_array / np.sum(weights_array) if np.sum(weights_array) > 0 else weights_array
                    
                    # Calculate portfolio risk
                    portfolio_risk = np.sqrt(weights_array.T @ self.covariance @ weights_array)
                    
                    # Apply constraints as penalties
                    penalty = 0
                    if constraints is not None:
                        if "position" in constraints:
                            min_position = constraints["position"].get("min_position", 0.0)
                            max_position = constraints["position"].get("max_position", 1.0)
                            
                            # Penalty for violating position constraints
                            for w in weights_array:
                                if w < min_position:
                                    penalty += (min_position - w) * 100
                                if w > max_position:
                                    penalty += (w - max_position) * 100
                        
                        if "target_return" in constraints:
                            target_return = constraints["target_return"]
                            portfolio_return = np.sum(self.returns * weights_array)
                            
                            # Penalty for not meeting target return
                            if portfolio_return < target_return:
                                penalty += (target_return - portfolio_return) * 100
                    
                    return (portfolio_risk + penalty,)  # Return as tuple for DEAP
                
            elif objective == "max_return":
                def evaluate(weights):
                    weights_array = np.array(weights)
                    # Normalize weights to sum to 1
                    weights_array = weights_array / np.sum(weights_array) if np.sum(weights_array) > 0 else weights_array
                    
                    # Calculate portfolio return
                    portfolio_return = np.sum(self.returns * weights_array)
                    
                    # Apply constraints as penalties
                    penalty = 0
                    if constraints is not None:
                        if "position" in constraints:
                            min_position = constraints["position"].get("min_position", 0.0)
                            max_position = constraints["position"].get("max_position", 1.0)
                            
                            # Penalty for violating position constraints
                            for w in weights_array:
                                if w < min_position:
                                    penalty += (min_position - w) * 100
                                if w > max_position:
                                    penalty += (w - max_position) * 100
                    
                    return (-portfolio_return + penalty,)  # Negative because we're minimizing
            
            else:
                logger.warning(f"Unknown objective: {objective}. Using Sharpe ratio.")
                return self.solve_genetic_algorithm(objective="sharpe", constraints=constraints,
                                                population_size=population_size, generations=generations)
            
            # Set up genetic algorithm
            creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
            creator.create("Individual", list, fitness=creator.FitnessMin)
            
            toolbox = base.Toolbox()
            
            # Define gene (weight) parameters
            min_position = 0.0
            max_position = 1.0
            if constraints is not None and "position" in constraints:
                min_position = constraints["position"].get("min_position", 0.0)
                max_position = constraints["position"].get("max_position", 1.0)
            
            # Register gene and individual creation
            toolbox.register("attr_float", random.uniform, min_position, max_position)
            toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=self.num_assets)
            toolbox.register("population", tools.initRepeat, list, toolbox.individual)
            
            # Register evaluation, selection, and genetic operators
            toolbox.register("evaluate", evaluate)
            toolbox.register("mate", tools.cxBlend, alpha=0.5)
            toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpct=0.2)
            toolbox.register("select", tools.selTournament, tournsize=3)
            
            # Create initial population
            pop = toolbox.population(n=population_size)
            
            # Normalize weights in initial population
            for ind in pop:
                total = sum(ind)
                if total > 0:
                    for i in range(len(ind)):
                        ind[i] = ind[i] / total
            
            # Algorithm statistics
            stats = tools.Statistics(lambda ind: ind.fitness.values)
            stats.register("min", np.min)
            stats.register("avg", np.mean)
            
            # Run the genetic algorithm
            start_time = time.time()
            pop, logbook = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2, 
                                           ngen=generations, stats=stats, verbose=False)
            computation_time = time.time() - start_time
            
            # Get the best individual
            best_ind = tools.selBest(pop, 1)[0]
            
            # Normalize the weights
            best_weights = np.array(best_ind)
            best_weights = best_weights / np.sum(best_weights) if np.sum(best_weights) > 0 else best_weights
            
            logger.info(f"Genetic algorithm optimization completed in {computation_time:.4f} seconds")
            
            return best_weights
        
        except ImportError:
            logger.error("Could not import DEAP. Please install with 'pip install deap'")
            return np.ones(self.num_assets) / self.num_assets  # Equal weights as fallback
        
        except Exception as e:
            logger.error(f"Error in genetic algorithm optimization: {e}")
            return np.ones(self.num_assets) / self.num_assets  # Equal weights as fallback
    
    def performance_comparison(self, methods: List[str], constraints: Optional[Dict] = None) -> pd.DataFrame:
        """
        Compare performance of optimization methods.
        
        Args:
            methods (List[str]): List of methods to compare
            constraints (Dict, optional): Dictionary of constraints
            
        Returns:
            pd.DataFrame: Comparison metrics
        """
        results = {}
        
        # Define methods to test
        method_funcs = {
            "markowitz": lambda: self.solve_markowitz(risk_aversion=1.0, constraints=constraints),
            "min_risk": lambda: self.solve_markowitz(risk_aversion=None, constraints=constraints, target_return=np.median(self.returns)),
            "hrp": lambda: self.solve_hierarchical_risk_parity(constraints=constraints),
            "genetic": lambda: self.solve_genetic_algorithm(objective="sharpe", constraints=constraints, population_size=50, generations=30),
            "equal": lambda: np.ones(self.num_assets) / self.num_assets
        }
        
        # Test each method
        for method in methods:
            if method in method_funcs:
                try:
                    start_time = time.time()
                    weights = method_funcs[method]()
                    computation_time = time.time() - start_time
                    
                    # Calculate performance metrics
                    portfolio_return = np.sum(self.returns * weights)
                    portfolio_risk = np.sqrt(weights.T @ self.covariance @ weights)
                    sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_risk if portfolio_risk > 0 else 0
                    
                    # Count number of assets with significant weights
                    significant_threshold = 0.01  # 1% or more
                    num_significant_assets = np.sum(weights > significant_threshold)
                    
                    results[method] = {
                        "weights": weights,
                        "return": portfolio_return,
                        "risk": portfolio_risk,
                        "sharpe_ratio": sharpe_ratio,
                        "computation_time": computation_time,
                        "num_significant_assets": num_significant_assets
                    }
                except Exception as e:
                    logger.error(f"Error comparing method {method}: {e}")
                    results[method] = {
                        "weights": np.ones(self.num_assets) / self.num_assets,
                        "return": np.mean(self.returns),
                        "risk": np.sqrt(np.mean(np.diag(self.covariance))),
                        "sharpe_ratio": 0,
                        "computation_time": 0,
                        "num_significant_assets": self.num_assets
                    }
            else:
                logger.warning(f"Unknown method: {method}")
        
        # Convert to DataFrame
        metrics_df = pd.DataFrame({
            method: {
                "Return": results[method]["return"],
                "Risk": results[method]["risk"],
                "Sharpe Ratio": results[method]["sharpe_ratio"],
                "Computation Time (s)": results[method]["computation_time"],
                "Significant Assets": results[method]["num_significant_assets"]
            }
            for method in results
        })
        
        return metrics_df


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Test the classical optimizer
    np.random.seed(42)
    
    # Generate sample data
    num_assets = 10
    returns = np.random.normal(0.1, 0.05, num_assets)  # Expected returns around 10%
    cov_matrix = np.random.normal(0.0, 0.01, (num_assets, num_assets))
    cov_matrix = cov_matrix.T @ cov_matrix  # Ensure positive semi-definite
    np.fill_diagonal(cov_matrix, np.random.uniform(0.01, 0.05, num_assets))  # Set diagonal elements
    
    # Initialize optimizer
    optimizer = ClassicalOptimizer(returns, cov_matrix, risk_free_rate=0.02)
    
    # Test Markowitz optimization
    markowitz_weights = optimizer.solve_markowitz(risk_aversion=1.0)
    print(f"Markowitz weights: {markowitz_weights}")
    print(f"Sum of weights: {np.sum(markowitz_weights)}")
    
    # Test hierarchical risk parity optimization
    hrp_weights = optimizer.solve_hierarchical_risk_parity()
    print(f"HRP weights: {hrp_weights}")
    print(f"Sum of weights: {np.sum(hrp_weights)}")
    
    # Test genetic algorithm optimization
    ga_weights = optimizer.solve_genetic_algorithm(objective="sharpe", population_size=50, generations=10)
    print(f"GA weights: {ga_weights}")
    print(f"Sum of weights: {np.sum(ga_weights)}")
    
    # Compare methods
    comparison = optimizer.performance_comparison(
        methods=["markowitz", "hrp", "genetic", "equal"]
    )
    print("\nMethod comparison:")
    print(comparison)