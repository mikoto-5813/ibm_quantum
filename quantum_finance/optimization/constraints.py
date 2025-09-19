import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

class ConstraintHandler:
    """
    Manage portfolio constraints for optimization.
    
    This class provides methods to create various constraints for
    portfolio optimization problems, including budget, cardinality,
    sector, and position constraints.
    """
    
    def create_budget_constraint(self, 
                               num_assets: int, 
                               target_sum: float = 1.0) -> Dict:
        """
        Create budget constraint (sum of weights = target_sum).
        
        Args:
            num_assets (int): Number of assets in portfolio
            target_sum (float): Target sum of weights (usually 1.0)
            
        Returns:
            Dict: Budget constraint dictionary
        """
        logger.info(f"Creating budget constraint with target sum {target_sum}")
        
        return {
            "type": "budget",
            "target_sum": target_sum
        }
    
    def create_cardinality_constraint(self, 
                                   num_assets: int, 
                                   max_assets: int) -> Dict:
        """
        Create cardinality constraint (limit number of assets).
        
        Args:
            num_assets (int): Total number of assets
            max_assets (int): Maximum number of assets to include
            
        Returns:
            Dict: Cardinality constraint dictionary
        """
        # Validate inputs
        if max_assets <= 0 or max_assets > num_assets:
            logger.warning(f"Invalid max_assets ({max_assets}). Setting to {num_assets // 2}")
            max_assets = max(1, num_assets // 2)
        
        logger.info(f"Creating cardinality constraint with max assets {max_assets}")
        
        return {
            "type": "cardinality",
            "max_assets": max_assets
        }
    
    def create_sector_constraint(self, 
                              sector_mapping: Dict[str, str], 
                              max_sector_exposure: Dict[str, float]) -> Dict:
        """
        Create sector constraint (limit exposure per sector).
        
        Args:
            sector_mapping (Dict[str, str]): Mapping of asset names to sectors
            max_sector_exposure (Dict[str, float]): Maximum exposure per sector
            
        Returns:
            Dict: Sector constraint dictionary
        """
        # Validate inputs
        if not sector_mapping:
            logger.warning("Empty sector mapping provided")
            return {}
        
        if not max_sector_exposure:
            logger.warning("No sector exposure limits provided")
            return {}
        
        # Get unique sectors
        unique_sectors = set(sector_mapping.values())
        
        # Ensure all sectors have exposure limits
        for sector in unique_sectors:
            if sector not in max_sector_exposure:
                logger.warning(f"No exposure limit provided for sector {sector}. Setting to 1.0")
                max_sector_exposure[sector] = 1.0
        
        logger.info(f"Creating sector constraint with {len(unique_sectors)} sectors")
        
        return {
            "type": "sector",
            "sector_mapping": sector_mapping,
            "max_sector_exposure": max_sector_exposure
        }
    
    def create_position_constraint(self, 
                                num_assets: int, 
                                min_position: float = 0.0, 
                                max_position: float = 0.2) -> Dict:
        """
        Create position constraint (min/max weight per asset).
        
        Args:
            num_assets (int): Number of assets in portfolio
            min_position (float): Minimum weight per asset (e.g., 0.01 for 1%)
            max_position (float): Maximum weight per asset (e.g., 0.2 for 20%)
            
        Returns:
            Dict: Position constraint dictionary
        """
        # Validate inputs
        if min_position < 0:
            logger.warning(f"Invalid min_position ({min_position}). Setting to 0.0")
            min_position = 0.0
        
        if max_position <= min_position:
            logger.warning(f"Invalid max_position ({max_position} <= {min_position}). Setting to {min_position + 0.1}")
            max_position = min_position + 0.1
        
        if max_position > 1.0:
            logger.warning(f"Invalid max_position ({max_position} > 1.0). Setting to 1.0")
            max_position = 1.0
        
        # Check if constraints are feasible
        if num_assets * min_position > 1.0:
            logger.warning(f"Minimum position constraint ({min_position}) not feasible with {num_assets} assets")
            logger.warning(f"Setting min_position to {1.0 / (num_assets * 2)}")
            min_position = 1.0 / (num_assets * 2)
        
        if max_position < 1.0 / num_assets:
            logger.warning(f"Maximum position constraint ({max_position}) not feasible with {num_assets} assets")
            logger.warning(f"Setting max_position to {2.0 / num_assets}")
            max_position = 2.0 / num_assets
        
        logger.info(f"Creating position constraint with min={min_position:.4f}, max={max_position:.4f}")
        
        return {
            "type": "position",
            "min_position": min_position,
            "max_position": max_position
        }
    
    def combine_constraints(self, constraints_list: List[Dict]) -> Dict:
        """
        Combine multiple constraints into a single dictionary.
        
        Args:
            constraints_list (List[Dict]): List of constraint dictionaries
            
        Returns:
            Dict: Combined constraints dictionary
        """
        combined = {}
        
        for constraint in constraints_list:
            constraint_type = constraint.get("type")
            if constraint_type:
                combined[constraint_type] = constraint
            else:
                # If no type is specified, merge all keys
                for key, value in constraint.items():
                    combined[key] = value
        
        logger.info(f"Combined {len(constraints_list)} constraints")
        
        return combined
    
    def validate_constraints(self, constraints: Dict, num_assets: int) -> bool:
        """
        Validate that constraints are feasible.
        
        Args:
            constraints (Dict): Constraints dictionary
            num_assets (int): Number of assets in portfolio
            
        Returns:
            bool: True if constraints are feasible, False otherwise
        """
        # Check budget constraint
        if "budget" in constraints:
            target_sum = constraints["budget"].get("target_sum", 1.0)
            if target_sum <= 0:
                logger.error(f"Invalid budget constraint: target_sum={target_sum} must be positive")
                return False
        
        # Check cardinality constraint
        if "cardinality" in constraints:
            max_assets = constraints["cardinality"].get("max_assets", num_assets)
            if max_assets <= 0 or max_assets > num_assets:
                logger.error(f"Invalid cardinality constraint: max_assets={max_assets} must be between 1 and {num_assets}")
                return False
        
        # Check position constraints
        if "position" in constraints:
            min_position = constraints["position"].get("min_position", 0.0)
            max_position = constraints["position"].get("max_position", 1.0)
            
            if min_position < 0 or min_position > max_position:
                logger.error(f"Invalid position constraint: min_position={min_position} must be non-negative and <= max_position")
                return False
            
            if max_position > 1.0:
                logger.error(f"Invalid position constraint: max_position={max_position} must be <= 1.0")
                return False
            
            # Check if constraints are feasible together
            if "cardinality" in constraints:
                max_assets = constraints["cardinality"].get("max_assets", num_assets)
                if max_assets * max_position < 1.0:
                    logger.error(f"Infeasible constraints: max_assets={max_assets} * max_position={max_position} < 1.0")
                    return False
            else:
                if num_assets * min_position > 1.0:
                    logger.error(f"Infeasible constraints: {num_assets} assets * min_position={min_position} > 1.0")
                    return False
        
        # Check sector constraints
        if "sector" in constraints:
            sector_mapping = constraints["sector"].get("sector_mapping", {})
            max_sector_exposure = constraints["sector"].get("max_sector_exposure", {})
            
            # Check if we have at least one sector
            if not sector_mapping or not max_sector_exposure:
                logger.error("Invalid sector constraint: empty sector_mapping or max_sector_exposure")
                return False
            
            # Check if all exposures are valid
            for sector, exposure in max_sector_exposure.items():
                if exposure <= 0 or exposure > 1.0:
                    logger.error(f"Invalid sector exposure for {sector}: {exposure} must be between 0 and 1.0")
                    return False
            
            # Check if all assets are mapped (not strictly required)
            assets_in_mapping = set(sector_mapping.keys())
            if not assets_in_mapping:
                logger.warning("No assets mapped to sectors")
        
        return True


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Test the constraint handler
    handler = ConstraintHandler()
    
    # Create individual constraints
    num_assets = 10
    
    budget_constraint = handler.create_budget_constraint(num_assets)
    cardinality_constraint = handler.create_cardinality_constraint(num_assets, max_assets=5)
    
    sector_mapping = {
        "AAPL": "Technology",
        "MSFT": "Technology",
        "GOOGL": "Technology",
        "AMZN": "Consumer",
        "JPM": "Finance",
        "BAC": "Finance",
        "PFE": "Healthcare",
        "JNJ": "Healthcare",
        "XOM": "Energy",
        "CVX": "Energy"
    }
    
    max_sector_exposure = {
        "Technology": 0.3,
        "Consumer": 0.2,
        "Finance": 0.25,
        "Healthcare": 0.2,
        "Energy": 0.15
    }
    
    sector_constraint = handler.create_sector_constraint(sector_mapping, max_sector_exposure)
    position_constraint = handler.create_position_constraint(num_assets, min_position=0.05, max_position=0.2)
    
    # Combine constraints
    constraints = handler.combine_constraints([
        budget_constraint,
        cardinality_constraint,
        sector_constraint,
        position_constraint
    ])
    
    # Add asset names for reference
    constraints["asset_names"] = list(sector_mapping.keys())
    
    # Validate constraints
    is_valid = handler.validate_constraints(constraints, num_assets)
    print(f"Constraints valid: {is_valid}")
    
    # Print combined constraints
    print("\nCombined constraints:")
    for key, value in constraints.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for subkey, subvalue in value.items():
                if isinstance(subvalue, dict) and len(subvalue) > 5:
                    print(f"  {subkey}: {type(subvalue).__name__} with {len(subvalue)} items")
                else:
                    print(f"  {subkey}: {subvalue}")
        else:
            print(f"{key}: {value}")