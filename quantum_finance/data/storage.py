import os
import pymongo
import pandas as pd
import numpy as np
import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Union, Optional, Any

# Set up logging
logger = logging.getLogger(__name__)

class DatabaseHandler(ABC):
    """
    Abstract base class for database operations.
    
    This class provides a common interface for storing and retrieving financial data,
    with implementations for different database types.
    """
    
    def __init__(self, db_uri: str, db_name: str):
        """
        Initialize database handler.
        
        Args:
            db_uri (str): Database connection URI
            db_name (str): Database name
        """
        self.db_uri = db_uri
        self.db_name = db_name
        self.client = None
        self.db = None
        
        # Initialize connection
        self._connect()
        
        logger.info(f"Initialized {self.__class__.__name__} for database '{db_name}'")
    
    @abstractmethod
    def _connect(self):
        """
        Establish connection to the database.
        To be implemented by subclasses.
        """
        pass
    
    @abstractmethod
    def save_data(self, data: pd.DataFrame, collection: str) -> bool:
        """
        Save data to database.
        
        Args:
            data (pd.DataFrame): Data to save
            collection (str): Collection/table name
            
        Returns:
            bool: Success status
        """
        pass
    
    @abstractmethod
    def load_data(self, collection: str, query: dict = {}) -> pd.DataFrame:
        """
        Load data from database.
        
        Args:
            collection (str): Collection/table name
            query (dict): Query parameters
            
        Returns:
            pd.DataFrame: Retrieved data
        """
        pass
    
    @abstractmethod
    def delete_data(self, collection: str, query: dict) -> bool:
        """
        Delete data from database.
        
        Args:
            collection (str): Collection/table name
            query (dict): Query to identify records to delete
            
        Returns:
            bool: Success status
        """
        pass
    
    @abstractmethod
    def list_collections(self) -> List[str]:
        """
        List all collections/tables in the database.
        
        Returns:
            List[str]: Collection names
        """
        pass
    
    def close(self):
        """
        Close database connection.
        """
        if self.client:
            try:
                self.client.close()
                logger.info("Database connection closed")
            except Exception as e:
                logger.error(f"Error closing database connection: {e}")


class MongoDBHandler(DatabaseHandler):
    """
    MongoDB implementation of database handler.
    """
    
    def _connect(self):
        """
        Establish connection to MongoDB.
        """
        try:
            self.client = pymongo.MongoClient(self.db_uri)
            self.db = self.client[self.db_name]
            logger.info(f"Connected to MongoDB database '{self.db_name}'")
        except Exception as e:
            logger.error(f"Error connecting to MongoDB: {e}")
            self.client = None
            self.db = None
    
    def save_data(self, data: pd.DataFrame, collection: str) -> bool:
        """
        Save DataFrame to MongoDB collection.
        
        Args:
            data (pd.DataFrame): Data to save
            collection (str): Collection name
            
        Returns:
            bool: Success status
        """
        if self.db is None:
            logger.error("Database connection not established")
            return False
        
        if data is None or data.empty:
            logger.warning("No data to save")
            return False
        
        try:
            # Reset index if it's not the default RangeIndex
            if not isinstance(data.index, pd.RangeIndex):
                # If index is DatetimeIndex, convert to string representation
                if isinstance(data.index, pd.DatetimeIndex):
                    data = data.reset_index()
                    data['index'] = data['index'].astype(str)
                else:
                    data = data.reset_index()
            
            # Convert DataFrame to dictionary records
            records = data.to_dict('records')
            
            # Insert records
            collection_obj = self.db[collection]
            result = collection_obj.insert_many(records)
            
            logger.info(f"Saved {len(result.inserted_ids)} records to collection '{collection}'")
            return True
        except Exception as e:
            logger.error(f"Error saving data to MongoDB: {e}")
            return False
    
    def load_data(self, collection: str, query: dict = {}) -> pd.DataFrame:
        """
        Load data from MongoDB collection.
        
        Args:
            collection (str): Collection name
            query (dict): MongoDB query
            
        Returns:
            pd.DataFrame: Retrieved data
        """
        if self.db is None:
            logger.error("Database connection not established")
            return pd.DataFrame()
        
        try:
            # Get collection
            collection_obj = self.db[collection]
            
            # Execute query
            cursor = collection_obj.find(query)
            
            # Convert to DataFrame
            data = pd.DataFrame(list(cursor))
            
            # Handle empty results
            if data.empty:
                logger.warning(f"No data found in collection '{collection}' for query: {query}")
                return pd.DataFrame()
            
            # Handle MongoDB _id column
            if '_id' in data.columns:
                data = data.drop('_id', axis=1)
            
            # Check if 'index' column should be set as index
            if 'index' in data.columns:
                # Try to convert to datetime if it looks like a date
                try:
                    data['index'] = pd.to_datetime(data['index'])
                    data = data.set_index('index')
                except:
                    # If conversion fails, just set as regular index
                    data = data.set_index('index')
            
            logger.info(f"Loaded {len(data)} records from collection '{collection}'")
            return data
        except Exception as e:
            logger.error(f"Error loading data from MongoDB: {e}")
            return pd.DataFrame()
    
    def delete_data(self, collection: str, query: dict) -> bool:
        """
        Delete data from MongoDB collection.
        
        Args:
            collection (str): Collection name
            query (dict): Query to identify records to delete
            
        Returns:
            bool: Success status
        """
        if self.db is None:
            logger.error("Database connection not established")
            return False
        
        try:
            # Get collection
            collection_obj = self.db[collection]
            
            # Execute delete
            result = collection_obj.delete_many(query)
            
            logger.info(f"Deleted {result.deleted_count} records from collection '{collection}'")
            return True
        except Exception as e:
            logger.error(f"Error deleting data from MongoDB: {e}")
            return False
    
    def list_collections(self) -> List[str]:
        """
        List all collections in the MongoDB database.
        
        Returns:
            List[str]: Collection names
        """
        if self.db is None:
            logger.error("Database connection not established")
            return []
        
        try:
            collections = self.db.list_collection_names()
            return collections
        except Exception as e:
            logger.error(f"Error listing MongoDB collections: {e}")
            return []


class CSVStorageHandler:
    """
    Simple storage handler that uses CSV files for storage.
    
    This is a fallback option when no database is available.
    """
    
    def __init__(self, storage_dir: str = "./data/storage"):
        """
        Initialize CSV storage handler.
        
        Args:
            storage_dir (str): Directory for storing CSV files
        """
        self.storage_dir = storage_dir
        if not os.path.exists(storage_dir):
            os.makedirs(storage_dir)
        self.metadata_dir = os.path.join(storage_dir, "_metadata")
        if not os.path.exists(self.metadata_dir):
            os.makedirs(self.metadata_dir)
        logger.info(f"Initialized CSVStorageHandler with storage at {storage_dir}")
    
    def _get_collection_path(self, collection: str) -> str:
        """
        Get path for collection CSV file.
        
        Args:
            collection (str): Collection name
            
        Returns:
            str: Path to CSV file
        """
        return os.path.join(self.storage_dir, f"{collection}.csv")
    
    def _get_metadata_path(self, collection: str) -> str:
        return os.path.join(self.metadata_dir, f"{collection}_metadata.json")
    
    def save_data(self, data: pd.DataFrame, collection: str, metadata: Dict = None) -> bool:
        """
        Save DataFrame to CSV file.
        
        Args:
            data (pd.DataFrame): Data to save
            collection (str): Collection name (used as file name)
            metadata (Dict): Metadata for the data
            
        Returns:
            bool: Success status
        """
        if data is None or data.empty:
            logger.warning("No data to save")
            return False
        
        try:
            file_path = self._get_collection_path(collection)
            # MultiIndex対応: フラット化
            if isinstance(data.columns, pd.MultiIndex):
                data = data.copy()
                data.columns = ['_'.join(map(str, col)).strip() for col in data.columns]
            data.to_csv(file_path)
            # メタデータ保存
            meta = {
                'timestamp': datetime.now().isoformat(),
                'row_count': len(data),
                'columns': list(data.columns)
            }
            if metadata:
                meta.update(metadata)
            with open(self._get_metadata_path(collection), 'w') as f:
                json.dump(meta, f, indent=2)
            logger.info(f"Saved {len(data)} records to '{file_path}'")
            return True
        except Exception as e:
            logger.error(f"Error saving data: {e}")
            return False
    
    def append_data(self, data: pd.DataFrame, collection: str, unique_columns: List[str] = None) -> bool:
        """
        Append data to CSV file.
        
        Args:
            data (pd.DataFrame): Data to append
            collection (str): Collection name (used as file name)
            unique_columns (List[str]): Columns to use for deduplication
            
        Returns:
            bool: Success status
        """
        if data is None or data.empty:
            logger.warning("No data to append")
            return False
        try:
            file_path = self._get_collection_path(collection)
            # MultiIndex対応: フラット化
            if isinstance(data.columns, pd.MultiIndex):
                data = data.copy()
                data.columns = ['_'.join(map(str, col)).strip() for col in data.columns]
            # 既存データの読み込み
            if os.path.exists(file_path):
                existing_data = pd.read_csv(file_path, index_col=0)
                if unique_columns:
                    # 重複排除
                    valid_unique_columns = [col for col in unique_columns if col in existing_data.columns and col in data.columns]
                    if not valid_unique_columns:
                        logger.warning("No valid unique columns found for deduplication. Appending all data.")
                        combined_data = pd.concat([existing_data, data], ignore_index=True)
                    else:
                        merged = pd.merge(data, existing_data, on=valid_unique_columns, how='left', indicator=True)
                        new_data = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])
                        if not new_data.empty:
                            combined_data = pd.concat([existing_data, new_data], ignore_index=True)
                            logger.info(f"Appending {len(new_data)} new records after deduplication")
                        else:
                            logger.info("No new records to append after deduplication")
                            combined_data = existing_data
                else:
                    combined_data = pd.concat([existing_data, data], ignore_index=True)
                    logger.info(f"Appending {len(data)} records")
            else:
                combined_data = data
            combined_data.to_csv(file_path)
            # メタデータ更新
            meta = {
                'timestamp': datetime.now().isoformat(),
                'updated_by': 'CSVStorageHandler.append_data',
                'row_count': len(combined_data),
                'columns': list(combined_data.columns)
            }
            with open(self._get_metadata_path(collection), 'w') as f:
                json.dump(meta, f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Error appending data: {e}")
            return False
    
    def get_metadata(self, collection: str) -> Optional[Dict]:
        """
        Get metadata for a collection.
        
        Args:
            collection (str): Collection name
            
        Returns:
            Optional[Dict]: Metadata for the collection
        """
        meta_path = self._get_metadata_path(collection)
        if not os.path.exists(meta_path):
            return None
        try:
            with open(meta_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading metadata: {e}")
            return None
    
    def load_data(self, collection: str, query: dict = {}) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            collection (str): Collection name (used as file name)
            query (dict): Simple query parameters (only basic filtering supported)
            
        Returns:
            pd.DataFrame: Retrieved data
        """
        try:
            # Get file path
            file_path = self._get_collection_path(collection)
            
            # Check if file exists
            if not os.path.exists(file_path):
                logger.warning(f"Collection '{collection}' not found")
                return pd.DataFrame()
            
            # Load CSV
            data = pd.read_csv(file_path, index_col=0)
            
            # Apply simple filtering if query provided
            if query:
                for key, value in query.items():
                    if key in data.columns:
                        data = data[data[key] == value]
            
            logger.info(f"Loaded {len(data)} records from collection '{collection}'")
            return data
        except Exception as e:
            logger.error(f"Error loading data from CSV: {e}")
            return pd.DataFrame()
    
    def delete_data(self, collection: str, query: dict = {}) -> bool:
        """
        Delete data from CSV file.
        
        Args:
            collection (str): Collection name (used as file name)
            query (dict): Simple query parameters (only basic filtering supported)
            
        Returns:
            bool: Success status
        """
        try:
            # Get file path
            file_path = self._get_collection_path(collection)
            
            # Check if file exists
            if not os.path.exists(file_path):
                logger.warning(f"Collection '{collection}' not found")
                return False
            
            # If query is empty and file exists, delete the file
            if not query:
                os.remove(file_path)
                logger.info(f"Deleted collection '{collection}'")
                return True
            
            # Otherwise, load, filter, and save
            data = pd.read_csv(file_path, index_col=0)
            original_len = len(data)
            
            # Apply filtering
            mask = pd.Series(True, index=data.index)
            for key, value in query.items():
                if key in data.columns:
                    mask = mask & (data[key] == value)
            
            # Keep rows that don't match the query
            data = data[~mask]
            deleted_count = original_len - len(data)
            
            # Save filtered data back
            data.to_csv(file_path)
            
            logger.info(f"Deleted {deleted_count} records from collection '{collection}'")
            return True
        except Exception as e:
            logger.error(f"Error deleting data from CSV: {e}")
            return False
    
    def list_collections(self) -> List[str]:
        """
        List all collections (CSV files) in the storage directory.
        
        Returns:
            List[str]: Collection names
        """
        try:
            csv_files = [f.replace('.csv', '') for f in os.listdir(self.storage_dir) 
                       if f.endswith('.csv')]
            return csv_files
        except Exception as e:
            logger.error(f"Error listing CSV collections: {e}")
            return []


class StorageFactory:
    """
    Factory class for creating storage handlers.
    """
    
    @staticmethod
    def get_handler(storage_type: str, **kwargs) -> Union[DatabaseHandler, CSVStorageHandler]:
        """
        Get appropriate storage handler based on type.
        
        Args:
            storage_type (str): Storage type ('mongodb', 'csv')
            **kwargs: Additional parameters for the storage handler
            
        Returns:
            Storage handler instance
        """
        if storage_type.lower() == 'mongodb':
            required_params = ['db_uri', 'db_name']
            for param in required_params:
                if param not in kwargs:
                    logger.error(f"Missing required parameter '{param}' for MongoDB handler")
                    logger.warning("Falling back to CSV storage")
                    return CSVStorageHandler()
            
            return MongoDBHandler(db_uri=kwargs['db_uri'], db_name=kwargs['db_name'])
        
        elif storage_type.lower() == 'csv':
            storage_dir = kwargs.get('storage_dir', './data/storage')
            return CSVStorageHandler(storage_dir=storage_dir)
        
        else:
            logger.warning(f"Unknown storage type: {storage_type}")
            logger.warning("Falling back to CSV storage")
            return CSVStorageHandler()


# Example usage
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create sample data
    import numpy as np
    
    dates = pd.date_range(start='2022-01-01', periods=10, freq='D')
    data = pd.DataFrame({
        'value': np.random.randn(10),
        'category': np.random.choice(['A', 'B', 'C'], 10)
    }, index=dates)
    
    print("Sample data:")
    print(data)
    
    # Test CSV storage
    csv_handler = CSVStorageHandler(storage_dir='./test_storage')
    
    # Save data
    success = csv_handler.save_data(data, 'test_collection')
    print(f"CSV save success: {success}")
    
    # Load data
    loaded_data = csv_handler.load_data('test_collection')
    print("Loaded data:")
    print(loaded_data)
    
    # List collections
    collections = csv_handler.list_collections()
    print(f"Collections: {collections}")