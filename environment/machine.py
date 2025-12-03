"""
Machine class for FJSP environment
Implements machine degradation, failure probability, and maintenance operations
"""

import numpy as np
from typing import Optional


class Machine:
    """
    Represents a machine in the flexible job shop
    
    Attributes:
        machine_id (int): Unique identifier for the machine
        stage (int): Which stage/operation this machine belongs to
        processing_cost (float): Cost per time unit when processing
        degradation_state (float): Current degradation level [0, 1]
        is_available (bool): Whether machine is currently available
        current_job (Optional[int]): ID of job currently being processed
        remaining_time (float): Remaining processing time for current job
        total_processing_time (float): Cumulative processing time
        total_idle_time (float): Cumulative idle time
        num_maintenances (int): Total number of maintenances performed
        num_pm (int): Number of preventive maintenances
        num_om (int): Number of opportunistic maintenances
        num_failures (int): Number of failures occurred
        last_maintenance_time (float): Time of last maintenance
    """
    
    def __init__(
        self,
        machine_id: int,
        stage: int,
        processing_cost: float,
        degradation_rate: float = 0.001,
        usage_factor: float = 1.5,
        failure_threshold: float = 0.9,
        initial_degradation: float = 0.1
    ):
        """
        Initialize a machine
        
        Args:
            machine_id: Unique identifier
            stage: Stage/operation number this machine belongs to
            processing_cost: Cost per time unit (yuan/time unit)
            degradation_rate: Base degradation rate per time unit
            usage_factor: Multiplier for degradation when in use
            failure_threshold: Degradation level at which failure becomes likely
            initial_degradation: Initial degradation state
        """
        self.machine_id = machine_id
        self.stage = stage
        self.processing_cost = processing_cost
        
        # Degradation parameters
        self.degradation_rate = degradation_rate
        self.usage_factor = usage_factor
        self.failure_threshold = failure_threshold
        
        # State variables
        self.degradation_state = initial_degradation
        self.is_available = True
        self.current_job = None
        self.remaining_time = 0.0
        
        # Statistics
        self.total_processing_time = 0.0
        self.total_idle_time = 0.0
        self.num_maintenances = 0
        self.num_pm = 0
        self.num_om = 0
        self.num_failures = 0
        self.last_maintenance_time = 0.0
    
    def update_degradation(self, time_delta: float, is_processing: bool = False):
        """
        Update machine degradation state
        
        Args:
            time_delta: Time elapsed since last update
            is_processing: Whether machine is currently processing a job
        """
        if is_processing:
            # Degradation is faster when machine is in use
            degradation = self.degradation_rate * self.usage_factor * time_delta
        else:
            # Degradation continues even when idle (but slower)
            degradation = self.degradation_rate * time_delta
        
        self.degradation_state = min(1.0, self.degradation_state + degradation)
    
    def calculate_failure_probability(self) -> float:
        """
        Calculate failure probability based on degradation state
        Uses exponential model: P_failure = 1 - exp(-λ * degradation^2)
        
        Returns:
            Probability of failure [0, 1]
        """
        # Exponential model with quadratic degradation term
        # This makes failure probability increase dramatically as degradation approaches 1
        lambda_param = 5.0  # Controls how quickly probability increases
        prob = 1.0 - np.exp(-lambda_param * (self.degradation_state ** 2))
        return prob
    
    def check_failure(self) -> bool:
        """
        Check if machine fails based on current degradation state
        
        Returns:
            True if failure occurs, False otherwise
        """
        if self.degradation_state >= self.failure_threshold:
            prob = self.calculate_failure_probability()
            if np.random.random() < prob:
                self.num_failures += 1
                self.is_available = False
                return True
        return False
    
    def perform_maintenance(
        self,
        maintenance_type: str,
        current_time: float,
        pm_recovery: float = 0.7,
        om_recovery: float = 0.4
    ) -> float:
        """
        Perform maintenance on the machine
        
        Args:
            maintenance_type: 'PM' (preventive) or 'OM' (opportunistic)
            current_time: Current simulation time
            pm_recovery: Recovery rate for PM (0-1)
            om_recovery: Recovery rate for OM (0-1)
            
        Returns:
            Maintenance duration (time units)
        """
        self.is_available = False
        self.num_maintenances += 1
        self.last_maintenance_time = current_time
        
        if maintenance_type == 'PM':
            # Preventive maintenance
            self.num_pm += 1
            recovery = pm_recovery
            duration = np.random.uniform(3, 5)  # PM takes 3-5 time units
        elif maintenance_type == 'OM':
            # Opportunistic maintenance
            self.num_om += 1
            recovery = om_recovery
            duration = np.random.uniform(2, 4)  # OM takes 2-4 time units
        else:
            raise ValueError(f"Invalid maintenance type: {maintenance_type}")
        
        # Restore degradation state
        self.degradation_state = max(0.0, self.degradation_state * (1 - recovery))
        
        return duration
    
    def perform_emergency_repair(self, current_time: float) -> float:
        """
        Perform emergency repair after failure
        
        Args:
            current_time: Current simulation time
            
        Returns:
            Repair duration (time units)
        """
        self.is_available = False
        self.last_maintenance_time = current_time
        
        # Emergency repair is longer and less effective
        duration = np.random.uniform(8, 12)  # Emergency repair takes 8-12 time units
        
        # Only partially restores degradation
        self.degradation_state = max(0.0, self.degradation_state * 0.5)
        
        return duration
    
    def start_processing(self, job_id: int, processing_time: float):
        """
        Start processing a job
        
        Args:
            job_id: ID of the job to process
            processing_time: Required processing time
        """
        assert self.is_available, "Machine is not available"
        self.is_available = False
        self.current_job = job_id
        self.remaining_time = processing_time
    
    def update(self, time_delta: float) -> Optional[int]:
        """
        Update machine state
        
        Args:
            time_delta: Time elapsed since last update
            
        Returns:
            Job ID if job is completed, None otherwise
        """
        if self.current_job is not None:
            # Processing a job
            self.remaining_time -= time_delta
            self.total_processing_time += time_delta
            self.update_degradation(time_delta, is_processing=True)
            
            if self.remaining_time <= 0:
                # Job completed
                completed_job = self.current_job
                self.current_job = None
                self.remaining_time = 0.0
                self.is_available = True
                return completed_job
        else:
            # Idle
            self.total_idle_time += time_delta
            self.update_degradation(time_delta, is_processing=False)
        
        # Check for failure
        if self.is_available and self.check_failure():
            # Machine failed
            pass  # Failure is handled at environment level
        
        return None
    
    def get_utilization(self) -> float:
        """
        Calculate machine utilization rate
        
        Returns:
            Utilization rate [0, 1]
        """
        total_time = self.total_processing_time + self.total_idle_time
        if total_time == 0:
            return 0.0
        return self.total_processing_time / total_time
    
    def get_state_features(self) -> dict:
        """
        Get machine state features for RL agent
        
        Returns:
            Dictionary of state features
        """
        return {
            'machine_id': self.machine_id,
            'stage': self.stage,
            'degradation_state': self.degradation_state,
            'is_available': float(self.is_available),
            'has_job': float(self.current_job is not None),
            'remaining_time': self.remaining_time,
            'utilization': self.get_utilization(),
            'failure_probability': self.calculate_failure_probability(),
            'time_since_maintenance': 0.0,  # Will be set by environment
        }
    
    def reset(self, initial_degradation: float = 0.1):
        """
        Reset machine to initial state
        
        Args:
            initial_degradation: Initial degradation level
        """
        self.degradation_state = initial_degradation
        self.is_available = True
        self.current_job = None
        self.remaining_time = 0.0
        self.total_processing_time = 0.0
        self.total_idle_time = 0.0
        self.num_maintenances = 0
        self.num_pm = 0
        self.num_om = 0
        self.num_failures = 0
        self.last_maintenance_time = 0.0
    
    def __repr__(self) -> str:
        return (f"Machine(id={self.machine_id}, stage={self.stage}, "
                f"deg={self.degradation_state:.3f}, avail={self.is_available})")
