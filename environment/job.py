"""
Job/Batch class for FJSP environment
Represents a manufacturing job with multiple operations
"""

import numpy as np
from typing import List, Tuple, Dict


class Operation:
    """
    Represents a single operation in a job
    
    Attributes:
        op_id (int): Operation ID within the job
        stage (int): Which stage this operation belongs to
        eligible_machines (List[int]): List of machines that can perform this operation
        processing_times (Dict[int, float]): Processing time for each eligible machine
        completed (bool): Whether this operation is completed
        machine_assigned (int): Machine assigned to this operation
        actual_processing_time (float): Actual time taken to complete
    """
    
    def __init__(
        self,
        op_id: int,
        stage: int,
        eligible_machines: List[int],
        processing_times: Dict[int, float]
    ):
        """
        Initialize an operation
        
        Args:
            op_id: Operation ID (0-indexed within job)
            stage: Stage number
            eligible_machines: List of machine IDs that can perform this operation
            processing_times: Dict mapping machine_id -> processing_time
        """
        self.op_id = op_id
        self.stage = stage
        self.eligible_machines = eligible_machines
        self.processing_times = processing_times
        
        self.completed = False
        self.machine_assigned = None
        self.actual_processing_time = 0.0
        self.start_time = None
        self.end_time = None
    
    def get_processing_time(self, machine_id: int) -> float:
        """Get processing time for a specific machine"""
        return self.processing_times.get(machine_id, float('inf'))
    
    def assign_machine(self, machine_id: int):
        """Assign a machine to this operation"""
        assert machine_id in self.eligible_machines
        self.machine_assigned = machine_id
        self.actual_processing_time = self.processing_times[machine_id]
    
    def complete(self):
        """Mark operation as completed"""
        self.completed = True
    
    def __repr__(self) -> str:
        return f"Op(id={self.op_id}, stage={self.stage}, done={self.completed})"


class Job:
    """
    Represents a manufacturing job/batch with multiple operations
    
    Attributes:
        job_id (int): Unique identifier for the job
        arrival_time (float): Time when job arrives in the system
        due_date (float): Due date for completion
        priority (int): Job priority (higher = more important)
        price (float): Revenue from completing this job (yuan)
        operations (List[Operation]): List of operations in sequence
        current_op_idx (int): Index of current operation (next to be scheduled)
        completion_time (float): Time when job is completed
        is_completed (bool): Whether all operations are completed
        is_delayed (bool): Whether job was completed after due date
    """
    
    def __init__(
        self,
        job_id: int,
        arrival_time: float,
        due_date: float,
        priority: int,
        price: float,
        operations: List[Operation]
    ):
        """
        Initialize a job
        
        Args:
            job_id: Unique job identifier
            arrival_time: Time when job enters system
            due_date: Expected completion time
            priority: Priority level (1-5, higher is more urgent)
            price: Revenue from completing this job
            operations: List of operations in processing order
        """
        self.job_id = job_id
        self.arrival_time = arrival_time
        self.due_date = due_date
        self.priority = priority
        self.price = price
        self.operations = operations
        
        self.current_op_idx = 0
        self.completion_time = None
        self.is_completed = False
        self.is_delayed = False
        self.total_wait_time = 0.0  # Time spent waiting in buffers
    
    @property
    def num_operations(self) -> int:
        """Total number of operations"""
        return len(self.operations)
    
    @property
    def num_remaining_operations(self) -> int:
        """Number of operations not yet completed"""
        return self.num_operations - self.current_op_idx
    
    @property
    def current_operation(self) -> Operation:
        """Get current operation to be scheduled"""
        if self.current_op_idx < self.num_operations:
            return self.operations[self.current_op_idx]
        return None
    
    @property
    def current_stage(self) -> int:
        """Get stage of current operation"""
        if self.current_operation:
            return self.current_operation.stage
        return -1
    
    def get_eligible_machines(self) -> List[int]:
        """Get machines that can process current operation"""
        if self.current_operation:
            return self.current_operation.eligible_machines
        return []
    
    def get_processing_time(self, machine_id: int) -> float:
        """Get processing time for current operation on a specific machine"""
        if self.current_operation:
            return self.current_operation.get_processing_time(machine_id)
        return float('inf')
    
    def calculate_slack_time(self, current_time: float) -> float:
        """
        Calculate slack time (due date - current time - remaining processing time)
        
        Args:
            current_time: Current simulation time
            
        Returns:
            Slack time (can be negative if job is already late)
        """
        # Estimate remaining processing time (use minimum for each operation)
        remaining_time = 0.0
        for i in range(self.current_op_idx, self.num_operations):
            op = self.operations[i]
            if op.processing_times:
                remaining_time += min(op.processing_times.values())
        
        slack = self.due_date - current_time - remaining_time
        return slack
    
    def complete_current_operation(self, current_time: float):
        """
        Mark current operation as completed and move to next
        
        Args:
            current_time: Time when operation completed
        """
        if self.current_operation:
            self.current_operation.complete()
            self.current_operation.end_time = current_time
            self.current_op_idx += 1
            
            # Check if all operations are completed
            if self.current_op_idx >= self.num_operations:
                self.is_completed = True
                self.completion_time = current_time
                self.is_delayed = (current_time > self.due_date)
    
    def get_state_features(self, current_time: float) -> Dict:
        """
        Get job state features for RL agent
        
        Args:
            current_time: Current simulation time
            
        Returns:
            Dictionary of state features
        """
        slack_time = self.calculate_slack_time(current_time)
        wait_time = current_time - self.arrival_time - sum(
            op.actual_processing_time for op in self.operations if op.completed
        )
        
        return {
            'job_id': self.job_id,
            'priority': self.priority / 5.0,  # Normalize to [0, 1]
            'num_remaining_ops': self.num_remaining_operations,
            'slack_time': slack_time,
            'slack_time_normalized': max(0, min(1, (slack_time + 100) / 200)),  # Normalize
            'wait_time': wait_time,
            'current_stage': self.current_stage,
            'is_urgent': float(slack_time < 0),  # Boolean indicator
            'completion_ratio': self.current_op_idx / self.num_operations,
        }
    
    def calculate_delay_penalty(self, delay_penalty_coef: float = 50.0) -> float:
        """
        Calculate delay penalty if job is late
        
        Args:
            delay_penalty_coef: Penalty coefficient (yuan per time unit)
            
        Returns:
            Delay penalty cost
        """
        if self.is_delayed and self.completion_time:
            delay_time = self.completion_time - self.due_date
            return delay_penalty_coef * delay_time
        return 0.0
    
    def __repr__(self) -> str:
        return (f"Job(id={self.job_id}, priority={self.priority}, "
                f"ops={self.current_op_idx}/{self.num_operations}, "
                f"done={self.is_completed})")


def generate_random_job(
    job_id: int,
    current_time: float,
    num_stages: int,
    machines_per_stage: Dict[int, List[int]],
    price_range: Tuple[float, float] = (1000, 5000),
    processing_time_range: Tuple[float, float] = (5, 20),
    due_date_range: Tuple[float, float] = (50, 200)
) -> Job:
    """
    Generate a random job
    
    Args:
        job_id: Job identifier
        current_time: Current simulation time (job arrival time)
        num_stages: Number of stages in the production process
        machines_per_stage: Dict mapping stage -> list of machine IDs
        price_range: Range for job price
        processing_time_range: Range for processing times
        due_date_range: Range for due date (relative to arrival time)
        
    Returns:
        Randomly generated Job instance
    """
    # Random price
    price = np.random.uniform(*price_range)
    
    # Random priority (1-5)
    priority = np.random.randint(1, 6)
    
    # Random due date
    due_date_offset = np.random.uniform(*due_date_range)
    due_date = current_time + due_date_offset
    
    # Generate operations for each stage
    operations = []
    for stage in range(num_stages):
        eligible_machines = machines_per_stage[stage]
        
        # Random processing times for each eligible machine
        processing_times = {}
        base_time = np.random.uniform(*processing_time_range)
        for machine_id in eligible_machines:
            # Add some variation (±20%)
            variation = np.random.uniform(0.8, 1.2)
            processing_times[machine_id] = base_time * variation
        
        operation = Operation(
            op_id=stage,
            stage=stage,
            eligible_machines=eligible_machines,
            processing_times=processing_times
        )
        operations.append(operation)
    
    job = Job(
        job_id=job_id,
        arrival_time=current_time,
        due_date=due_date,
        priority=priority,
        price=price,
        operations=operations
    )
    
    return job
